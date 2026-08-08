import os
import re
import json
import time
import pandas as pd
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# Cross-platform exclusive file lock: fcntl on POSIX, msvcrt on Windows.
try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None


@contextmanager
def exclusive_lock(path):
    """Hold an exclusive advisory lock on `{path}.lock` for the duration of the block,
    serializing concurrent writers across threads and processes on POSIX and Windows."""
    lock_file = open(f"{path}.lock", "a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        elif msvcrt is not None:
            lock_file.seek(0)
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.2)   # LK_LOCK gives up after ~10s; keep waiting
        yield
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        lock_file.close()
from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime, timezone

from config import TOP_MODELS, TEMPERATURE, GENERATED_DIR, atomic_write_text

# Load environment variables from .env file
load_dotenv()

def parse_ranges(range_str, valid_ids):
    """
    Parses a string like '1, 3-54, 73-78' into a sorted list of unique integers.
    If 'all' is passed, returns all valid_ids.
    """
    if range_str.strip().lower() == 'all':
        return valid_ids
    
    ids = set()
    parts = range_str.split(',')
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            try:
                start, end = map(int, part.split('-'))
                ids.update(range(start, end + 1))
            except ValueError:
                print(f"Warning: Could not parse range '{part}'")
        else:
            try:
                ids.add(int(part))
            except ValueError:
                print(f"Warning: Could not parse ID '{part}'")
                
    # Filter out IDs that are not in the dataset
    valid_selected_ids = sorted([i for i in ids if i in valid_ids])
    return valid_selected_ids

def get_cli_selections(df):
    """Interactive CLI to select models and questions."""
    print("\n" + "="*50)
    print("🤖 OPENROUTER MODEL SELECTION")
    print("="*50)
    for i, m_dict in enumerate(TOP_MODELS, 1):
        print(f"{i}: {m_dict['model']}")
    
    m_choice = input("\nEnter model numbers (e.g., 1,3,5) or 'all': ").strip()
    
    if m_choice.lower() == 'all':
        selected_models = TOP_MODELS
    else:
        indices = []
        for x in m_choice.split(','):
            x = x.strip()
            if x.isdigit():
                idx = int(x) - 1
                if 0 <= idx < len(TOP_MODELS):
                    indices.append(idx)
        selected_models = [TOP_MODELS[i] for i in indices]

    if not selected_models:
        print("No valid models selected. Exiting.")
        exit(1)

    print("\n" + "="*50)
    print("❓ QUESTION SELECTION")
    print("="*50)
    
    # Get valid IDs from the dataframe, dropping any empty rows
    valid_ids = df['ID'].dropna().astype(int).tolist()
    min_id, max_id = min(valid_ids), max(valid_ids)
    print(f"Available IDs range from {min_id} to {max_id} (Total: {len(valid_ids)} questions)")
    
    q_choice = input("\nEnter question IDs/ranges (e.g., '1, 3-54, 73-78') or 'all': ").strip()
    
    selected_ids = parse_ranges(q_choice, valid_ids)
    
    if not selected_ids:
        print("No valid questions selected. Exiting.")
        exit(1)

    return selected_models, selected_ids

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def build_filename_parts(selected_models, selected_ids, valid_ids):
    """Build id_part and model_part used in output filenames."""
    if len(selected_models) == len(TOP_MODELS):
        model_part = "all_models"
    else:
        model_names = [m["model"].split("/")[-1] for m in selected_models]
        model_part = "_".join(model_names)
        if len(model_part) > 100:
            model_part = model_part[:97] + "..."

    if len(selected_ids) == len(valid_ids):
        id_part = "all_IDs"
    else:
        sorted_ids = sorted(selected_ids)
        ranges = []
        start = sorted_ids[0]
        prev = sorted_ids[0]
        for i in sorted_ids[1:]:
            if i == prev + 1:
                prev = i
            else:
                ranges.append(f"{start}-{prev}" if start != prev else str(start))
                start = i
                prev = i
        ranges.append(f"{start}-{prev}" if start != prev else str(start))

        id_part = "ID_" + "_".join(ranges)
        if len(id_part) > 50:
            id_part = id_part[:47] + "..."

    return id_part, model_part

def sanitize_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)

def next_run_number(generated_dir: str) -> int:
    """Return the next global run number based on existing output files."""
    if not os.path.isdir(generated_dir):
        return 1

    max_run = 0
    pattern = re.compile(r"_run_(\d+)(?:\.json|_progress\.json)?$")
    for filename in os.listdir(generated_dir):
        match = pattern.search(filename)
        if match:
            max_run = max(max_run, int(match.group(1)))
    return max_run + 1

def load_checkpoint(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "last_updated": now_iso(),
        "completed_responses": {},
    }

def save_checkpoint(checkpoint: dict, path: str):
    checkpoint["last_updated"] = now_iso()
    atomic_write_text(path, json.dumps(checkpoint, ensure_ascii=False, indent=2))

def count_completed_pairs(checkpoint: dict) -> int:
    total = 0
    for models in checkpoint.get("completed_responses", {}).values():
        for response in models.values():
            if is_valid_response(response):
                total += 1
    return total

def is_valid_response(text) -> bool:
    if text is None:
        return False
    s = str(text).strip()
    if not s:
        return False
    # Treat stored inference errors as invalid so they are never counted as
    # "completed" -- this lets a re-run retry them instead of skipping them.
    if s.startswith("ERROR:"):
        return False
    return True

def find_incomplete_progress(generated_dir, id_part, model_part, model_slugs, question_ids):
    """Return (run_number, checkpoint_path, checkpoint) for a resumable run, if any."""
    prefix = sanitize_filename(f"{id_part}_{model_part}_run_")
    best = None

    if not os.path.isdir(generated_dir):
        return None

    for filename in os.listdir(generated_dir):
        if not filename.startswith(prefix) or not filename.endswith("_progress.json"):
            continue

        path = os.path.join(generated_dir, filename)
        checkpoint = load_checkpoint(path)
        if checkpoint.get("models") != model_slugs:
            continue
        if checkpoint.get("question_ids") != question_ids:
            continue

        total = len(model_slugs) * len(question_ids)
        done = count_completed_pairs(checkpoint)
        if done >= total:
            continue

        run_number = checkpoint.get("run_number", 0)
        if best is None or run_number > best[0]:
            best = (run_number, path, checkpoint)

    return best

def save_results_json(results_dict, json_path: str):
    results_df = pd.DataFrame(list(results_dict.values()))
    atomic_write_text(json_path, results_df.to_json(orient="records", indent=2, force_ascii=False))


def refresh_questions(json_path: str, df):
    """Set every stored 'Question' in the results file to the current text from the dataset,
    matched by ID (later wording edits in the xlsx are captured here). Responses are untouched."""
    if not os.path.exists(json_path):
        return
    rdf = pd.read_json(json_path)
    if "ID" not in rdf.columns or "Question" not in rdf.columns:
        return
    q_by_id = {int(r["ID"]): r["Question"] for _, r in df.iterrows()}
    new_q = rdf["ID"].astype(int).map(q_by_id)
    changed = int((new_q.notna() & (new_q != rdf["Question"])).sum())
    rdf["Question"] = new_q.fillna(rdf["Question"])
    atomic_write_text(json_path, rdf.to_json(orient="records", indent=2, force_ascii=False))
    print(f"Refreshed Question text from the dataset ({changed} changed).")

def init_results_dict(filtered_df, checkpoint: dict):
    results_dict = {}
    completed = checkpoint.get("completed_responses", {})

    for _, row in filtered_df.iterrows():
        q_id = int(row["ID"])
        q_id_str = str(q_id)
        results_dict[q_id] = {
            "ID": q_id,
            "Question": row["Question"],
        }
        for model, response in completed.get(q_id_str, {}).items():
            if is_valid_response(response):
                results_dict[q_id][model] = response

    return results_dict

def query_model(client, m_dict, question, q_id):
    """Query one model for one question with retries + exponential backoff.

    Returns a valid response string, or an 'ERROR: ...' string after 3 failed
    attempts (whether the failures were exceptions or empty responses).
    """
    model = m_dict["model"]
    last_error = None
    for attempt in range(3):
        try:
            request_kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": question}],
                "temperature": TEMPERATURE,
            }
            extra_body = {}
            if "reasoning" in m_dict:
                extra_body["reasoning"] = m_dict["reasoning"]
            if "verbosity" in m_dict:
                extra_body["verbosity"] = m_dict["verbosity"]
            if extra_body:
                request_kwargs["extra_body"] = extra_body

            response = client.chat.completions.create(**request_kwargs)
            llm_response = response.choices[0].message.content
            if is_valid_response(llm_response):
                return llm_response
            print(f"  Warning ID {q_id} (attempt {attempt + 1}/3: empty response, retrying...)")

        except Exception as e:
            # Treat API exceptions like empty responses: retry instead of giving
            # up immediately. Keep the message for the run summary.
            last_error = e
            print(f"  Error with {model} on ID {q_id} (attempt {attempt + 1}/3): {e}")

        # Exponential backoff before the next attempt (none after the last).
        if attempt < 2:
            time.sleep(2 ** attempt)

    if last_error is not None:
        return f"ERROR: {last_error}"
    return "ERROR: Empty response from model after 3 attempts"


def print_run_summary(valid_count, total_pairs, error_cells, kept_path=None, retry_hint=None):
    """Print a clear end-of-run summary, highlighting any failed cells."""
    print("\n" + "=" * 50)
    print("RUN SUMMARY")
    print("=" * 50)
    print(f"Valid responses: {valid_count}/{total_pairs} pairs")

    if error_cells:
        by_model = defaultdict(list)
        for q_id, model_name, msg in error_cells:
            by_model[model_name].append((q_id, msg))

        print(f"\n⚠️  {len(error_cells)} response(s) failed across {len(by_model)} model(s):")
        for model_name in sorted(by_model):
            cells = sorted(by_model[model_name])
            ids = ", ".join(str(q_id) for q_id, _ in cells)
            print(f"  - {model_name}: {len(cells)} failed (IDs: {ids})")

        print("\n  Example errors:")
        for q_id, model_name, msg in sorted(error_cells, key=lambda x: (x[1], x[0]))[:5]:
            short = msg if len(msg) <= 120 else msg[:117] + "..."
            print(f"    [ID {q_id}] {model_name}: {short}")

        if kept_path:
            print(f"\n  Checkpoint kept: {kept_path}")
        if retry_hint:
            print(f"  {retry_hint}")
    else:
        print("✅ No errors -- all responses valid.")


def select_generated_file(generated_dir):
    """Interactive picker for an existing results JSON in data/generated/.

    Returns the selected path, or None if cancelled / nothing available.
    """
    if not os.path.isdir(generated_dir):
        print(f"No generated directory found at {generated_dir}.")
        return None

    files = [
        f for f in os.listdir(generated_dir)
        if f.endswith(".json") and not f.endswith("_progress.json") and not f.startswith(".")
    ]
    if not files:
        print(f"No results files found in {generated_dir}.")
        return None

    files.sort(key=lambda f: os.path.getmtime(os.path.join(generated_dir, f)), reverse=True)

    print("\n" + "=" * 50)
    print("SELECT RESULTS FILE TO UPDATE")
    print("=" * 50)
    for i, f in enumerate(files, 1):
        tag = "  (most recent)" if i == 1 else ""
        print(f"{i}: {f}{tag}")

    choice = input("\nEnter file number (Enter for most recent, 'q' to cancel): ").strip().lower()
    if choice in ("q", "quit", "exit"):
        return None
    if choice == "":
        return os.path.join(generated_dir, files[0])
    if choice.isdigit() and 1 <= int(choice) <= len(files):
        return os.path.join(generated_dir, files[int(choice) - 1])

    print("Invalid selection.")
    return None


def load_existing_results(path):
    """Load a wide-format results JSON into ({q_id:int -> row dict}, original_id_order)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = {}
    order = []
    for row in data:
        q_id = int(row["ID"])
        row = dict(row)
        row["ID"] = q_id
        results[q_id] = row
        order.append(q_id)
    return results, order


def save_results_inplace(results, path, order, changed_cell=None):
    """Merge one changed cell into the latest file under an exclusive lock.

    Reloading while holding the lock prevents concurrent in-place runs from
    writing stale full-file snapshots over each other's model responses.
    """
    with exclusive_lock(path):
        latest_results, latest_order = load_existing_results(path)
        if changed_cell is not None:
            q_id, model, response = changed_cell
            latest_results.setdefault(q_id, {"ID": q_id})
            latest_results[q_id][model] = response
        else:
            # Compatibility fallback for callers that provide a complete
            # snapshot rather than a single cell.
            latest_results = results
            latest_order = order

        results = latest_results
        order = latest_order

        seen = set()
        ordered_ids = []
        for q_id in order:
            if q_id in results and q_id not in seen:
                ordered_ids.append(q_id)
                seen.add(q_id)
        for q_id in sorted(results):
            if q_id not in seen:
                ordered_ids.append(q_id)
                seen.add(q_id)

        rows = [results[q_id] for q_id in ordered_ids]
        atomic_write_text(path, pd.DataFrame(rows).to_json(orient="records", indent=2, force_ascii=False))


def run_in_place(client, target_path, filtered_df, selected_models, selected_ids):
    """Fill gaps (missing/empty/ERROR) for the selected models x questions in an
    existing results file, writing back in place. Optionally re-query and replace
    cells that already hold a valid response (interactive 'overwrite' confirm)."""
    results, order = load_existing_results(target_path)

    # Authoritative question text for the selected IDs (from the dataset).
    question_by_id = {int(r["ID"]): r["Question"] for _, r in filtered_df.iterrows()}

    # Ensure every selected question has a row so deleted/new ones can be filled.
    for q_id, q_text in question_by_id.items():
        if q_id not in results:
            results[q_id] = {"ID": q_id, "Question": q_text}
        else:
            results[q_id].setdefault("Question", q_text)

    # Classify the selected cells into gaps vs already-valid.
    gaps = []
    existing = []
    for m_dict in selected_models:
        model = m_dict["model"]
        for q_id in selected_ids:
            if is_valid_response(results.get(q_id, {}).get(model)):
                existing.append((q_id, m_dict))
            else:
                gaps.append((q_id, m_dict))

    print(f"\nTarget file: {os.path.basename(target_path)}")
    print(f"Selection: {len(selected_models)} model(s) x {len(selected_ids)} question(s) "
          f"= {len(gaps) + len(existing)} cells")
    print(f"  Gaps to fill (missing/empty/error): {len(gaps)}")
    print(f"  Already-valid cells in selection:   {len(existing)}")

    overwrite_existing = False
    if existing:
        ans = input(
            f"\n{len(existing)} selected cell(s) already have valid responses.\n"
            "Type 'overwrite' to re-query & REPLACE them, or press Enter to keep "
            "them and only fill gaps: "
        ).strip().lower()
        overwrite_existing = (ans == "overwrite")

    to_run = list(gaps)
    if overwrite_existing:
        to_run += existing

    if not to_run:
        print("\nNothing to do -- all selected cells are already filled.")
        print("(Re-run and type 'overwrite' if you want to replace existing responses.)")
        return

    to_run.sort(key=lambda pair: (pair[1]["model"], pair[0]))

    plan = f"{len(gaps)} gap(s)"
    if overwrite_existing:
        plan += f" + {len(existing)} overwrite(s)"
    print(f"\n🚀 Updating {len(to_run)} cell(s) in place ({plan})")

    worker_count = max(1, min(int(os.getenv("INFERENCE_WORKERS", "4")), len(to_run)))
    print(f"  Parallel workers: {worker_count}")

    def run_pair(pair):
        q_id, m_dict = pair
        model = m_dict["model"]
        question = question_by_id.get(q_id, results[q_id].get("Question"))
        try:
            response = query_model(client, m_dict, question, q_id)
        except Exception as exc:
            response = f"ERROR: {exc}"
        return q_id, model, response

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(run_pair, pair) for pair in to_run]
        for future in as_completed(futures):
            q_id, model, response = future.result()
            print(f"Completed {model} / ID {q_id}")
            results[q_id][model] = response
            save_results_inplace(
                results,
                target_path,
                order,
                changed_cell=(q_id, model, response),
            )

    # End-of-run summary over the selected cells.
    valid_count = 0
    error_cells = []
    for m_dict in selected_models:
        model = m_dict["model"]
        for q_id in selected_ids:
            cur = results.get(q_id, {}).get(model)
            if is_valid_response(cur):
                valid_count += 1
            else:
                error_cells.append((q_id, model, str(cur)))

    print_run_summary(valid_count, len(selected_models) * len(selected_ids), error_cells)
    if error_cells:
        print("\n  Re-run, pick this file, and select the same models/questions to retry them.")
    print(f"\nSaved results to {target_path}")


def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in environment or .env file.")
        print("Please create a .env file and add OPENROUTER_API_KEY=your_key_here")
        exit(1)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    input_file = os.path.join("data", "raw", "TRAP-QA.xlsx")
    if not os.path.exists(input_file):
        print(f"Error: Could not find {input_file}")
        exit(1)

    df = pd.read_excel(input_file)

    df = df.dropna(subset=['ID'])
    df['ID'] = df['ID'].astype(int)

    os.makedirs(GENERATED_DIR, exist_ok=True)

    print("\n" + "=" * 50)
    print("TRAP-QA INFERENCE")
    print("=" * 50)
    print("1: Start / resume a run (writes a new output file)")
    print("2: Update an existing results file in place (fill gaps / overwrite specific cells)")
    mode = input("\nChoose [1/2] (Enter for 1): ").strip()

    # ---- Mode 2: in-place update of an existing results file ----------------
    if mode == "2":
        target_path = select_generated_file(GENERATED_DIR)
        if not target_path:
            print("No file selected. Exiting.")
            return
        selected_models, selected_ids = get_cli_selections(df)
        filtered_df = df[df['ID'].isin(selected_ids)]
        run_in_place(client, target_path, filtered_df, selected_models, selected_ids)
        refresh_questions(target_path, df)
        return

    # ---- Mode 1: new run / resume (default) ---------------------------------
    selected_models, selected_ids = get_cli_selections(df)

    valid_ids = df['ID'].dropna().astype(int).tolist()

    filtered_df = df[df['ID'].isin(selected_ids)]

    model_slugs = [m["model"] for m in selected_models]
    id_part, model_part = build_filename_parts(selected_models, selected_ids, valid_ids)
    total_pairs = len(selected_models) * len(selected_ids)

    incomplete = find_incomplete_progress(
        GENERATED_DIR, id_part, model_part, model_slugs, selected_ids
    )

    if incomplete:
        run_number, checkpoint_path, checkpoint = incomplete
        done = count_completed_pairs(checkpoint)
        resume = input(
            f"\nFound incomplete run_{run_number} ({done}/{total_pairs} done). Resume? [Y/n]: "
        ).strip().lower()
        if resume in ("", "y", "yes"):
            base_filename = sanitize_filename(f"{id_part}_{model_part}_run_{run_number}")
            print(f"Resuming run_{run_number}...")
        else:
            incomplete = None

    if not incomplete:
        run_number = next_run_number(GENERATED_DIR)
        base_filename = sanitize_filename(f"{id_part}_{model_part}_run_{run_number}")
        checkpoint_path = os.path.join(GENERATED_DIR, f"{base_filename}_progress.json")
        checkpoint = {
            "last_updated": now_iso(),
            "run_number": run_number,
            "id_part": id_part,
            "model_part": model_part,
            "models": model_slugs,
            "question_ids": selected_ids,
            "completed_responses": {},
        }
        save_checkpoint(checkpoint, checkpoint_path)
        print(f"Starting new run_{run_number}...")

    json_filename = os.path.join(GENERATED_DIR, f"{base_filename}.json")
    results_dict = init_results_dict(filtered_df, checkpoint)
    done_pairs = count_completed_pairs(checkpoint)

    print(f"\n🚀 Inference: {len(selected_models)} models x {len(selected_ids)} questions")
    print(f"   Already completed: {done_pairs}/{total_pairs} pairs\n")
    
    for m_dict in selected_models:
        model = m_dict["model"]
        print(f"\n--- Running Model: {model} ---")
        
        for index, row in filtered_df.iterrows():
            q_id = int(row['ID'])
            q_id_str = str(q_id)

            existing = checkpoint["completed_responses"].get(q_id_str, {}).get(model)
            if is_valid_response(existing):
                print(f"Skipping ID {q_id} (already done)...")
                continue

            question = row['Question']

            print(f"Prompting ID {q_id}...")

            llm_response = query_model(client, m_dict, question, q_id)

            results_dict[q_id][model] = llm_response
            checkpoint["completed_responses"].setdefault(q_id_str, {})[model] = llm_response
            save_checkpoint(checkpoint, checkpoint_path)
            save_results_json(results_dict, json_filename)

    if results_dict:
        save_results_json(results_dict, json_filename)
        refresh_questions(json_filename, df)
        done_pairs = count_completed_pairs(checkpoint)

        # Collect any (question, model) pairs that ended in an error so the
        # operator gets a clear, scannable summary at the end of the run.
        error_cells = []
        for q_id_str, models in checkpoint.get("completed_responses", {}).items():
            for model_name, resp in models.items():
                if not is_valid_response(resp):
                    error_cells.append((int(q_id_str), model_name, str(resp)))

        print_run_summary(
            done_pairs, total_pairs, error_cells,
            kept_path=checkpoint_path if error_cells else None,
            retry_hint="Re-run the same command to retry only these failed responses.",
        )

        if not error_cells and done_pairs >= total_pairs and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        print(f"\nSaved results to {json_filename}")
    else:
        print("\n⚠️ No results generated.")

if __name__ == "__main__":
    main()
