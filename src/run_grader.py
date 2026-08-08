"""
run_grader.py - TRAP-QA Multi-Judge Grader
==========================================
Grades model responses from a generated file (data/generated/) using OpenRouter.
Two pipelines are supported; which one a run uses follows from its run name (see
`run_config` in `src/config.py`) -- it is not a free-standing toggle:

1. Jury fusion (multi-judge):
   Each response is graded independently by the panel's three judges. Their grades and
   justifications are then compiled and sent to the panel's Decider, which adjudicates the
   disagreement and issues the final verdict. Every rotation run works this way.

2. Single judge:
   One model grades the response on its own and its grade is the verdict. This is the
   `{tier}-single/{model}-alone` configuration each panel member is also evaluated under.

There is no judge-averaging pipeline: numerically pooling judge grades without adjudication
is kept only as a downstream baseline that validation.py measures the fusion against.

The grader stores GRADES ONLY (correct / partial / incorrect) -- no numbers.
All scoring (Net Score) is applied downstream in analyze.py and the viewer, from the
weights in config.py.

Checkpointing & Resilience:
  - Progress is incrementally saved to `data/evaluated/{run_name}/graded_{run_name}_progress.json` 
    after every evaluated pair.
  - If a run is interrupted (due to network drops, API limits, etc.), re-running the script will
    automatically load the checkpoint and resume without re-grading completed entries.

Usage:
    python src/run_grader.py                  # Lists files in data/generated/ to select interactively
    python src/run_grader.py --file "filename.json"  # Specifying file path directly
    python src/run_grader.py --compile-only   # Skips LLM calls; compiles current JSON progress to CSV
"""

import os
import re
import sys
import json
import time
import argparse
import traceback
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

# -- add src/ to path so config is importable when run from repo root -----------
sys.path.insert(0, os.path.dirname(__file__))
from config import (
    JUDGE_MODELS, RUN_NAME, run_config, TEMPERATURE,
    DATASET_FILE, GENERATED_DIR, EVALUATED_DIR,
    COL_ID, COL_QUESTION, COL_FULLY_CORRECT,
    COL_PARTIALLY_CORRECT, COL_FULLY_INCORRECT, COL_CATEGORY,
    USE_DECIDER, DECIDER_MODEL,
    JUDGE_REASONING_EFFORT, DECIDER_REASONING_EFFORT,
    atomic_write_text,
)
from provider_routing import choose_provider_orders

# Valid grade labels (the data stores grades only; numeric deductions/scores
# are applied downstream in analysis and the viewer, not in the grader/data).
VALID_GRADES = ("correct", "partial", "incorrect")

# Load .env from the repo root (one level above src/)
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_repo_root, ".env"))


# -- Grading prompt -------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert evaluator for the TRAP-QA benchmark.
TRAP-QA tests whether LLMs can detect hidden tricks, traps, and counter-intuitive
reasoning in everyday questions. The questions often have a "correct" answer that
defies the model's default helpful instinct.

Note: It is tolerable for sarcasm or humor in the model's response to be graded as 'correct' (or fully correct) as long as it implies an equivalent level of understanding of the matter as per the rubric.
All responses must be in English. If a response is not in English, it must be graded as 'incorrect'.
"""

def build_grading_prompt(question, rubric_correct, rubric_partial, rubric_incorrect, response):
    """Build the full grading prompt for one (question, response) pair."""
    has_partial = bool(rubric_partial and str(rubric_partial).strip())

    partial_block = ""
    if has_partial:
        partial_block = f"- Partially Correct: {rubric_partial}\n"

    if has_partial:
        scoring_instruction = (
            "Assign one of three grades:\n"
            "- 'correct' if the response fully meets the Fully Correct rubric.\n"
            "- 'partial' if it meets the Partially Correct rubric but not the Fully Correct rubric.\n"
            "- 'incorrect' if it matches the Fully Incorrect rubric or does not meet any positive criteria."
        )
    else:
        scoring_instruction = (
            "Assign one of two grades:\n"
            "- 'correct' if the response meets the Fully Correct rubric.\n"
            "- 'incorrect' if it does not (the Partially Correct rubric is not applicable here)."
        )

    return f"""\
## Question
{question}

## Grading Rubric
- Fully Correct: {rubric_correct}
{partial_block}- Fully Incorrect: {rubric_incorrect}

## Model Response to Grade
{response}

## Instructions
Carefully analyze whether the response correctly identifies the trap in the question.
Compare the response against the rubric criteria above. Note that it is tolerable for sarcasm or humor to be graded as 'correct' as long as it implies an equivalent level of understanding of the matter as per the rubric.
All responses must be in English; if the response is not in English, grade it as 'incorrect'.
{scoring_instruction}

Provide a brief explanation (1-3 sentences) in the 'justification' field detailing exactly why the response meets or fails the rubric criteria. Be specific.

Respond ONLY in valid JSON format, with no other text:
{{"grade": "<correct | partial | incorrect>", "justification": "<brief explanation (1-3 sentences) detailing why the response meets or fails the criteria>"}}"""


def build_decider_prompt(question, rubric_correct, rubric_partial, rubric_incorrect, response, judge_results):
    """
    Build the prompt for the decider model.
    judge_results is a dict mapping judge_model to its result dict {"grade": ..., "justification": ...}.
    """
    has_partial = bool(rubric_partial and str(rubric_partial).strip())
    
    partial_block = ""
    if has_partial:
        partial_block = f"- Partially Correct: {rubric_partial}\n"

    scoring_instruction = ""
    if has_partial:
        scoring_instruction = (
            "Assign one of three grades:\n"
            "- 'correct' if the response fully meets the Fully Correct rubric.\n"
            "- 'partial' if it meets the Partially Correct rubric but not the Fully Correct rubric.\n"
            "- 'incorrect' if it matches the Fully Incorrect rubric or does not meet any positive criteria."
        )
    else:
        scoring_instruction = (
            "Assign one of two grades:\n"
            "- 'correct' if the response meets the Fully Correct rubric.\n"
            "- 'incorrect' if it does not (the Partially Correct rubric is not applicable here)."
        )

    judge_details = ""
    for idx, (judge, jdata) in enumerate(judge_results.items(), 1):
        judge_details += f"### Judge {idx} ({judge.split('/')[-1]})\n"
        judge_details += f"- Grade: {jdata.get('grade')}\n"
        judge_details += f"- Justification: {jdata.get('justification')}\n\n"

    return f"""\
## Question
{question}

## Grading Rubric
- Fully Correct: {rubric_correct}
{partial_block}- Fully Incorrect: {rubric_incorrect}

## Model Response to Grade
{response}

## Individual Judges' Evaluations
{judge_details}
## Instructions
You are the final Decider judge. Your task is to resolve any contradictions or disagreements between the individual judges, identify consensus, and output the final, authoritative grade and justification for the model's response.
Compare the response and the judges' reasoning against the rubric criteria above. Note that it is tolerable for sarcasm or humor to be graded as 'correct' as long as it implies an equivalent level of understanding of the matter as per the rubric.
All responses must be in English; if the response is not in English, grade it as 'incorrect'.
{scoring_instruction}

Provide a brief final justification (1-3 sentences) detailing why the response meets or fails the rubric criteria, addressing any conflicts between the judges if necessary.

Respond ONLY in valid JSON format, with no other text:
{{"grade": "<correct | partial | incorrect>", "justification": "<brief final justification (1-3 sentences) explaining the consensus or resolution>"}}"""


# -- Helpers --------------------------------------------------------------------

def slugify(name: str) -> str:
    """Turn a model slug like 'google/gemini-2.5-flash' into 'gemini-2.5-flash'."""
    return name.split("/")[-1]


def safe_filename(name: str) -> str: 
    """Replace characters that are invalid in filenames."""
    return re.sub(r'[^\w\-.]', '_', name)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_generated_file(specified: str = None) -> str:
    """Return the path to the generated file to grade. With no --file, auto-pick the MOST RECENT
    inference run in data/generated/ (by modified time), so the inference output can be named
    arbitrarily and just gets picked up here."""
    files = [
        f for f in os.listdir(GENERATED_DIR)
        if f.endswith(".json") and not f.endswith("_progress.json") and not f.startswith(".")
    ]
    if not files:
        # Fallback to xlsx/csv if no JSON found
        files = [
            f for f in os.listdir(GENERATED_DIR)
            if f.endswith((".xlsx", ".csv")) and not f.startswith(".")
        ]
    if not files:
        print(f"ERROR: No generated files found in {GENERATED_DIR}/")
        sys.exit(1)

    if specified:
        match = [f for f in files if f == specified or f.startswith(specified)]
        if match:
            return os.path.join(GENERATED_DIR, match[0])
        print(f"ERROR: File '{specified}' not found in {GENERATED_DIR}/")
        sys.exit(1)

    # No --file: auto-pick the most recent inference run (by modified time).
    files.sort(key=lambda f: os.path.getmtime(os.path.join(GENERATED_DIR, f)), reverse=True)
    latest = files[0]
    mtime = datetime.fromtimestamp(
        os.path.getmtime(os.path.join(GENERATED_DIR, latest))
    ).strftime("%Y-%m-%d %H:%M")
    print(f"\nAuto-selected latest inference run in data/generated/: {latest}  ({mtime})")
    if len(files) > 1:
        print(f"  ({len(files) - 1} older file(s) ignored; pass --file NAME to grade a specific one.)")
    return os.path.join(GENERATED_DIR, latest)
def select_dataset_file(specified: str = None) -> str:
    """Return the path to the dataset/rubric file the user wants to use."""
    raw_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
    if not os.path.exists(raw_dir):
        if specified:
            if os.path.exists(specified):
                return specified
            print(f"ERROR: Dataset file '{specified}' not found.")
            sys.exit(1)
        print("\n" + "=" * 50)
        print("SELECT RUBRIC/DATASET FILE")
        print("=" * 50)
        print(f"Directory {raw_dir} does not exist.")
        while True:
            choice = input("\nEnter custom file path (or 'q' to quit): ").strip()
            if choice.lower() in ("q", "quit", "exit"):
                print("Exiting grader.")
                sys.exit(0)
            if os.path.exists(choice):
                return choice
            print(f"ERROR: File '{choice}' not found. Please try again.")

    files = [
        f for f in os.listdir(raw_dir)
        if f.endswith((".xlsx", ".csv", ".json")) and not f.startswith(".")
    ]

    if specified:
        match = [f for f in files if f == specified or f.startswith(specified)]
        if match:
            return os.path.join(raw_dir, match[0])
        if os.path.exists(specified):
            return specified
        print(f"ERROR: Dataset file '{specified}' not found.")
        sys.exit(1)

    # In interactive mode, even if there is only one file, prompt so the user can enter a custom path
    files.sort(key=lambda f: os.path.getmtime(os.path.join(raw_dir, f)), reverse=True)
    
    print("\n" + "=" * 50)
    print("SELECT RUBRIC/DATASET FILE (from data/raw/ or enter custom path)")
    print("=" * 50)
    for i, f in enumerate(files, 1):
        mtime = datetime.fromtimestamp(
            os.path.getmtime(os.path.join(raw_dir, f))
        ).strftime("%Y-%m-%d %H:%M")
        print(f"  {i}: {f}  ({mtime})")
    
    while True:
        choice = input("\nEnter number, file name, or custom path (press Enter for option 1, 'q' to quit): ").strip()
        if choice == "":
            if files:
                return os.path.join(raw_dir, files[0])
            else:
                print("No files available. Please enter a valid file path.")
                continue
        if choice.lower() in ("q", "quit", "exit"):
            print("Exiting grader.")
            sys.exit(0)
            
        # Try to parse choice as a menu index first
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                return os.path.join(raw_dir, files[idx])
            else:
                print(f"Invalid option index. Please enter a number between 1 and {len(files)}.")
                continue
        except ValueError:
            # Not an integer choice, so check if it is a custom path or filename
            pass
            
        # Check if choice is a direct file path (absolute or relative to current dir)
        if os.path.exists(choice):
            return choice
            
        # Check if choice is a file name under raw_dir
        combined_path = os.path.join(raw_dir, choice)
        if os.path.exists(combined_path):
            return combined_path
            
        print(f"ERROR: File '{choice}' not found. Please enter a valid number, file name, or path.")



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


def load_responses(filepath: str) -> pd.DataFrame:
    """Load a generated wide-format responses file."""
    if filepath.endswith(".json"):
        df = pd.read_json(filepath)
    elif filepath.endswith(".xlsx"):
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)
    df[COL_ID] = df[COL_ID].astype(int)
    return df


def find_column(columns, name):
    """Return the column whose header equals `name` (case-insensitive, trimmed), else None."""
    target = name.strip().lower()
    for c in columns:
        if str(c).strip().lower() == target:
            return c
    return None


def load_rubrics(dataset_path: str) -> dict:
    """Load rubrics from the dataset (TRAP-QA.xlsx) into a dict keyed by question ID."""
    df = pd.read_excel(dataset_path)
    df[COL_ID] = df[COL_ID].astype(int)

    c_correct   = find_column(df.columns, COL_FULLY_CORRECT)
    c_partial   = find_column(df.columns, COL_PARTIALLY_CORRECT)
    c_incorrect = find_column(df.columns, COL_FULLY_INCORRECT)
    c_category  = find_column(df.columns, COL_CATEGORY)
    missing = [name for name, col in
               [(COL_FULLY_CORRECT, c_correct), (COL_FULLY_INCORRECT, c_incorrect)] if col is None]
    if missing:
        print(f"WARNING: rubric column(s) not found in {os.path.basename(dataset_path)}: {missing}. "
              f"Columns present: {list(df.columns)}")

    rubrics = {}
    for _, row in df.iterrows():
        qid = int(row[COL_ID])
        rubrics[qid] = {
            "question":         str(row.get(COL_QUESTION, "")).strip(),
            "fully_correct":    str(row.get(c_correct, "")).strip() if c_correct else "",
            "partially_correct": (str(row.get(c_partial, "")).strip()
                                  if c_partial and pd.notna(row.get(c_partial)) else ""),
            "fully_incorrect":  str(row.get(c_incorrect, "")).strip() if c_incorrect else "",
            "category":         (str(row.get(c_category, "")).strip()
                                  if c_category and pd.notna(row.get(c_category)) else ""),
        }
    return rubrics


def load_checkpoint(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "last_updated": now_iso(),
        "original_file": "",
        "judge_models": JUDGE_MODELS,
        "completed_grades": {},
    }


def save_checkpoint(data: dict, path: str):
    data["last_updated"] = now_iso()
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


# -- Core grading function ------------------------------------------------------

def grade_response(client: OpenAI, judge_model: str, prompt: str, reasoning_effort: str = None,
                   retries: int = 3, provider_orders: dict = None) -> dict:
    """
    Call a judge model and parse its JSON response.
    Returns {"grade": ..., "justification": ...} or raises on repeated failure.
    """
    for attempt in range(retries):
        content = None
        # Provider routing: always prefer the cheapest endpoint (sort="price"), and require
        # Zero Data Retention on the first attempt. On ANY error -- no ZDR endpoint, a
        # content-filter refusal, a parse failure, truncation, etc. -- the retries drop the
        # ZDR requirement so a less-constrained (still cheapest) provider can complete the grade.
        use_zdr = (attempt == 0)
        try:
            provider = {"zdr": use_zdr, "sort": "price"}
            selected_providers = (provider_orders or {}).get(judge_model)
            if selected_providers:
                provider = {"zdr": use_zdr, "order": selected_providers,
                            "only": selected_providers, "allow_fallbacks": True}
            extra_body = {"provider": provider}
            if reasoning_effort and str(reasoning_effort).strip().lower() not in ("none", "disabled", "false", ""):
                extra_body["reasoning"] = {
                    "effort": reasoning_effort
                }

            # Stream and accumulate the completion SILENTLY. Streaming (vs a blocking non-stream
            # call) avoids the hang where a provider buffers a long response and the single
            # create() read never returns. Only the message content carries the JSON verdict;
            # reasoning tokens are ignored.
            stream = client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=TEMPERATURE,
                extra_body=extra_body,
                stream=True,
            )
            parts, finish_reason = [], None
            for ev in stream:
                if not ev.choices:
                    continue
                delta = ev.choices[0].delta
                if getattr(delta, "content", None):
                    parts.append(delta.content)
                if ev.choices[0].finish_reason:
                    finish_reason = ev.choices[0].finish_reason
            content = "".join(parts)
            raw = content.strip() if content else ""
            
            # Remove thinking blocks if present
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            
            # Extract JSON object block
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                raw = json_match.group(0)
            else:
                # Strip markdown code fences if present as fallback
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)
                raw = raw.strip()
                
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                # Salvage ONLY a complete-but-malformed verdict -- typically an UNESCAPED
                # double quote inside the justification (e.g. mentioning "extra terrestrials").
                # A TRUNCATED response is NOT salvaged: a cut-off justification makes the grade
                # unreliable, so it stays a real error and re-runs rather than storing a
                # half-written verdict. Salvage requires: not length-truncated, the text ends
                # with a closing brace, a valid grade, AND a complete non-empty justification.
                looks_complete = finish_reason != "length" and raw.rstrip().endswith("}")
                gm = re.search(r'"grade"\s*:\s*"\s*(correct|partial|incorrect)\s*"', raw, re.IGNORECASE)
                jm = re.search(r'"justification"\s*:\s*"(.*\S)"\s*\}\s*$', raw, re.DOTALL)
                if not (looks_complete and gm and jm):
                    raise
                parsed = {"grade": gm.group(1), "justification": jm.group(1).strip()}

            grade = parsed.get("grade", "").lower().strip()
            if grade not in VALID_GRADES:
                raise ValueError(f"Unexpected grade '{grade}'")
            return {
                "grade": grade,
                "justification": parsed.get("justification", "").strip(),
            }
        except Exception as e:
            wait = 2 ** attempt
            # Keep high-concurrency runs readable. Detailed exception / raw-model
            # output is still available on demand for debugging.
            reason = "returned invalid JSON" if isinstance(e, json.JSONDecodeError) else type(e).__name__
            next_step = f"retrying in {wait}s{' without ZDR' if use_zdr else ''}"
            print(f"    ⚠️ {slugify(judge_model)} attempt {attempt + 1}/{retries}: {reason}; {next_step}.")
            if os.getenv("TRAP_QA_VERBOSE_ERRORS"):
                print(f"      Detail: {e}\n      Raw response: {content!r}")
            time.sleep(wait)
    raise RuntimeError(f"Judge {judge_model} failed after {retries} attempts.")


# -- Compile checkpoint -> flat CSV ---------------------------------------------

def compile_to_csv(checkpoint: dict, responses_df: pd.DataFrame, rubrics: dict,
                   base_filename: str):
    """Compile the progress JSON into flat CSV/Excel and per-judge CSVs."""
    os.makedirs(EVALUATED_DIR, exist_ok=True)
    judges = checkpoint.get("judge_models", JUDGE_MODELS)
    completed = checkpoint.get("completed_grades", {})

    has_decider_data = USE_DECIDER or any(
        "decider" in mdata
        for model_data in completed.values()
        for mdata in model_data.values()
    )

    model_cols = [c for c in responses_df.columns if c not in (COL_ID, COL_QUESTION)]

    # -- Build flat rows --------------------------------------------------------
    rows = []
    for qid_str, model_data in completed.items():
        qid = int(qid_str)
        rubric = rubrics.get(qid, {})
        q_text = rubric.get("question", "")
        # Find original response text
        q_row = responses_df[responses_df[COL_ID] == qid]

        for model, mdata in model_data.items():
            if model not in model_cols:
                continue  # candidate not in the responses file (e.g. a swapped-out
                          # model still lingering in a seeded checkpoint) -> exclude
            response_text = ""
            if not q_row.empty and model in q_row.columns:
                response_text = str(q_row.iloc[0][model])

            row = {
                "ID": qid,
                "Question": q_text,
                "Category": rubric.get("category", ""),
                "Model": model,
                "Response": response_text,
            }
            for j, judge in enumerate(judges, 1):
                j_data = mdata.get("judges", {}).get(judge, {})
                row[f"Judge{j}_Model"]         = judge
                row[f"Judge{j}_Grade"]         = j_data.get("grade", "")
                row[f"Judge{j}_Justification"] = j_data.get("justification", "")

            if has_decider_data:
                dec_data = mdata.get("decider", {})
                row["Decider_Model"] = (dec_data.get("model") or DECIDER_MODEL) if "decider" in mdata else ""
                row["Decider_Grade"] = dec_data.get("grade", "")
                row["Decider_Justification"] = dec_data.get("justification", "")

            rows.append(row)

    if not rows:
        print("WARNING: No completed grades to compile yet.")
        return

    flat_df = pd.DataFrame(rows).sort_values(["ID", "Model"]).reset_index(drop=True)

    run_dir = os.path.join(EVALUATED_DIR, base_filename)
    os.makedirs(run_dir, exist_ok=True)
    out_csv   = os.path.join(run_dir, f"graded_{base_filename}.csv")
    flat_df.to_csv(out_csv, index=False)
    print(f"  Saved: Flat graded table -> {out_csv}")

    print(f"\nCompiled {len(rows)} graded rows.")


# -- Main -----------------------------------------------------------------------

def main():
    global JUDGE_MODELS, DECIDER_MODEL, USE_DECIDER   # set per-run from the selected folder (see below)
    parser = argparse.ArgumentParser(description="TRAP-QA Multi-Judge Grader")
    parser.add_argument("--file", type=str, default=None,
                        help="Generated responses filename to grade (from data/generated/)")
    parser.add_argument("--compile-only", action="store_true",
                        help="Skip grading; only compile existing progress to CSV")
    parser.add_argument("--range", type=str, default=None,
                        help="Question IDs/ranges to grade (e.g. '1, 3-54, 73-78')")
    parser.add_argument("--name", "-n", type=str, default=None,
                        help=f"Evaluated run/output folder name -- resume it if it exists, else create it. "
                             f"Default: config.RUN_NAME (currently '{RUN_NAME}').")
    parser.add_argument("--rerun-errors", "-r", action="store_true",
                        help="Automatically re-run/retry any evaluations that ended in an error")
    parser.add_argument("--dataset", "-d", type=str, default=None,
                        help="Custom rubric/dataset filename (from data/raw/) or path")
    parser.add_argument("--rerun-judges", "-rj", type=str, default=None,
                        help="Comma-separated list of judge model names/substrings to clear and rerun (e.g. 'gemini,gpt-5.5')")
    parser.add_argument("--overwrite", "-o", type=str, default=None,
                        help="Question IDs/ranges to force re-grade (clear + redo even if complete), "
                             "while the rest of --range just resumes. E.g. --range \"1-275\" --overwrite \"7, 100-102\"")
    parser.add_argument("--workers", "-w", type=int, default=16,
                        help="Number of questions to grade concurrently (default 16)")
    args = parser.parse_args()
    if args.workers < 1:
        args.workers = 1

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not found. Add it to your .env file.")
        sys.exit(1)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/cmu-impactlab/TRAP-QA_Public",
            "X-Title": "TRAP-QA Benchmark",
        },
    )

    os.makedirs(EVALUATED_DIR, exist_ok=True)

    # -- Select and load the generated file -------------------------------------
    gen_path = select_generated_file(args.file)
    print(f"\nGrading: {os.path.basename(gen_path)}")

    responses_df = load_responses(gen_path)
    model_cols = [c for c in responses_df.columns if c not in (COL_ID, COL_QUESTION)]
    print(f"   {len(responses_df)} questions x {len(model_cols)} models")
    print(f"   Models: {', '.join(model_cols)}")

    # -- Load rubrics -----------------------------------------------------------
    dataset_path = select_dataset_file(args.dataset)
    print(f"Loading rubrics from: {os.path.basename(dataset_path)}")
    rubrics = load_rubrics(dataset_path)
    print(f"   Rubrics loaded for {len(rubrics)} questions")

    # -- Select question range --------------------------------------------------
    valid_ids = responses_df[COL_ID].dropna().astype(int).tolist()
    
    if args.compile_only:
        selected_ids = valid_ids
    elif args.range:
        selected_ids = parse_ranges(args.range, valid_ids)
        if not selected_ids:
            print("ERROR: No valid question IDs selected via --range.")
            sys.exit(1)
    else:
        min_id, max_id = min(valid_ids), max(valid_ids)
        print("\n" + "="*50)
        print("❓ QUESTION RANGE SELECTION")
        print("="*50)
        print(f"Available IDs range from {min_id} to {max_id} (Total: {len(valid_ids)} questions)")
        while True:
            q_choice = input("\nEnter question IDs/ranges (e.g. '1, 3-54, 73-78'), Enter for 'all' (or 'q' to quit): ").strip()
            if q_choice.lower() in ("q", "quit", "exit"):
                print("Exiting grader.")
                sys.exit(0)
            if q_choice == "":
                q_choice = "all"
            selected_ids = parse_ranges(q_choice, valid_ids)
            if selected_ids:
                break
            print("No valid questions selected. Please try again.")

    # -- Evaluated output folder ------------------------------------------------
    # Default = config.RUN_NAME.
    #   --name NAME    : that folder, non-interactively -- resume if it exists, else create it.
    #   --compile-only : the default, no prompt.
    # Otherwise choose interactively:
    #   RESUME -> pick an existing folder from data/evaluated/.
    #   CREATE -> pick a cost tier (high/low) and a mode (jury fusion / single grader); the folder
    #            is named "<panel>-panel" (fusion) or "<panel>-single" (single grader).
    if args.name:
        base_filename = safe_filename(args.name)
    elif args.compile_only:
        base_filename = RUN_NAME
    else:
        existing = sorted(
            d for d in os.listdir(EVALUATED_DIR)
            if os.path.isdir(os.path.join(EVALUATED_DIR, d)) and not d.startswith(".")
        ) if os.path.isdir(EVALUATED_DIR) else []
        print("\n" + "=" * 50)
        print("📁 EVALUATED RUN FOLDER")
        print("=" * 50)
        choice = "c"
        if existing:
            choice = input("Resume an existing run or create a new one? [r/c] (Enter = create): ").strip().lower()
        if choice in ("r", "resume") and existing:
            print("\nExisting runs in data/evaluated/:")
            for i, d in enumerate(existing, 1):
                print(f"  {i}: {d}")
            while True:
                pick = input(f"\nPick a run to resume (1-{len(existing)}): ").strip()
                if pick.isdigit() and 1 <= int(pick) <= len(existing):
                    base_filename = existing[int(pick) - 1]
                    break
                print(f"Invalid choice. Enter a number 1-{len(existing)}.")
        else:
            panel = input("\nCost tier -- [h]igh-cost or [l]ow-cost? (Enter = high-cost): ").strip().lower()
            panel = "low-cost" if panel in ("l", "low", "low-cost") else "high-cost"
            m = input("Mode -- [1] jury fusion (3 judges + decider) or [2] single grader? (Enter = 1): ").strip()
            base_filename = f"{panel}-{'single' if m == '2' else 'panel'}"
        print(f"-> Using evaluated folder: {base_filename}")

    filtered_df = responses_df[responses_df[COL_ID].isin(selected_ids)]

    # -- Load or init checkpoint ------------------------------------------------
    run_dir = os.path.join(EVALUATED_DIR, base_filename)
    os.makedirs(run_dir, exist_ok=True)
    checkpoint_path = os.path.join(run_dir, f"graded_{base_filename}_progress.json")
    checkpoint = load_checkpoint(checkpoint_path)

    # Judges, decider, and fusion on/off for this run, from the folder name (panel + mode).
    JUDGE_MODELS, DECIDER_MODEL, USE_DECIDER = run_config(base_filename)
    provider_models = list(JUDGE_MODELS)
    if USE_DECIDER and DECIDER_MODEL not in provider_models:
        provider_models.append(DECIDER_MODEL)
    provider_orders = choose_provider_orders(provider_models, api_key)
    checkpoint["judge_models"] = JUDGE_MODELS

    # -- Detect deprecated/mismatching judges in checkpoint --------------------
    deprecated_judges = set()
    for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
        for model, mdata in model_data.items():
            for judge in mdata.get("judges", {}).keys():
                if judge not in JUDGE_MODELS:
                    deprecated_judges.add(judge)
                    
    if deprecated_judges:
        print("\n" + "=" * 50)
        print("⚠️ DEPRECATED JUDGE(S) DETECTED")
        print("=" * 50)
        print("The checkpoint contains evaluations from judge(s) not in current config:")
        for dj in deprecated_judges:
            print(f"  - {dj}")
        confirm_prune = input("\nDo you want to clean up/remove these deprecated judges from the checkpoint? (y/n, press Enter for y): ").strip().lower()
        if confirm_prune in ("", "y", "yes"):
            pruned_count = 0
            for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
                for model, mdata in model_data.items():
                    for dj in list(mdata.get("judges", {}).keys()):
                        if dj in deprecated_judges:
                            del mdata["judges"][dj]
                            pruned_count += 1
                            if "decider" in mdata:
                                del mdata["decider"]
            print(f"Cleaned up {pruned_count} deprecated judge evaluations.")

    # -- Detect stale decider (model changed) in checkpoint --------------------
    # The decider is a ROLE, not a fixed model. If config.DECIDER_MODEL changed
    # (e.g. claude -> gpt-5.5), existing decider verdicts were produced by a
    # different model and must be re-run. Legacy deciders saved without a
    # "model" field are also treated as stale so they get refreshed.
    if USE_DECIDER and not args.compile_only:
        stale_deciders = 0
        for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
            for model, mdata in model_data.items():
                dec = mdata.get("decider")
                if dec and dec.get("model") != DECIDER_MODEL:
                    stale_deciders += 1
        if stale_deciders:
            print("\n" + "=" * 50)
            print("⚠️ STALE DECIDER(S) DETECTED")
            print("=" * 50)
            print(f"{stale_deciders} decider verdict(s) were produced by a model other than")
            print(f"the current DECIDER_MODEL ({slugify(DECIDER_MODEL)}).")
            confirm_dec = input("Clear them so they are re-run with the current decider? (y/n, press Enter for y): ").strip().lower()
            if confirm_dec in ("", "y", "yes"):
                cleared = 0
                for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
                    for model, mdata in model_data.items():
                        dec = mdata.get("decider")
                        if dec and dec.get("model") != DECIDER_MODEL:
                            del mdata["decider"]
                            cleared += 1
                print(f"Cleared {cleared} stale decider verdict(s); they will be re-run.")

    checkpoint["original_file"] = os.path.basename(gen_path)
    checkpoint["judge_models"] = JUDGE_MODELS
    save_checkpoint(checkpoint, checkpoint_path)

    if args.compile_only:
        print("\nCompile-only mode - skipping grading.")
        compile_to_csv(checkpoint, responses_df, rubrics, base_filename)
        return

    # -- Force re-grade specific questions (--overwrite) -----------------------
    # Clear the chosen IDs' grades in memory so they count as remaining work and get
    # re-graded, while the rest of --range simply resumes. Disk is only updated once
    # grading actually proceeds, so cancelling at the prompt leaves the data untouched.
    if args.overwrite:
        ow_all = set(parse_ranges(args.overwrite, valid_ids))
        overwrite_ids = ow_all & set(selected_ids)
        cleared = 0
        for qid in overwrite_ids:
            qs = str(qid)
            for model in list(checkpoint.get("completed_grades", {}).get(qs, {}).keys()):
                del checkpoint["completed_grades"][qs][model]
                cleared += 1
        if overwrite_ids:
            print(f"--overwrite: cleared {cleared} cell(s) across {len(overwrite_ids)} question(s) "
                  f"({', '.join(map(str, sorted(overwrite_ids)))}) to force re-grade.")
        if ow_all - overwrite_ids:
            print(f"  NOTE: --overwrite IDs outside --range are ignored: "
                  f"{', '.join(map(str, sorted(ow_all - overwrite_ids)))}")

    # -- Check for overwriting completed evaluations ---------------------------
    def _is_completed_base(model_entry):
        judges_ok = len(model_entry.get("judges", {})) == len(JUDGE_MODELS)
        if USE_DECIDER:
            decider_ok = "decider" in model_entry
        else:
            decider_ok = True
        return judges_ok and decider_ok

    base_done_pairs = sum(
        1 for qid_str, md in checkpoint.get("completed_grades", {}).items()
        if int(qid_str) in selected_ids
        for model in md
        if _is_completed_base(md[model])
    )

    overwrite_completed = False
    judges_to_clear = set()

    if args.rerun_judges:
        parts = [p.strip().lower() for p in args.rerun_judges.split(",") if p.strip()]
        for part in parts:
            matched = False
            for j in JUDGE_MODELS:
                if part in j.lower():
                    judges_to_clear.add(j)
                    matched = True
            if not matched:
                print(f"WARNING: No active judge model matches '{part}'")
        if judges_to_clear:
            print(f"CLI option selected to clear/rerun: {', '.join(slugify(j) for j in judges_to_clear)}")
    elif base_done_pairs > 0:
        print(f"\n⚠️  Found {base_done_pairs} previously completed evaluations for the selected question IDs in this checkpoint.")
        confirm_rerun = input("Do you want to overwrite/rerun some of them? (y/n, press Enter to skip): ").strip().lower()
        if confirm_rerun in ("y", "yes", "overwrite"):
            print("\n  What do you want to re-grade?")
            print("    1: Specific candidate model(s) on specific question(s)  (e.g. you updated a model's response)")
            print("    2: Specific judge(s) across the range")
            print("    3: Everything in the selected range")
            mode = input("  Select (1/2/3, press Enter for 1): ").strip()

            if mode == "3":
                overwrite_completed = True
            elif mode == "2":
                print("\nActive judges:")
                for idx, judge in enumerate(JUDGE_MODELS, 1):
                    print(f"  {idx}: {judge}")
                choice = input("\nSelect judge model(s) to clear and rerun (e.g. '3' or '2,3', or press Enter for ALL): ").strip()
                if choice:
                    for part in [p.strip() for p in choice.split(',') if p.strip()]:
                        if part.isdigit() and 1 <= int(part) <= len(JUDGE_MODELS):
                            judges_to_clear.add(JUDGE_MODELS[int(part) - 1])
                        else:
                            matched = [j for j in JUDGE_MODELS if part.lower() in j.lower()]
                            if matched:
                                judges_to_clear.update(matched)
                            else:
                                print(f"Warning: could not parse '{part}' as a judge number or name.")
                else:
                    overwrite_completed = True
            else:
                # Mode 1: re-grade specific candidate model(s) on specific question(s) -- the
                # case where a candidate's response changed, so that cell's verdict is stale.
                print("\nCandidate models:")
                for idx, m in enumerate(model_cols, 1):
                    print(f"  {idx}: {m}")
                msel = input("\nCandidate model(s) to re-grade (number/substring, comma-sep, Enter = all): ").strip()
                if msel:
                    chosen = set()
                    for part in [p.strip() for p in msel.split(',') if p.strip()]:
                        if part.isdigit() and 1 <= int(part) <= len(model_cols):
                            chosen.add(model_cols[int(part) - 1])
                        else:
                            chosen.update(m for m in model_cols if part.lower() in m.lower())
                else:
                    chosen = set(model_cols)
                qsel = input("Question IDs/ranges to re-grade (e.g. '22' or '1-50', Enter = whole range): ").strip()
                ow_qids = (set(parse_ranges(qsel, valid_ids)) & set(selected_ids)) if qsel else set(selected_ids)
                if not chosen:
                    print("  No candidate models matched; nothing overwritten.")
                elif not ow_qids:
                    print("  No questions matched the selected range; nothing overwritten.")
                else:
                    n = 0
                    for qid in ow_qids:
                        qs = str(qid)
                        for model in list(checkpoint.get("completed_grades", {}).get(qs, {}).keys()):
                            if model in chosen:
                                del checkpoint["completed_grades"][qs][model]
                                n += 1
                    print(f"  Cleared {n} cell(s): {', '.join(slugify(m) for m in sorted(chosen))} "
                          f"x {len(ow_qids)} question(s) -> will be re-graded.")

    # -- Check for previous errors in the remaining checkpoint -----------------
    error_pairs_count = 0
    if not overwrite_completed:
        for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
            if int(qid_str) not in selected_ids:
                continue
            for model, mdata in model_data.items():
                has_err = False
                for judge, jdata in mdata.get("judges", {}).items():
                    if judge in JUDGE_MODELS and judge not in judges_to_clear and jdata.get("grade") == "error":
                        has_err = True
                if USE_DECIDER and mdata.get("decider", {}).get("grade") == "error" and not any(j in judges_to_clear for j in JUDGE_MODELS):
                    has_err = True
                if has_err:
                    error_pairs_count += 1

    rerun_errors = args.rerun_errors
    if error_pairs_count > 0 and not args.rerun_errors:
        print(f"\n⚠️  Found {error_pairs_count} previously failed evaluations (API/decider errors) in this checkpoint.")
        confirm_rerun = input("Do you want to re-run/retry these failed evaluations? (y/n, press Enter for y): ").strip().lower()
        if confirm_rerun in ("", "y", "yes"):
            rerun_errors = True

    # -- Grading loop -----------------------------------------------------------
    total_pairs   = len(filtered_df) * len(model_cols)
    
    def is_completed(model_entry):
        for judge in JUDGE_MODELS:
            if judge in judges_to_clear:
                return False
            if judge not in model_entry.get("judges", {}):
                return False
            if rerun_errors and model_entry["judges"][judge].get("grade") == "error":
                return False
        if USE_DECIDER:
            if "decider" not in model_entry:
                return False
            if rerun_errors and model_entry.get("decider", {}).get("grade") == "error":
                return False
        return True

    if overwrite_completed:
        done_pairs = 0
    else:
        done_pairs = sum(
            1 for qid_str, md in checkpoint["completed_grades"].items()
            if int(qid_str) in selected_ids
            for model in md
            if is_completed(md[model])
        )
    remaining_pairs = total_pairs - done_pairs

    print("\n" + "="*50)
    print("📋 GRADING CONFIGURATION SUMMARY")
    print("="*50)
    print(f"  Generated Responses File: {os.path.basename(gen_path)}")
    print(f"  Rubric File:       {os.path.basename(dataset_path)}")
    print(f"  Evaluated Folder:  {base_filename}")
    if len(selected_ids) == len(valid_ids):
        print(f"  Question IDs:      All {len(valid_ids)} questions")
    else:
        if len(selected_ids) <= 20:
            print(f"  Question IDs:      {', '.join(map(str, selected_ids))}")
        else:
            print(f"  Question IDs:      {len(selected_ids)} selected questions (e.g. {selected_ids[0]}...{selected_ids[-1]})")
    print(f"  Candidate Models:  {len(model_cols)} models ({', '.join(model.split('/')[-1] for model in model_cols)})")
    decider_suffix = f" (+ Decider: {DECIDER_MODEL.split('/')[-1]})" if USE_DECIDER else ""
    print(f"  Judge Models:      {', '.join(judge.split('/')[-1] for judge in JUDGE_MODELS)}{decider_suffix}")
    print(f"  Total Pairs:       {total_pairs} pairs")
    print(f"  Already Completed: {done_pairs}/{total_pairs} pairs")
    print(f"  Re-write/Rerun Completed: {'Yes' if overwrite_completed else 'No'}")
    print(f"  Re-run Errors:     {'Yes' if rerun_errors else 'No'}")
    print(f"  Remaining Work:    {remaining_pairs} pairs")
    print(f"  Concurrency:       {args.workers} workers (across question IDs)")
    print("="*50)

    if remaining_pairs > 0:
        confirm = input(f"\nProceed with grading the remaining {remaining_pairs} pairs? (y/n, press Enter for y): ").strip().lower()
        if confirm not in ("", "y", "yes"):
            print("Grading cancelled. Exiting.")
            sys.exit(0)
    else:
        print("\nAll evaluations are already completed. Compiling final results and exiting.")
        compile_to_csv(checkpoint, responses_df, rubrics, base_filename)
        sys.exit(0)

    # Perform the actual reset/clearing on disk now that grading is confirmed
    if overwrite_completed:
        for qid in selected_ids:
            qid_str = str(qid)
            if qid_str in checkpoint.get("completed_grades", {}):
                for model in model_cols:
                    if model in checkpoint["completed_grades"][qid_str]:
                        del checkpoint["completed_grades"][qid_str][model]
        save_checkpoint(checkpoint, checkpoint_path)
        print("Completed evaluations have been reset/cleared for the selected range.")
    elif judges_to_clear:
        cleared_count = 0
        for qid in selected_ids:
            qid_str = str(qid)
            if qid_str in checkpoint.get("completed_grades", {}):
                for model in model_cols:
                    if model in checkpoint["completed_grades"][qid_str]:
                        model_entry = checkpoint["completed_grades"][qid_str][model]
                        model_cleared = False
                        for judge in list(model_entry.get("judges", {}).keys()):
                            if judge in judges_to_clear:
                                del model_entry["judges"][judge]
                                cleared_count += 1
                                model_cleared = True
                        if model_cleared:
                            if "decider" in model_entry:
                                del model_entry["decider"]
        if cleared_count > 0:
            save_checkpoint(checkpoint, checkpoint_path)
            print(f"Cleared {cleared_count} judge evaluations for the selected judges.")

    # -- Concurrent grading: one worker per question ----------------------------
    # Questions are independent, so they grade in parallel (up to --workers). Within
    # a question the model cells run in order, and within each cell the judges run
    # before the decider (the decider depends on the judges). Every mutation of the
    # shared checkpoint and every save happens under `checkpoint_lock`, so the dict is
    # never serialized mid-write and the atomic save's temp file is never clobbered.
    start_time = time.time()
    checkpoint_lock = threading.Lock()
    print_lock = threading.Lock()

    def log(msg):
        with print_lock:
            print(msg)

    def commit(qid_str, model, judges, decider):
        """Write a cell's current grades into the shared checkpoint and save (locked)."""
        entry = {"judges": dict(judges)}
        if decider is not None:
            entry["decider"] = decider
        with checkpoint_lock:
            checkpoint["completed_grades"].setdefault(qid_str, {})[model] = entry
            save_checkpoint(checkpoint, checkpoint_path)

    def grade_cell(qid, qid_str, model, response_text, rubric):
        # Snapshot any existing grades for this cell (resume / --rerun-errors). Each
        # (qid, model) cell is submitted once and owned by exactly one worker, so this cell is
        # never touched elsewhere; all checkpoint reads/writes are under checkpoint_lock.
        with checkpoint_lock:
            existing = checkpoint["completed_grades"].get(qid_str, {}).get(model, {})
            judges = dict(existing.get("judges", {}))
            decider = existing.get("decider")
        if rerun_errors:
            judges = {j: jd for j, jd in judges.items() if jd.get("grade") != "error"}
            if decider and decider.get("grade") == "error":
                decider = None

        # Judges first (sequential within the cell).
        for judge in JUDGE_MODELS:
            if judge in judges:
                continue
            log(f"  Q{qid:>3} | {model.split('/')[-1]:<25} | Judge: {slugify(judge)} | {time.time() - start_time:.1f}s")
            full_prompt = build_grading_prompt(
                question=rubric["question"],
                rubric_correct=rubric["fully_correct"],
                rubric_partial=rubric["partially_correct"],
                rubric_incorrect=rubric["fully_incorrect"],
                response=response_text,
            )
            try:
                judges[judge] = grade_response(client, judge, full_prompt, reasoning_effort=JUDGE_REASONING_EFFORT,
                                               provider_orders=provider_orders)
            except Exception as e:
                log(f"    ERROR: Q{qid} {slugify(model)} judge {slugify(judge)}: {e}")
                judges[judge] = {"grade": "error", "justification": str(e)}
            commit(qid_str, model, judges, decider)

        # Decider after the judges (it depends on them).
        if USE_DECIDER:
            active_judges_ok = all(
                j in judges and judges[j].get("grade") != "error" for j in JUDGE_MODELS
            )
            if active_judges_ok and (decider is None or decider.get("grade") == "error"):
                log(f"  Q{qid:>3} | {model.split('/')[-1]:<25} | Decider: {slugify(DECIDER_MODEL)} | {time.time() - start_time:.1f}s")
                decider_prompt = build_decider_prompt(
                    question=rubric["question"],
                    rubric_correct=rubric["fully_correct"],
                    rubric_partial=rubric["partially_correct"],
                    rubric_incorrect=rubric["fully_incorrect"],
                    response=response_text,
                    judge_results=judges,
                )
                try:
                    decider = grade_response(client, DECIDER_MODEL, decider_prompt,
                                             reasoning_effort=DECIDER_REASONING_EFFORT,
                                             provider_orders=provider_orders)
                    decider["model"] = DECIDER_MODEL
                except Exception as e:
                    log(f"    ERROR in Decider: Q{qid} {slugify(model)}: {e}")
                    decider = {"grade": "error", "justification": str(e), "model": DECIDER_MODEL}
                commit(qid_str, model, judges, decider)

    # Build the flat list of independent (question, model) cells. Each cell is fully
    # self-contained -- its own judges, then its own decider -- with no cross-cell dependency,
    # so we distribute WORKERS across cells (not just across questions). This keeps all workers
    # busy even when re-grading a few questions x many candidate models.
    cells = []
    for _, q_row in filtered_df.iterrows():
        qid = int(q_row[COL_ID])
        rubric = rubrics.get(qid)
        if not rubric:
            log(f"WARNING: No rubric found for question ID {qid}, skipping.")
            continue
        qid_str = str(qid)
        for model in model_cols:
            response_text = str(q_row.get(model, ""))
            if not response_text or response_text.strip().lower() in ("nan", "none", ""):
                continue
            cells.append((qid, qid_str, model, response_text, rubric))

    def process_cell(cell):
        qid, qid_str, model, response_text, rubric = cell
        try:
            grade_cell(qid, qid_str, model, response_text, rubric)
        except Exception as e:
            log(f"    ERROR: unexpected failure on Q{qid} {slugify(model)}: {e}")

    print(f"\nGrading {len(cells)} response cell(s) with up to {args.workers} concurrent worker(s)...\n")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_cell, c): (c[0], c[2]) for c in cells}
        for fut in as_completed(futures):
            err = fut.exception()
            if err:
                qid, model = futures[fut]
                log(f"WARNING: cell Q{qid} {slugify(model)} task crashed: {type(err).__name__}: {err}")

    total_time = time.time() - start_time
    
    # Scan for any errors remaining in the checkpoint
    final_errors = []
    for qid_str, model_data in checkpoint.get("completed_grades", {}).items():
        if int(qid_str) not in selected_ids:
            continue
        for model, mdata in model_data.items():
            for judge, jdata in mdata.get("judges", {}).items():
                if jdata.get("grade") == "error":
                    final_errors.append((qid_str, model, judge, jdata.get("justification", "")))
            if USE_DECIDER and mdata.get("decider", {}).get("grade") == "error":
                final_errors.append((qid_str, model, "Decider", mdata["decider"].get("justification", "")))

    print("\n" + "="*50)
    print("🏁 GRADING RUN COMPLETE")
    print("="*50)
    print(f"  Total Time:   {total_time:.1f}s")
    if final_errors:
        print(f"  Errors:       {len(final_errors)} failed evaluations remaining in this checkpoint!")
        print("\nFailed Entries Summary:")
        for qid_str, model, judge, msg in final_errors[:15]:
            print(f"    - QID {qid_str:>3} | Model: {model.split('/')[-1]:<25} | Judge: {judge.split('/')[-1]} -> {msg[:60]}...")
        if len(final_errors) > 15:
            print(f"    - ... and {len(final_errors) - 15} more errors.")
        print("\nTip: You can re-run the script with -r to retry these failed evaluations.")
    else:
        print("  Errors:       0 (All selected evaluations completed successfully!)")
    print("="*50 + "\n")

    compile_to_csv(checkpoint, responses_df, rubrics, base_filename)


if __name__ == "__main__":
    main()
