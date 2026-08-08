import json
import os
import argparse
import pandas as pd
from collections import Counter

def main():
    parser = argparse.ArgumentParser(description="Analyze grader errors in progress checkpoints.")
    parser.add_argument("folder", type=str, nargs="?", default="reasoning-1-219",
                        help="Name of the run folder in data/evaluated/ to analyze (default: reasoning-1-219)")
    args = parser.parse_args()

    folder = args.folder
    json_path = f"data/evaluated/{folder}/graded_{folder}_progress.json"
    csv_path = f"data/evaluated/{folder}/graded_{folder}.csv"

    if not os.path.exists(json_path):
        print(f"ERROR: Checkpoint file not found: {json_path}")
        return
    if not os.path.exists(csv_path):
        print(f"ERROR: CSV file not found: {csv_path}")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Load CSV to map Question Text
    df = pd.read_csv(csv_path)

    completed = data.get("completed_grades", {})

    errors = []
    for qid_str, model_data in completed.items():
        qid = int(qid_str)
        for model, mdata in model_data.items():
            for judge, jdata in mdata.get("judges", {}).items():
                if jdata.get("grade") == "error":
                    msg = jdata.get("justification", "")
                    
                    # Categorize
                    if "content" in msg.lower() or "unboundlocalerror" in msg.lower() or "referenced before assignment" in msg.lower():
                        cat = "Code Bug (UnboundLocalError)"
                        reason = "UnboundLocalError in run_grader.py (trying to print unassigned local variable 'content' in exception handler)"
                    elif "failed after" in msg.lower() or "timeout" in msg.lower() or "rate limit" in msg.lower() or "api error" in msg.lower():
                        cat = "OpenRouter API Failure"
                        reason = "API request failed all retries (timeouts, rate limits, or model capacity issues)"
                    else:
                        cat = "Other / Unknown"
                        reason = msg
                    
                    errors.append({
                        "qid": qid,
                        "candidate_model": model,
                        "judge_model": judge,
                        "category": cat,
                        "reason": reason,
                        "raw_msg": msg
                    })
            # Also check decider if present
            dec_data = mdata.get("decider", {})
            if dec_data and dec_data.get("grade") == "error":
                msg = dec_data.get("justification", "")
                cat = "Decider API Failure"
                reason = "Decider model failed to grade or resolve consensus"
                errors.append({
                    "qid": qid,
                    "candidate_model": model,
                    "judge_model": "Decider",
                    "category": cat,
                    "reason": reason,
                    "raw_msg": msg
                })

    # Sort by Category, then QID, then Candidate Model
    errors.sort(key=lambda x: (x["category"], x["qid"], x["candidate_model"]))

    # Count statistics
    total_errors = len(errors)
    code_bug_count = sum(1 for e in errors if e["category"] == "Code Bug (UnboundLocalError)")
    api_failure_count = sum(1 for e in errors if e["category"] in ("OpenRouter API Failure", "Decider API Failure"))
    other_count = total_errors - code_bug_count - api_failure_count

    judge_counts = Counter(e["judge_model"] for e in errors)
    judge_breakdown = ", ".join(f"**{count}** from **`{j.split('/')[-1]}`**" for j, count in judge_counts.items())

    # Group errors to summarize distinct questions
    errors_by_qid = {}
    for e in errors:
        qid = e["qid"]
        if qid not in errors_by_qid:
            errors_by_qid[qid] = []
        errors_by_qid[qid].append(e)

    # Construct markdown content
    md = []
    md.append(f"# TRAP-QA {folder} Run: Grader Error Analysis Summary\n\n")
    if total_errors > 0:
        md.append(f"A total of **{total_errors}** evaluation errors were identified in the `{folder}` run. Breakdown of errors by judge: {judge_breakdown}.\n\n")
    else:
        md.append(f"A total of **0** evaluation errors were identified in the `{folder}` run. All evaluations completed successfully!\n\n")

    md.append("## Error Breakdown by Group\n\n")
    md.append("| Category | Count | Description | Action required to resolve |\n")
    md.append("|---|---|---|---|\n")
    md.append(f"| **Code Bug (UnboundLocalError)** | {code_bug_count} | Python local variable scoping issue inside the grader's retry loop. | None (already resolved). |\n")
    md.append(f"| **API Failure** | {api_failure_count} | API request failed all attempts (rate limits, timeouts, or capacity issues). | Run `-r` / `--rerun-errors` in `run_grader.py` to retry them. |\n")
    md.append(f"| **Other / Unknown** | {other_count} | Miscellaneous errors. | N/A |\n\n")

    if total_errors > 0:
        # Section for distinct errors
        md.append("## Summary of Distinct Questions with Judge Errors\n\n")
        md.append(f"There are exactly **{len(errors_by_qid)} distinct questions** with judge errors:\n\n")
        md.append("| Question ID | Question Text | Failed Evaluations Count | Failed Models & Judges |\n")
        md.append("|:---:|---|:---:|---|\n")

        for qid in sorted(errors_by_qid.keys()):
            q_errors = errors_by_qid[qid]
            q_rows = df[df["ID"] == qid]
            q_text = q_rows.iloc[0]["Question"] if not q_rows.empty else "Unknown Question Text"
            
            models_str = ", ".join(f"`{e['candidate_model'].split('/')[-1]}` ({e['judge_model'].split('/')[-1]})" for e in q_errors)
            md.append(f"| **{qid}** | *{q_text}* | **{len(q_errors)}** | {models_str} |\n")

        md.append("\n## Detailed List of Errors\n\n")
        md.append("| Question ID | Candidate Model | Judge Model | Error Category | Raw Error Message |\n")
        md.append("|---|---|---|---|---|\n")
        for e in errors:
            md.append(f"| {e['qid']} | `{e['candidate_model'].split('/')[-1]}` | `{e['judge_model'].split('/')[-1]}` | {e['category']} | `{e['raw_msg']}` |\n")

    # Write to file in folder
    output_dir = f"data/evaluated/{folder}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"error_summary_{folder}.md")

    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(md)

    print(f"Summary generated successfully! Saved to: {output_path}")
    print(f"Total Errors: {total_errors} (Code Bugs: {code_bug_count}, API Failures: {api_failure_count})")

if __name__ == "__main__":
    main()
