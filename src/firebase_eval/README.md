# Human-evaluation workflow

This folder contains the local administration workflow for TRAP-QA human
evaluation. The deployed participant app is in
`human_evaluation_webapp/`; do not put service-account files, participant
codes, or any private review material in that app or in Git.

The supported workflow has three commands:

| Command | Purpose |
| --- | --- |
| `create_human_evaluation_run.py` | Validate and create one new immutable Firebase run with its participant codes. |
| `export_human_evaluation_results.py` | Validate the completed combined human-evaluation bundle and refresh its public evaluator configuration data. |
| `regenerate_human_evaluation_analysis.py` | Regenerate the paper-facing validation workbook, Markdown report, and figures from the self-contained public result bundle. |

All paths below are relative to the repository root.

## Firebase credentials

Set the ignored repo-root `.env` entry to the service-account JSON for the
intended Firebase / Google Cloud project:

```text
FIREBASE_SERVICE_ACCOUNT=secrets/trap-qa-human-evaluations-2-service-account.json
```

Never print, commit, move, or share that key. Real run creation checks the
service account's Firebase project ID before it writes Firestore. Dry runs do
not initialise Firebase, make Firestore reads, create documents, or create
participant codes.

## 1. Create a run

First validate the intended source and sampling inputs locally:

```powershell
python src/firebase_eval/create_human_evaluation_run.py `
  --evaluated-csv data/evaluated/<completed-run>/graded_<completed-run>.csv `
  --dataset data/raw/TRAP-QA.xlsx `
  --project-name human_eval_new_run_v1 `
  --participants 2 `
  --tasks-per-participant 75 `
  --sampling-seed 42 `
  --dry-run
```

The dry run prints the available response-pair count and planned assignment
count. After reviewing it, remove `--dry-run` to create a **brand-new**
Firestore run and its participant codes. A real run refuses to use a service
account for any Firebase project other than
`trap-qa-human-evaluations-2`, unless you explicitly set
`--expected-firebase-project`.

Use a distinct project name for every run. Existing runs and submitted work
are immutable.

## 2. Export the public result bundle

After the completed Firebase snapshots have been combined into the canonical
human-evaluation bundle, refresh its evaluator configuration data for the one
portable file shared with viewers:

```powershell
python src/firebase_eval/export_human_evaluation_results.py --dry-run
python src/firebase_eval/export_human_evaluation_results.py --overwrite
```

By default this reads:

```text
data/human_evaluation/result.json
```

and rewrites the same canonical file:

```text
data/human_evaluation/result.json
```

The output is ordinary JSON—not a custom extension. It validates coverage of
all evaluator rotations and carries 16 configurations: eight individual
grades and eight jury-fusion grades. It leaves the rubrics out: they stay in
`data/raw/TRAP-QA.xlsx`, and the viewer reads them from there. Open it in:

```text
viewer/human_evaluation_viewer.html
```

Use `--input` and `--output` to work with a separate source or destination.
The exporter does not contact Firebase. When input and output are the same
(the default), `--overwrite` refreshes that canonical bundle in place.

## 3. Regenerate paper-facing analysis

Use the same self-contained result bundle to rebuild the repository record and
paper figures:

```powershell
python src/firebase_eval/regenerate_human_evaluation_analysis.py --dry-run
python src/firebase_eval/regenerate_human_evaluation_analysis.py
```

The default outputs are:

```text
data/validation/validation.xlsx
data/validation/validation_report.md
data/validation/figures/
```

Pass `--bundle` to select a specific result JSON and `--output-dir` for a
separate analysis destination. This command is entirely local; it does not
query or modify Firebase.

## Data boundaries

- `data/human_evaluation/result.json` is the canonical result shown by the public
  viewer and used to regenerate validation analysis. It never contains the rubrics.
- Firebase snapshots and local setup files may contain participant-facing or
  operational metadata. Keep them out of publication exports unless they are
  deliberately anonymised.
