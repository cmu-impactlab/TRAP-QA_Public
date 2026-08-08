# TRAP-QA: Benchmarking LLM Robustness Against Subtle Tricks, Traps, and Pitfalls in Cleverly "Silly" Questions

*TRAP-QA = **T**esting **R**obustness **A**gainst **P**itfalls in LLM **Q**uestion **A**nswering.*

**TRAP-QA** is a benchmark of **cleverly "silly" everyday questions** — asks that sound mundane, earnest, or perfectly normal on the surface, but whose asker is deliberately playing dumb: each question pretends ignorance while concealing a subtle, genuine trick, trap, or pitfall. That feigned ignorance is exactly the bait: a model that answers on autopilot instead of thinking it through blurts out a cringeworthy, self-evidently wrong answer — turning genuinely silly where the question only feigns it. The motivating concern is **learned vs. memorized robustness**: a model might handle one *famous* question — like the viral **"Car Wash Problem"** (*"I want to wash my car and the car wash is 50 m away — should I walk or drive?"* — the asker knows the answer full well; the question exists to trick) — because it has seen that exact item before, not because it can genuinely catch the underlying snag. TRAP-QA gathers **294** such questions, across **six categories** of common-sense reasoning (see [Research Context](#research-context)), to test whether that robustness actually generalizes.

This repository contains the full evaluation pipeline — from querying models to grading and aggregating results.

---

## Repository Structure

```text
TRAP-QA/
├── data/
│   ├── raw/
│   │   └── TRAP-QA.xlsx             # Questions + grading rubrics (source of truth)
│   ├── generated/                   # Model responses
│   ├── evaluated/                   # Graded outputs & per-run analysis
│   ├── validation/                  # Human-vs-LLM validation report, workbook, figures
│   ├── comparisons/                 # Judge self-preference report & figure
│   ├── significance/                # Standard errors, paired model tests, reweighted agreement
│   └── human_evaluation/            # Exported human-evaluation bundle (result.json)
│
├── src/
│   ├── config.py                    # Candidate/judge/decider models, scoring weights, paths
│   ├── run_inference.py             # Stage 2: Query the candidate LLMs via OpenRouter
│   ├── run_grader.py                # Stage 3: Multi-judge LLM-as-a-judge grader
│   ├── merge_generated.py           # Optional: Merge split inference response files
│   ├── merge_graded.py              # Optional: Merge split grading checkpoints
│   ├── clear_role.py                # Optional: Clear stored data by role (candidate/judge/decider)
│   ├── analyze.py                   # Stage 4: Metrics, scoreboard, and reports
│   ├── run_rotated_fusions.py       # Rotate the decider role across each panel's members
│   ├── compare_decider_rotation.py  # Compare the rotated fusion runs against each other
│   ├── provider_routing.py          # Provider/route selection for model calls
│   ├── validation.py                # Human-vs-LLM agreement across evaluator configurations
│   ├── compare_1v3.py               # Judge self-preference (own-model vs other-model leniency)
│   ├── significance.py              # Net Score standard errors, paired model tests, reweighted agreement
│   ├── analyze_grading_errors.py    # Optional: Aggregates and reports grading errors
│   └── firebase_eval/               # Firebase human-evaluation admin import/export tools
│
├── human_evaluation_webapp/         # Firebase-hosted participation-code webapp
│
├── viewer/
│   ├── index.html                   # HTML viewer for side-by-side response comparison
│   ├── judge_viewer.html            # Light-mode dashboard & question appraisal explorer
│   └── human_evaluation_viewer.html # Local viewer for the exported human-evaluation bundle
│
├── rft/                             # Section 5.4: GRPO rubric-guided fine-tuning + capability eval
│   ├── run_trapqa_grpo.sh           # Rubric-rewarded GRPO fine-tuning (SLURM)
│   ├── run_trapqa_eval.sh           # Evaluate base vs. tuned on seven public benchmarks
│   ├── trapqa_reward_plugin.py      # GRPO reward: applies each question's rubric to a rollout
│   ├── summarize_eval.py            # Collect every tier into one base/tuned/delta table
│   ├── eval/                        # Result files behind the paper's capability table
│   └── README.md                    # Full setup, environment variables, cluster notes
│
├── requirements.txt
└── .env                             # OPENROUTER_API_KEY and local admin paths (not committed)
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up your API key
Create a `.env` file in the repo root:
```
OPENROUTER_API_KEY=sk-or-...
```

### 3. Run inference (Stage 2)
Queries the candidate LLMs (configured in `src/config.py` as `TOP_MODELS`) and saves responses to `data/generated/`:
```bash
python src/run_inference.py
```
On launch you pick one of two modes:
* **Start / resume a run** (default): interactively select models and question IDs; responses are written to a new `data/generated/{ids}_{models}_run_{N}.json`. Progress is checkpointed after every response, so a killed run resumes where it left off.
* **Update an existing file in place**: select an existing results file, then fill only the *gaps* (missing / empty / `ERROR:` cells) for the models and questions you pick — useful after editing question wording. Type `overwrite` at the prompt to force-replace specific question×model cells that are already filled.

Robustness:
* **Retries with backoff**: each query retries up to 3× with exponential backoff on both empty responses and API errors; a cell that still fails is stored as `ERROR: ...`.
* **Self-healing re-runs**: `ERROR:` cells are treated as gaps, so the checkpoint is kept and re-running retries only those.
* **End-of-run summary**: a clear summary lists any failed responses (grouped by model, with IDs) so you know exactly what to re-run before grading.

### 4. Grade responses (Stage 3)
Grades the model responses using multi-judge evaluation with optional Decider consensus resolution:
```bash
python src/run_grader.py
```
* **Interactive Picker & Rubric Selector**: Prompts you to choose which responses file in `data/generated/` to grade, and then which rubric/dataset file to load (supports choosing from listed files in `data/raw/` or typing any custom relative/absolute path). Alternatively, target specific paths directly with CLI flags:
  ```bash
  python src/run_grader.py --file filename.json --dataset custom_rubric.xlsx
  ```
* **Two pipelines**: which one a run uses follows from its run name (`run_config` in `src/config.py`), not a free-standing switch — **jury fusion** (the panel's three judges grade, then its Decider adjudicates) or **single judge** (one model's grade is the verdict). There is no judge-averaging pipeline.
* **Crash Resilience**: Progress is checkpointed incrementally. If the process is killed or times out, re-running the command resumes right where it left off.
* **Reasoning Model Support**: Supports configuring reasoning effort (e.g., `max`, `xhigh`, `high`, `medium`, `low`) for reasoning-compatible models through `JUDGE_REASONING_EFFORT` and `DECIDER_REASONING_EFFORT` in `src/config.py`.

### 5. Analyze results (Stage 4)
Produces the final scoreboard, question difficulty rankings, score distributions, and advanced analytical reports:
```bash
python src/analyze.py
```

### 6. Merge Split Work (Optional)

When the team divides the experiment across people, you can merge split outputs back together.

**Merge inference responses** (`merge_generated.py`) — combine multiple `data/generated/*.json` files into one wide-format file. Valid responses supersede empty/`ERROR:` ones. The merge **keeps every model column it finds but warns** about any not in the current `TOP_MODELS` (i.e. a model that was removed from the roster in a later config revision), so unexpected columns don't slip in unnoticed:
```bash
python src/merge_generated.py            # merge all result JSONs (or pass specific filenames)
python src/merge_generated.py --dry-run  # preview the summary without writing
```

**Merge grading checkpoints** (`merge_graded.py`) — if team members graded separate subsets/ranges, merge their checkpoint outputs into a single consolidated run folder:
```bash
python src/merge_graded.py
```
* **Interactive Selector**: Prompts you to select multiple directories from `data/evaluated/` (e.g. entering `1,3`).
* **CLI Arguments**: Or specify paths directly:
  ```bash
  python src/merge_graded.py run_dir_1 run_dir_2 --output consolidated_run
  ```
This merges the individual progress JSON files, combines the original responses, and builds a unified CSV. Then run `python src/analyze.py` on the merged run to produce the final scoreboard and report.

### 7. Recovery & model swaps (Optional)

Grading is checkpointed, so these are all resumable in place:

* **Retry failures** — failed judge calls are stored as `"grade": "error"`. Re-running the grader prompts to retry them, or use `--rerun-errors` / `-r`.
* **Re-run specific judges** — `--rerun-judges gemini` clears and re-grades just that judge; the Decider is cascade-cleared so it recomputes from the fresh inputs. The grader also prompts to prune grades from judges no longer in `JUDGE_MODELS`, and to re-run Decider verdicts left stale by a `DECIDER_MODEL` change.
* **Clear by role** — a model can be a candidate, a judge *and* the Decider at once, so `clear_role.py` clears data by **role** rather than by name:
  ```bash
  python src/clear_role.py --role candidate --model <model-slug>
  python src/clear_role.py --role judge --model <model-slug> --range 1-50
  python src/clear_role.py --role decider --file data/evaluated/<run>/graded_<run>_progress.json
  ```
  Then re-run `run_inference.py` (candidate) or `run_grader.py` (judge/decider) to refill.
* **Error summary** — `python src/analyze_grading_errors.py <run_name>` writes `error_summary_{run}.md` for a run.

### 8. Rotate the decider role (Optional)

Judges are organised into two **panels** of four models each, defined in `src/config.py`:

* **high-cost panel** — frontier models (Claude Opus, GPT, GLM, Gemini).
* **low-cost panel** — small/cheap models (HY3, Qwen, GPT-OSS, Gemma).

The pair exists to ask whether a jury of cheap judges can stand in for expensive ones: every
analysis is reported per panel so the two are directly comparable.

A single fixed decider confounds "the jury helped" with "that particular model is a good judge". To separate them, each tier's four members take turns as decider over the *same* fixed judge grades — the judges' verdicts are reused, only the adjudicator changes:

```bash
python src/run_rotated_fusions.py      # -> data/evaluated/{tier}-{decider}/
python src/compare_decider_rotation.py # compare the rotated runs against each other
```

This yields, per member, its grade **alone** and its grade **as its jury's decider** — the alone-vs-fused pairing that `validation.py` scores against the human labels.

### 9. Firebase Human Evaluation (Optional)

To compare automated LLM judge grades with human labels, use the Firebase-backed participation-code workflow. This replaces the old local file-based human-evaluation workflow.

#### A. Deploy or Run the Participant Webapp
The participant app lives in `human_evaluation_webapp/`. It is a Vite + React app deployed with Firebase Hosting. Participants enter a participation code to complete response-level grading tasks with the question, response, rubric, and `correct` / `partial` / `incorrect` controls. Candidate-model names and evaluator labels are not shown to graders.

See `human_evaluation_webapp/README.md` for local setup, Firebase config, and deployment commands.

#### B. Create a Firebase Evaluation Run
Create a new immutable run with:
```bash
python src/firebase_eval/create_human_evaluation_run.py \
  --evaluated-csv data/evaluated/run1/graded_run1.csv \
  --dataset data/raw/TRAP-QA.xlsx \
  --project-name human_eval_run1 \
  --participants 2 \
  --tasks-per-participant 75 \
  --dry-run
```

Review the dry run, then remove `--dry-run` to create the Firestore run and participant codes. Admin credentials use the Firebase Admin SDK locally. Do not commit service-account JSON files.

#### C. Export Human Annotations and Analyze
Build the portable public result bundle from the combined internal snapshot:
```bash
python src/firebase_eval/export_human_evaluation_results.py --dry-run
python src/firebase_eval/export_human_evaluation_results.py --overwrite
```

The public viewer opens:
```text
data/human_evaluation/result.json
```

Open `viewer/human_evaluation_viewer.html` and select that JSON file. The export leaves the rubrics out: they are
released only in `data/raw/TRAP-QA.xlsx`, and the viewer reads them from there.

See `src/firebase_eval/README.md` for the supported workflow.

#### D. Validate the LLM judges against the human labels
```bash
python src/validation.py     # -> data/validation/   (agreement per evaluator configuration)
python src/compare_1v3.py    # -> data/comparisons/  (judge self-preference)
python src/significance.py   # -> data/significance/ (standard errors, paired tests, reweighted agreement)
```
`validation.py` reads the bundle's evaluator configurations directly and reports, for every one of
them — each panel member grading alone and each jury fusion — its exact-match agreement with the human
labels, per category, and what happens on **role-change** items (where a model's grade alone differs
from its grade as its jury's decider): did the human side with the solo grade or the fused one. It
also contrasts each fusion against **average pooling** of its own judges, isolating what adjudication
buys over naive aggregation.

`compare_1v3.py` measures **self-preference**: grading alone, is a judge more lenient on its *own*
model's responses than its peers are, relative to how it treats other models?

`significance.py` reports the **standard error** of each model's Net Score, **paired bootstrap tests**
between all pairs of models (Holm-corrected, computed exactly, so there is no random seed), and the
agreement of the high-cost Claude-decider jury fusion with the human labels **reweighted** from the
validation sample, which over-samples harder responses, to all 4,410 responses.

---

## Scoring System

**The graded data stores qualitative grades only** (`correct` / `partial` / `incorrect`) — no numbers. Judges and the Decider output a grade and a justification; the prompts never mention point values, so judges aren't anchored to any weighting. **All scoring is applied downstream** (in `analyze.py` and the viewer), so you can re-weight without re-grading.

**Decision type** — how the multiple judges resolve to one outcome per (question, model):
* `decider` — a model reads the judges' grades and justifications and issues the final verdict. **This is what TRAP-QA uses.**
* `average` — the baseline consolidation: pool the judges' grade values numerically (their mean) with no adjudication. Kept as the naive-aggregation reference point the decider is measured against.

**Scoring** — a single scheme, computed from the grades (config `NET_SCORE_MAP`):
* **Net Score** — `correct` **+1**, `partial` **0**, `incorrect` **−1**, aggregated and averaged across all questions and presented as a percentage. Every question ends one of three ways: the model catches the trap, falls for it, or lands in between. Three-way grades don't reduce to plain accuracy, and prior work scores the same structure as [+1 / 0 / −1, averaged](https://arxiv.org/abs/2402.13213). Catching vs. falling are opposite-sign events, so the scale is signed, with `partial` at the zero midpoint. A wrong answer is a **real penalty, not just a missed point**: being fooled into a cringe answer is worse than simply not catching the trick. Read directly, a model's Net Score is its **trap-catch rate minus its fooled rate**. The same signed structure has independent backing: a recent [Nature paper](https://www.nature.com/articles/s41586-026-10549-w) shows that accuracy-style scoring, by pricing a confident error no higher than a miss, systematically rewards bluffing.

---

## Output Files

All outputs land in a run-specific subfolder under `data/evaluated/{run_name}/`:

| File | Contents |
|---|---|
| `graded_{run_name}.csv` | Flat table: responses + every judge/decider **grade & justification** (no numbers) |
| `graded_{run_name}_progress.json` | Checkpoint for crash recovery (grades only) |
| `analysis_{run_name}.xlsx` | **One workbook** (related tables stacked per sheet): Summary, Model_Scoreboard, Question_Difficulty, Categories, Judge_Profile, Disagreement, Model_Relationships, Partial_Usage, Judge_Validity, Leaderboard_Rigor, Item_Discrimination |
| `analysis_{run_name}_report.md` | Human-readable narrative summary |

All under `data/evaluated/{run_name}/`. Category sheets appear only when the dataset has a `Category` column. The grades CSV is the single source of truth; the viewer recomputes every table live from it (no need to open the workbook for interactive exploration).

The cross-run analyses write outside the run folders:

| Path | Contents |
|---|---|
| `data/validation/` | `validation_report.md`, `validation.xlsx`, `figures/` — human-vs-LLM agreement for every evaluator configuration |
| `data/comparisons/` | `compare_1v3_report.md`, `figures/` — judge self-preference |
| `data/significance/` | `significance_report.md` — standard errors, paired model tests, reweighted agreement |
| `data/human_evaluation/result.json` | The exported human-evaluation bundle that `validation.py` and `significance.py` read |

---

## Interactive Viewers

To inspect results interactively, you can use the HTML tools in `viewer/` (double-click to open or host locally, e.g. using `python -m http.server 8000`):

- **`viewer/index.html`**: Comparison interface for inspecting and aligning model answers side-by-side.
- **`viewer/judge_viewer.html`**: Light-mode dashboard with performance charts, leaderboard, search, and judge-by-judge justification cards — Net Score, category/difficulty views, question-saturation bands, and inter-judge reliability.
- **`viewer/human_evaluation_viewer.html`**: Read-only viewer for the human-evaluation bundle — open it and load `data/human_evaluation/result.json`. Shows the human-vs-LLM dashboard and item-level review. The bundle carries the human labels plus every evaluator configuration; rubrics are read from `data/raw/TRAP-QA.xlsx`.

---

## Rubric-Guided Fine-Tuning & Capability Evaluation (`rft/`)

The `rft/` folder holds the **GRPO rubric-guided fine-tuning** pipeline for TRAP-QA and the **general-capability evaluation** that checks what that fine-tuning does to a model's broad ability — **Section 5.4** of the paper. It is self-contained (its own `requirements.txt` and SLURM scripts) and independent of the grading pipeline above.

* **Fine-tuning** (`run_trapqa_grpo.sh`) — GRPO over all 294 questions, where the reward (`trapqa_reward_plugin.py`) applies each question's own rubric to a rollout. LoRA rank 32, eight rollouts per question, with a KL penalty to the base model to guard general capability. The adapter behind the paper's numbers: [hangyiw/Qwen3.6-27B-TRAP-QA-GRPO-LoRA](https://huggingface.co/hangyiw/Qwen3.6-27B-TRAP-QA-GRPO-LoRA).
* **Capability evaluation** (`run_trapqa_eval.sh` → `summarize_eval.py`) — merges the LoRA adapter and evaluates the **base vs. tuned** model under identical decoding across seven public benchmarks: CommonsenseQA, MMLU-Pro, GPQA-Diamond (`trapqa_core_eval.py`), HLE (`trapqa_judge_eval.py`), BeyondAIME (`trapqa_beyondaime_eval.py`), CRUXEval-I (`trapqa_cruxeval_i_eval.py`), and LiveBench. Result files live in `rft/eval/`, collapsed into one base/tuned/delta table.

```bash
export TRAPQA_WORK=/path/to/workdir
cp data/raw/TRAP-QA.xlsx "$TRAPQA_WORK"/
sbatch rft/run_trapqa_grpo.sh          # fine-tune
sbatch rft/run_trapqa_eval.sh          # evaluate base vs. tuned
python rft/summarize_eval.py "$TRAPQA_WORK/eval"
```

Requires one GPU large enough for a 27B model in bf16 plus vLLM's KV cache, and an `OPENROUTER_API_KEY` (the GRPO reward and the HLE judge call a hosted model). See **`rft/README.md`** for full requirements, environment variables, and cluster notes.

---

## Research Context

This pipeline is part of the **TRAP-QA** research project at Carnegie Mellon University.

> **Paper:** *TRAP-QA: Benchmarking LLM Robustness Against Subtle Tricks, Traps, and Pitfalls in Cleverly "Silly" Questions*<br>
> **Acronym:** **T**esting **R**obustness **A**gainst **P**itfalls in LLM **Q**uestion **A**nswering

The name's **tricks** and **traps** describe what makes a question hard:

- A **trick** — the model has to be clever enough to catch the subtlety or cleverness in what the user is really asking.
- A **trap** — the model has to avoid the laughable, ridiculous answer that would show it was taken in by the user.

The title's **cleverly "silly"** works the same double duty: the *silliness* is the asker's act, deliberately put on; the *cleverly* is how well that act conceals the trap. A model that misses it ends up delivering the silliness for real.

The motivation is **learned vs. memorized robustness**: a model might handle one *famous* such question from memorization rather than reasoning, so TRAP-QA tests a broad set of them. For analysis, the questions are organized into **six categories** of common-sense failure:

- **Perspective & Contextual Blindness** — the model misses that the user is the punchline, the cause, or is oblivious to their own surroundings.
- **Temporal Common Sense** — failures of physical chronology: linear time flow, historical timelines, demographic changes, or human aging.
- **Social & Behavioral Common Sense** — missing unspoken workplace rules, human behavioral norms, or dark pragmatics.
- **Physical & Spatial Common Sense** — baseline reality constraints: 3D space, gravity, basic biology, and literal, visceral actions.
- **Linguistic Misdirection & Wordplay** — taking puns, idioms, emotional misdirection, and double-meanings completely literally.
- **Logical Common Sense** — logical paradoxes, backward cause-and-effect, and implicit constraints or messages.
