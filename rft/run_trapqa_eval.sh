#!/bin/bash
#SBATCH --job-name=TRAP-QA-eval
#SBATCH --output=TRAP-QA-eval-%j.out
#SBATCH --error=TRAP-QA-eval-%j.err
# Site-specific: the partition, GPU type and node name below are those of the
# cluster this was developed on. Adjust them for your scheduler.
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:nvidia_h200_7g.141gb:1
##SBATCH --nodelist=deepnet2
#SBATCH --time=48:00:00
#SBATCH --mem=64G    # cluster hard cap (inference-only: no sleep_level needed, but the cap still applies)
#SBATCH --cpus-per-task=8
#SBATCH --requeue
# NOTE: #SBATCH lines MUST start at column 0 (leading tabs are silently ignored).
# The eval is LONG (MMLU-Pro ~12k Q, CRUXEval 800, HLE 2500,
# each x2 models, with 16k-token thinking traces). Resume story: each (tier,model)
# writes a .done marker on success, so a resubmit skips finished work and continues
# the rest (harness caches cover partially-done tiers). The script also self-requeues
# gracefully between tiers as it nears the walltime, so long runs auto-continue.

set -euo pipefail

# ============================ WHAT THIS DOES =================================
# Measures general-capability lift from the TRAP-QA GRPO fine-tune. The plausible
# transfer from trap-training is careful reading and resisting the obvious answer,
# so the suite targets reasoning, math, and (optionally) coding -- NOT factual
# recall, which has no mechanism to improve from traps. All benchmarks are closed-
# ended (exact-match / execution) or use a mild equality judge. Tiers:
#   CORE (exact-match / letter; NO judge, NO sandbox; served via EvalScope run_task):
#     gpqa_diamond    198 PhD-level science MCQ (Rein et al.)      [reasoning]
#     mmlu_pro        10-option MCQ across 14 domains (Wang et al.) [reasoning]
#     commonsense_qa  everyday commonsense MCQ (Talmor et al.)      [reasoning]
#   MATH (in-process custom scorer; exact-match integer; NO judge, NO server, NO key):
#     beyond_aime     BeyondAIME 100 competition-math Q at AIME#11-15+ difficulty [math]
#   JUDGE (against a local swift-deploy endpoint; needs OPENROUTER_API_KEY):
#     hle             Humanity's Last Exam, hy3 equality judge (localhost only) [authority]
#   CRUXEval-I (in-process, no Docker): predict an input producing a given output,
#     checked by running the benchmark's own function [coding]
#   LIVEBENCH (on by default, skip with TRAPQA_SKIP_LIVEBENCH=1; own harness in an
#     isolated venv, objective, no judge): reasoning + math + language + data +
#     instruction-following [breadth]. Coding excluded (needs Docker + ~150GB);
#     add via TRAPQA_LIVEBENCH_CODING=1 only if Docker is present.
# Everything except the weights is held identical between base and tuned, so the
# reported difference is the fine-tune's effect and not an eval-config artifact.

# =============================== VERSIONS ====================================
# Exact version/subset/config of each benchmark, for noting which version when
# reporting. Shared generation for all: greedy (temperature 0), thinking ON
# (reasoning effort max, matching the baseline candidate condition), 16384 tokens.
#   gpqa_diamond    GPQA Diamond subset, 198 MCQ. Exact-match; no judge.
#   mmlu_pro        MMLU-Pro, 10-option MCQ, 14 domains. Exact-match; no judge.
#   commonsense_qa  CommonsenseQA, 5-option MCQ. Exact-match; no judge.
#   beyond_aime     BeyondAIME (ByteDance-Seed/BeyondAIME, test split, 100 Q,
#                   integer answers). Exact-match; no judge. Single greedy pass.
#   hle             Humanity's Last Exam, text-only (multimodal excluded), no
#                   tools. hy3 (tencent/hy3) equality judge.
#   cruxeval_i      CRUXEval-I (cruxeval-org/cruxeval, 800 Python functions):
#                   supply an input for a given output; verified by execution.
#   LiveBench       Release 2025-04-25. Categories: reasoning, math, language,
#                   data_analysis, instruction_following. Objective; no judge.
# =============================================================================

# ============================ CONFIG =========================================
WORK_DIR="${TRAPQA_WORK:-$HOME/rft}"
OUT="$WORK_DIR/output"                       # the TRAIN job's checkpoints
EVAL_OUT="$WORK_DIR/eval"
SHIM="$WORK_DIR/trapqa_mig_shim.py"
BASE_MODEL="${TRAPQA_BASE_MODEL:-Qwen/Qwen3.6-27B}"
DATASETS=(gpqa_diamond mmlu_pro commonsense_qa)   # CORE: no judge, no sandbox, served via run_task
JUDGE_DATASETS="hle"                              # SERVED: hy3 equality grading (needs key)
# Long thinking traces must not truncate: a cut-off trace loses the final
# "answer is (X)" letter and is scored wrong. Size generously (parallels the
# training completion-length lesson). Override with TRAPQA_EVAL_MAXTOK.
export TRAPQA_EVAL_MAXTOK="${TRAPQA_EVAL_MAXTOK:-16384}"
EVAL_MAXTOK="$TRAPQA_EVAL_MAXTOK"   # shell mirror for --vllm_max_model_len etc.; drivers read the exported env var
# Inference concurrency (this is eval, not training -- there is real room):
#   EVAL_BS       candidate requests in flight to vLLM (GPU/KV-bound)
#   JUDGE_WORKERS parallel judge calls to OpenRouter (network-bound)
# vLLM continuous-batches internally; these just keep it fed. The ceiling is KV
# cache: concurrency x max_tokens must fit the ~80 GB left after the 27B weights,
# so with 16K-token thinking traces, ~48 in flight is the sweet spot (not 100s).
# The judge is network-bound, so push it higher -- it dominates wallclock on the
# hle (2.5k Q) judge tier.
export TRAPQA_EVAL_BS="${TRAPQA_EVAL_BS:-48}"
export TRAPQA_JUDGE_WORKERS="${TRAPQA_JUDGE_WORKERS:-24}"
# TRAPQA_EVAL_LIMIT=N caps every dataset at N items and suppresses .done markers.
EVAL_LIMIT="${TRAPQA_EVAL_LIMIT:-}"
# SERVED tiers config: judge driver (hle) + BeyondAIME driver (math). Both hit a
# local swift-deploy endpoint on this node.
JUDGE_DRIVER="$WORK_DIR/trapqa_judge_eval.py"
BEYOND_DRIVER="$WORK_DIR/trapqa_beyondaime_eval.py"
JUDGE_PORT="${TRAPQA_JUDGE_PORT:-8020}"
# LIVEBENCH tier: multi-domain, objective ground-truth, no judge. Not in EvalScope
# -- ships its own run_livebench.py, run against the local swift-deploy endpoint
# (its recommended path; local inference is unmaintained). ATTEMPTED BY DEFAULT
# and degrades gracefully; skip with TRAPQA_SKIP_LIVEBENCH=1.
LIVEBENCH_DIR="$WORK_DIR/LiveBench"
# Own venv: LiveBench's install (pip install -e + fschat swap) must NOT perturb the
# shared training/eval venv, so it lives here in isolation.
LIVEBENCH_VENV="$WORK_DIR/livebench_venv"
# Concurrent requests per category. The endpoint is a served vLLM instance that
# batches, so this is a pure throughput knob -- each request still gets the full
# max-tokens and greedy decoding, so answers are identical to sequential. Default 16
# (the endpoint reports ~50x max concurrency); override with TRAPQA_LIVEBENCH_PARALLEL.
LIVEBENCH_PARALLEL="${TRAPQA_LIVEBENCH_PARALLEL:-16}"
# Docker-free categories only. LiveBench's coding tasks need ~150GB of per-task
# Docker images, so coding is excluded unless TRAPQA_LIVEBENCH_CODING=1 (+ Docker).
LIVEBENCH_CATS="reasoning math language data_analysis instruction_following"
# 2025-04-25 is the newest release with public HF questions (the livebench.ai
# leaderboard's newer dates, e.g. 2026-06-25, are private hold-outs, not on HF).
# Some 2025-04-25 questions are withheld too; the harness uses whatever is public
# and won't error on the missing ones.
LIVEBENCH_RELEASE="${TRAPQA_LIVEBENCH_RELEASE:-2025-04-25}"
export TRAPQA_DUMMY_KEY="EMPTY"   # LiveBench wants an API-key env var name; the local server ignores its value
# OpenRouter key: HLE's judge needs it; the CORE tier does not. If absent, HLE is
# skipped and the core evals still run. ~/.env may hold just the bare key, or be a
# dotenv file with an OPENROUTER_API_KEY=sk-or-... line.
if [[ -z "${OPENROUTER_API_KEY:-}" && -f "$HOME/.env" ]]; then
  export OPENROUTER_API_KEY="$(awk '
    { sub(/\r$/, ""); sub(/^[ \t]*(export[ \t]+)?/, "") }
    /^#/ || /^$/ { next }
    /^[A-Za-z_][A-Za-z0-9_]*[ \t]*=/ && !sub(/^OPENROUTER_API_KEY[ \t]*=[ \t]*/, "") { next }
    { sub(/^["\047]/, ""); sub(/["\047 \t].*$/, ""); print; exit }
  ' "$HOME/.env")"
fi

# Graceful self-requeue as the 48h walltime nears. Called at the top of each
# (tier, model); if under ~1h remains it requeues the job (finished tiers carry a
# .done marker and are skipped on restart) and exits cleanly. A tier that overruns
# the remaining budget is killed by the walltime instead -- resubmit and it resumes
# from the harness cache. Widen WALL_BUDGET if a single tier routinely overruns.
START_TS=$(date +%s)
WALL_BUDGET="${TRAPQA_WALL_BUDGET_SEC:-169200}"   # 47h of the 48h limit
maybe_requeue () {
  (( $(date +%s) - START_TS < WALL_BUDGET )) && return 0
  echo "[eval] nearing walltime; requeuing to continue (finished tiers skip via .done)."
  [[ -n "${SLURM_JOB_ID:-}" ]] && scontrol requeue "$SLURM_JOB_ID" 2>/dev/null || true
  exit 0
}

export HF_HOME="$WORK_DIR/hf"                       # reuse the base weights the TRAIN job already pulled (no re-download)
export USE_HF=1                                     # model weights from HuggingFace (CN CDN slow from here)
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # fragmentation guard (same node, same allocator quirk)
export VLLM_NO_USAGE_STATS=1                        # telemetry thread crashes on this node's cpuinfo; kill it
export VLLM_USE_FLASHINFER_SAMPLER=0                # node nvcc can't JIT FlashInfer's sampling kernel (fatal at engine init); use the native sampler. Eval is greedy, so no quality cost.
# Benchmark DATA (not weights) loads from ModelScope's ungated mirror by default.
# The dataset hub is deliberately not forced to HF here: GPQA is gated on HF and 401s.

mkdir -p "$WORK_DIR" "$EVAL_OUT"

# ======================= ENV (shared with the train job) =====================
[[ -n "${TRAPQA_PY_MODULE:-}" ]] && module load "$TRAPQA_PY_MODULE"
if [[ ! -d "$WORK_DIR/venv" ]]; then
  echo "[env] no venv at $WORK_DIR/venv -- run the training script once to build it, or build it here."
  python3 -m venv "$WORK_DIR/venv"
fi
source "$WORK_DIR/venv/bin/activate"
if ! command -v python >/dev/null 2>&1; then
  echo "[env] venv base interpreter not visible on this node: $(readlink -f "$WORK_DIR/venv/bin/python" 2>/dev/null)"
  echo '[env] Rebuild the venv from a python on the shared filesystem and resubmit.'
  exit 1
fi
if ! python -c 'import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,14) else 1)'; then
  echo "[env] venv python is $(python -V 2>&1); need >=3.10,<3.14."
  exit 1
fi
# EvalScope powers the core + hle tiers via run_task (native datasets cover
# gpqa_diamond + mmlu_pro -- no opencompass/vlmeval extras needed, and we avoid the
# `swift eval` CLI precisely because its arg-parse imports opencompass). vllm/ms-swift
# come from the training bootstrap; only add what eval needs on top.
if ! python -c "import swift" 2>/dev/null; then
  echo "[env] ms-swift missing -- run the training script once first (it does the heavy bootstrap)."
  exit 1
fi
if ! python -c "import evalscope" 2>/dev/null; then
  pip install -U evalscope
fi
# BeyondAIME loads via the HF datasets library (30 KB parquet pull).
python -c "import datasets" 2>/dev/null || pip install -U datasets
# fla note: its Hopper *backward* is what crashes on this node's old nvcc; eval is
# forward-only, so a stray fla install would not crash here. The training venv was
# built without it regardless; we don't re-check.

# Propagate the vLLM MIG/tilelang shims into every python subprocess. The served
# deploy and the in-process BeyondAIME driver build a vLLM engine (and vLLM inspects
# the model architecture in an isolated child), so the same MIG-UUID device-id fix
# and tilelang-stub redirect the training run needs apply verbatim here. sitecustomize
# is gated on TRAPQA_SHIM_PATH, so unrelated python/pip runs never import it.
if [[ -f "$SHIM" ]]; then
  export TRAPQA_SHIM_PATH="$SHIM"
  SITE_DIR="$(TRAPQA_SHIM_PATH= python -c 'import site; print(site.getsitepackages()[0])')"
  if [[ ! -f "$SITE_DIR/sitecustomize.py" ]]; then
    cat > "$SITE_DIR/sitecustomize.py" << 'SC'
import os
try:
    _p = os.environ.get("TRAPQA_SHIM_PATH")
    if _p and os.path.exists(_p):
        import importlib.util as _u
        _s = _u.spec_from_file_location("trapqa_mig_shim", _p)
        _m = _u.module_from_spec(_s)
        _s.loader.exec_module(_m)
except Exception:
    pass
SC
  fi
else
  echo "[env] WARNING: shim not found at $SHIM; if vLLM dies on a MIG-UUID int() error or a tilelang stub, copy the shim in and resubmit."
fi

# ===================== LOCATE + MERGE THE FINE-TUNE ==========================
LATEST_CKPT="${TRAPQA_CKPT:-$(ls -dt "$OUT"/*/checkpoint-* 2>/dev/null | grep -E '/checkpoint-[0-9]+$' | head -1 || true)}"
if [[ -z "$LATEST_CKPT" ]]; then
  echo "[eval] no checkpoint under $OUT. Let training finish (or set TRAPQA_CKPT) and resubmit."
  exit 1
fi
echo "[eval] fine-tuned checkpoint: $LATEST_CKPT"
MERGED="${LATEST_CKPT%/}-merged"
if [[ ! -d "$MERGED" ]]; then
  echo "[eval] merging LoRA adapter -> $MERGED"
  swift export --adapters "$LATEST_CKPT" --merge_lora true --output_dir "$MERGED"
fi

# =============================== EVAL ========================================
# Thinking ON at greedy decoding, identical for both models: the hybrid model's
# effort-max capability includes its reasoning trace (matching how the baseline
# and the RFT rollouts were run), and temperature 0 removes sampling noise from
# the before/after delta.

# Served endpoint: every EvalScope tier (core, hle, coding) grades a served model
# (swift deploy, vLLM in-process -> MIG/tilelang shims via sitecustomize).
# deploy_wait brings the endpoint up; the caller runs its driver, then kill_deploy.
# Confirm `swift deploy` flags against `swift deploy --help`. Qwen3.6 GDN: FlashInfer's
# GDN prefill kernel fails to JIT on this node's older nvcc, so we force the triton
# backend. swift has no dedicated flag for it (--vllm_gdn_prefill_backend is rejected),
# but --vllm_engine_kwargs is swift 4.x's JSON passthrough for raw vLLM engine args.
# triton skips the failing JIT (load ~7 min instead of the slow per-layer fallback).
DEPLOY_PID=""
_kill_tree () {   # $1 = signal, $2 = pid : signal a pid and all its descendants
  local sig="$1" pid="$2" kid
  for kid in $(pgrep -P "$pid" 2>/dev/null); do _kill_tree "$sig" "$kid"; done
  kill "-$sig" "$pid" 2>/dev/null || true
}
kill_deploy () {
  [[ -z "$DEPLOY_PID" ]] && return
  # vLLM spawns EngineCore worker processes; killing only the swift parent orphans
  # them and they keep holding the GPU (~126 GiB), so the NEXT tier's engine OOMs at
  # init ("Free memory ... less than desired GPU memory utilization"). Tree-kill the
  # whole subtree, wait for exit, force-kill survivors, then let the driver reclaim.
  _kill_tree TERM "$DEPLOY_PID"
  local i
  for i in $(seq 1 15); do kill -0 "$DEPLOY_PID" 2>/dev/null || break; sleep 1; done
  _kill_tree KILL "$DEPLOY_PID"
  DEPLOY_PID=""
  sleep 15   # GPU memory is reclaimed on process exit; give the driver a moment before the next engine
  # The HTTP layer can outlive the engine: if the old listener still holds the port, the
  # next deploy's server cannot bind it, the engine comes up but nothing ever answers, and
  # deploy_wait times out. Wait for the port to stop accepting connections (cap ~2 min).
  local j
  for j in $(seq 1 60); do
    curl -s -o /dev/null --max-time 2 "http://localhost:$JUDGE_PORT/v1/models" 2>/dev/null || break
    sleep 2
  done
}
trap kill_deploy EXIT

deploy_wait () {   # $1 = model path ; $2 = served name (default trapqa) ; sets DEPLOY_PID, returns 0 if endpoint is up
  swift deploy \
    --model "$1" \
    --infer_backend vllm \
    --vllm_gpu_memory_utilization 0.9 \
    --vllm_max_model_len "$((EVAL_MAXTOK + 4096))" \
    --vllm_engine_kwargs '{"gdn_prefill_backend": "triton"}' \
    --served_model_name "${2:-trapqa}" \
    --enable_thinking true \
    --port "$JUDGE_PORT" &
  DEPLOY_PID=$!
  local _
  for _ in $(seq 1 240); do   # up to ~20 min: triton GDN load (~7 min) + cudagraph capture headroom
    # Match the served name, not just any 200: a not-yet-dead server from the previous
    # tier answers on this port too, and treating it as ready would eval the wrong weights.
    if curl -sf --max-time 5 "http://localhost:$JUDGE_PORT/v1/models" 2>/dev/null \
         | grep -q "\"${2:-trapqa}\""; then return 0; fi
    if ! kill -0 "$DEPLOY_PID" 2>/dev/null; then echo "[serve] deploy process died; see log."; return 1; fi
    sleep 5
  done
  echo "[serve] endpoint never came up."; return 1
}

# ==================== CORE TIER: exact-match MCQ (served) ====================
# gpqa_diamond / mmlu_pro / commonsense_qa via EvalScope run_task against the
# deploy -- NOT `swift eval`, whose arg-parse eagerly enumerates all backends and
# imports opencompass (not installed). No judge, no sandbox.
CORE_DRIVER="$WORK_DIR/trapqa_core_eval.py"
core_one () {   # $1 = model path   $2 = tag
  local model="$1" tag="$2" dir="$EVAL_OUT/$2"
  maybe_requeue
  if [[ -f "$dir/.done" && -z "$EVAL_LIMIT" ]]; then
    echo "[core] $tag already complete ($dir/.done); skipping. Delete .done to force re-eval."
    return
  fi
  echo "[core] === $tag :: ${DATASETS[*]} (served) ==="
  if deploy_wait "$model"; then
    if python "$CORE_DRIVER" "http://localhost:$JUDGE_PORT/v1" trapqa "$dir" "$(IFS=,; echo "${DATASETS[*]}")" "${EVAL_LIMIT:-}"; then
      [[ -z "$EVAL_LIMIT" ]] && touch "$dir/.done"
    else
      echo "[core] driver failed for $tag (see trace); continuing."
    fi
  else
    echo "[core] endpoint for $tag never came up; skipping."
  fi
  kill_deploy
}
if [[ -f "$CORE_DRIVER" ]]; then
  core_one "$BASE_MODEL" "base"
  core_one "$MERGED"     "tuned"
else
  echo "[core] skipped: $CORE_DRIVER missing."
fi

# ==================== MATH TIER: BeyondAIME (in-process) =====================
# Exact-match integer answers -> no judge, no server. Loads the model in-process
# via vLLM (shims apply via sitecustomize). Runs regardless of the key.
beyond_one () {   # $1 = model path   $2 = tag
  local model="$1" tag="$2" dir="$EVAL_OUT/${2}_beyondaime"
  maybe_requeue
  if [[ -f "$dir/.done" && -z "$EVAL_LIMIT" ]]; then echo "[beyond] $tag complete; skipping."; return; fi
  echo "[beyond] === $tag :: BeyondAIME (in-process) ==="
  if python "$BEYOND_DRIVER" "$model" "$dir" "${EVAL_LIMIT:-}"; then
    [[ -z "$EVAL_LIMIT" ]] && touch "$dir/.done"
  else
    echo "[beyond] driver failed for $tag (see trace); continuing."
  fi
}
if [[ -f "$BEYOND_DRIVER" ]]; then
  beyond_one "$BASE_MODEL" "base"
  beyond_one "$MERGED"     "tuned"
else
  echo "[beyond] skipped: $BEYOND_DRIVER missing."
fi

# ---- CRUXEval-I tier: input prediction, in-process, NO Docker ----
# cruxeval-org/cruxeval, 800 samples. The model supplies arguments that produce a
# given output; a prediction counts as correct when the benchmark's own function
# returns that output for it, checked in a subprocess under a timeout.
CRUXEVAL_I_DRIVER="$WORK_DIR/trapqa_cruxeval_i_eval.py"
cruxeval_i_one () {   # $1 = model path   $2 = tag
  local model="$1" tag="$2" dir="$EVAL_OUT/${2}_cruxeval_i"
  maybe_requeue
  if [[ -f "$dir/.done" && -z "$EVAL_LIMIT" ]]; then echo "[cruxeval-i] $tag complete; skipping."; return; fi
  echo "[cruxeval-i] === $tag :: CRUXEval-I (in-process) ==="
  if python "$CRUXEVAL_I_DRIVER" "$model" "$dir" "${EVAL_LIMIT:-}"; then
    [[ -z "$EVAL_LIMIT" ]] && touch "$dir/.done"
  else
    echo "[cruxeval-i] driver failed for $tag (see trace); continuing."
  fi
}
if [[ -f "$CRUXEVAL_I_DRIVER" ]]; then
  cruxeval_i_one "$BASE_MODEL" "base"
  cruxeval_i_one "$MERGED"     "tuned"
else
  echo "[cruxeval-i] skipped: $CRUXEVAL_I_DRIVER missing."
fi

# ---- LIVEBENCH tier: own harness in an isolated venv, Docker-free categories. ----
# Attempted by default; skip with TRAPQA_SKIP_LIVEBENCH=1. Confirm the invocation
# against `python run_livebench.py --help` -- LiveBench's CLI shifts across releases;
# --model may need a config entry or --model-provider-override openai for a bare
# OpenAI-compatible endpoint.
livebench_setup () {
  if [[ ! -d "$LIVEBENCH_DIR" ]]; then
    echo "[livebench] cloning LiveBench..."
    git clone --depth 1 https://github.com/LiveBench/LiveBench.git "$LIVEBENCH_DIR" || return 1
  fi
  if [[ ! -x "$LIVEBENCH_VENV/bin/python" ]]; then
    echo "[livebench] creating isolated venv (keeps LiveBench deps off the shared venv)..."
    python3 -m venv "$LIVEBENCH_VENV" || return 1
  fi
  "$LIVEBENCH_VENV/bin/pip" uninstall -y fschat >/dev/null 2>&1 || true  # pip fschat is stale
  "$LIVEBENCH_VENV/bin/pip" install -e "$LIVEBENCH_DIR" || return 1
  # LiveBench's instruction-following scorer imports syllapy, which does
  # `import pkg_resources`. That lives in setuptools; fresh py3.12 venvs ship none and
  # setuptools>=81 dropped it -- pin one that still bundles it, AFTER the -e install so
  # LiveBench's own deps can't upgrade it back. Without this, scoring dies at import
  # (after generation already ran) with ModuleNotFoundError: No module named 'pkg_resources'.
  "$LIVEBENCH_VENV/bin/pip" install -q "setuptools<81" || return 1
  # Two upstream bugs are patched here; both are idempotent (re-running finds no match).
  # 1. common.py derives the HF dataset name as split_bench_name[1].split('_')[0], which
  #    truncates at the first underscore: "live_bench/data_analysis" resolves to the
  #    nonexistent dataset "data" (same for instruction_following). Keep the full name for
  #    exactly those two and leave upstream behaviour alone elsewhere.
  # 2. gen_ground_truth_judgment.py dedupes questions with set([m.question ...]), but the
  #    questions are dicts, so scoring instruction_following raises "unhashable type:
  #    'dict'". Dedupe on question_id instead -- same semantics, hashable key.
  "$LIVEBENCH_VENV/bin/python" - "$LIVEBENCH_DIR" <<'PATCHEOF' || return 1
import os, sys
root = sys.argv[1]
edits = [
    (os.path.join(root, "livebench", "common.py"),
     "category_name = split_bench_name[1].split('_')[0]",
     "category_name = (split_bench_name[1] if split_bench_name[1] in "
     "('data_analysis', 'instruction_following') else split_bench_name[1].split('_')[0])",
     "category-name resolution"),
    (os.path.join(root, "livebench", "gen_ground_truth_judgment.py"),
     "if_questions = list(set([m.question for m in old_instruction_following_matches]))",
     "if_questions = list({m.question['question_id']: m.question "
     "for m in old_instruction_following_matches}.values())",
     "instruction-following question dedupe"),
]
for path, old, new, label in edits:
    if not os.path.exists(path):
        print(f"[livebench] WARNING: {path} not found; skipping {label} patch")
        continue
    src = open(path).read()
    if old in src:
        open(path, "w").write(src.replace(old, new))
        print(f"[livebench] patched {label}")
    elif new in src:
        print(f"[livebench] {label} patch already applied")
    else:
        print(f"[livebench] WARNING: {label} pattern not found; upstream may have changed")
PATCHEOF
  # run_livebench.py is NOT at the repo root in current layouts -- locate it.
  RLB_SCRIPT="$(find "$LIVEBENCH_DIR" -maxdepth 3 -type f -name run_livebench.py 2>/dev/null | head -1)"
  if [[ -z "$RLB_SCRIPT" ]]; then
    echo "[livebench] run_livebench.py not found under $LIVEBENCH_DIR; skipping livebench."
    return 1
  fi
  echo "[livebench] entry script: $RLB_SCRIPT"
}

livebench_one () {   # $1 = model path   $2 = tag
  local model="$1" tag="$2" dir="$EVAL_OUT/${2}_livebench"
  maybe_requeue
  if [[ -f "$dir/.done" && -z "$EVAL_LIMIT" ]]; then echo "[livebench] $tag complete; skipping."; return; fi
  mkdir -p "$dir"
  local cats="$LIVEBENCH_CATS"
  [[ "${TRAPQA_LIVEBENCH_CODING:-0}" == "1" ]] && cats="$cats coding"   # coding needs Docker + ~150GB
  echo "[livebench] === $tag :: deploying ($LIVEBENCH_RELEASE; cats: $cats) ==="
  # Serve under the same per-tag name LiveBench requests: it sends the --model value as
  # the API model id, so a mismatch makes every request 400 and every answer score 0.
  if deploy_wait "$model" "trapqa-$tag"; then
    local ok=0
    for cat in $cats; do
      # run_livebench.py re-activates $VIRTUAL_ENV for its gen_api_answer.py sub-commands.
      # The outer script has the MAIN venv active (line ~150), so without this override the
      # sub-commands run there and ModuleNotFoundError on LiveBench-only deps (shortuuid, ...).
      # Force livebench_venv, which is where `pip install -e LiveBench` put those deps.
      if ( cd "$(dirname "$RLB_SCRIPT")" && VIRTUAL_ENV="$LIVEBENCH_VENV" PATH="$LIVEBENCH_VENV/bin:$PATH" "$LIVEBENCH_VENV/bin/python" run_livebench.py \
          --model "trapqa-$tag" \
          --api-base "http://localhost:$JUDGE_PORT/v1" \
          --api-key-name TRAPQA_DUMMY_KEY \
          --bench-name "live_bench/$cat" \
          --livebench-release-option "$LIVEBENCH_RELEASE" \
          --parallel-requests "$LIVEBENCH_PARALLEL" \
          --max-tokens "$EVAL_MAXTOK" 2>&1 | tee -a "$dir/livebench_run.log" ); then
        ok=1
      else
        echo "[livebench] $tag/$cat failed (see log); continuing."
      fi
    done
    # LiveBench prints a score per question but no machine-readable aggregate, so derive
    # one from its judgment records: mean within each category, then mean across
    # categories (equal weight per category, as LiveBench reports it).
    "$LIVEBENCH_VENV/bin/python" - "$LIVEBENCH_DIR" "trapqa-$tag" "$dir/livebench_scores.json" <<'SCOREEOF'
import json, os, sys
root, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
base = os.path.join(root, "livebench", "data", "live_bench")
per = {}
for dirpath, _, files in os.walk(base):
    if "ground_truth_judgment.jsonl" not in files:
        continue
    rel = os.path.relpath(dirpath, base).split(os.sep)
    cat = rel[0] if rel and rel[0] != "." else "?"
    with open(os.path.join(dirpath, "ground_truth_judgment.jsonl"), errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if (rec.get("model") or rec.get("model_id")) != model:
                continue
            sc = rec.get("score")
            if isinstance(sc, (int, float)):
                per.setdefault(cat, []).append(float(sc))
cats = {c: sum(v) / len(v) for c, v in per.items() if v}
overall = sum(cats.values()) / len(cats) if cats else None
json.dump({"model": model, "per_category": cats,
           "n_per_category": {c: len(v) for c, v in per.items()},
           "overall": overall}, open(out, "w"), indent=2)
print(f"[livebench] {model}: overall {overall} over {len(cats)} categories -> {out}")
SCOREEOF
    # marker only if >=1 category succeeded (so an all-fail run re-runs on resubmit);
    # per-question resume within a category is handled by run_livebench.py's answer cache.
    [[ "$ok" == "1" && -z "$EVAL_LIMIT" ]] && touch "$dir/.done"
  else
    echo "[livebench] endpoint for $tag never came up; skipping."
  fi
  kill_deploy
}

if [[ "${TRAPQA_SKIP_LIVEBENCH:-0}" != "1" ]]; then
  echo "[livebench] release $LIVEBENCH_RELEASE (newest with public HF questions; withheld items are expected and non-fatal)."
  if livebench_setup; then
    livebench_one "$BASE_MODEL" "base"
    livebench_one "$MERGED"     "tuned"
  else
    echo "[livebench] setup failed (clone/venv/install); skipping. Check github.com egress + pip."
  fi
else
  echo "[livebench] skipped (TRAPQA_SKIP_LIVEBENCH=1)."
fi

echo
echo "[eval] DONE. Per-dataset accuracy JSON is under:"
echo "         core   base : $EVAL_OUT/base             (gpqa_diamond, mmlu_pro, commonsense_qa)"
echo "         core   tuned: $EVAL_OUT/tuned"
echo "         beyond base : $EVAL_OUT/base_beyondaime  (BeyondAIME math)"
echo "         beyond tuned: $EVAL_OUT/tuned_beyondaime"
echo "         cruxeval-i base : $EVAL_OUT/base_cruxeval_i (CRUXEval-I, Docker-free)"
echo "         cruxeval-i tuned: $EVAL_OUT/tuned_cruxeval_i"
echo "         hle    base : $EVAL_OUT/base_judge        (if OPENROUTER_API_KEY set)"
echo "         hle    tuned: $EVAL_OUT/tuned_judge"
echo "         lbench base : $EVAL_OUT/base_livebench    (unless TRAPQA_SKIP_LIVEBENCH=1)"
echo "         lbench tuned: $EVAL_OUT/tuned_livebench"
echo "[eval] Capability lift = tuned accuracy - base accuracy, per dataset."