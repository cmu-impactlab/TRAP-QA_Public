#!/bin/bash
#SBATCH --job-name=TRAP-QA
#SBATCH --output=TRAP-QA-%j.out
#SBATCH --error=TRAP-QA-%j.err
# Site-specific: the partition, GPU type and node name below are those of the
# cluster this was developed on. Adjust them for your scheduler.
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:nvidia_h200_7g.141gb:1
##SBATCH --nodelist=deepnet2
#SBATCH --time=48:00:00
#SBATCH --mem=64G    # cluster hard cap; sleep_level=2 keeps the job inside it (weights discarded, not offloaded)
# ---- additional SBATCH directives ----
#SBATCH --cpus-per-task=8
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
# NOTE: #SBATCH lines MUST start at column 0; SLURM silently ignores indented
# directives.

set -euo pipefail

# ============================ CONFIG =========================================
WORK_DIR="${TRAPQA_WORK:-$HOME/rft}"        # needs >=150 GB free (weights+ckpts)
DATA="${TRAPQA_DATA:-$WORK_DIR/TRAP-QA.xlsx}"   # xlsx or jsonl (xlsx auto-converts below)
# xlsx column names -- defaults follow the paper's rubric-profiles table headers.
Q_COL="${TRAPQA_Q_COL:-Question}"
C_COL="${TRAPQA_C_COL:-Fully Correct}"
P_COL="${TRAPQA_P_COL:-Partially Correct}"
I_COL="${TRAPQA_I_COL:-Fully Incorrect}"
PLUGIN="$WORK_DIR/trapqa_reward_plugin.py"
SHIM="$WORK_DIR/trapqa_mig_shim.py"     # vLLM MIG-UUID device-id patch (harmless elsewhere)
OUT="$WORK_DIR/output"
export HF_HOME="$WORK_DIR/hf"
export TRAPQA_JUDGE_CACHE="$WORK_DIR/judge_cache"  # resume-safe: graded rollouts never re-billed
export TRAPQA_FREE_RPD=0                            # free pool congested (stall-then-429 before fallback); go straight to paid
export USE_HF=1                                     # pull weights from HuggingFace, not ModelScope (CN CDN is slow from here)
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # colocate fragmentation guard (per the OOM message)
export VLLM_NO_USAGE_STATS=1                        # kills the telemetry thread (it crashes on this node's cpuinfo anyway)

# OpenRouter key: put it in ~/.env (chmod 600), or export before sbatch. ~/.env may
# hold just the bare key, or be a dotenv file with an OPENROUTER_API_KEY=sk-or-... line.
if [[ -z "${OPENROUTER_API_KEY:-}" && -f "$HOME/.env" ]]; then
  export OPENROUTER_API_KEY="$(awk '
    { sub(/\r$/, ""); sub(/^[ \t]*(export[ \t]+)?/, "") }
    /^#/ || /^$/ { next }
    /^[A-Za-z_][A-Za-z0-9_]*[ \t]*=/ && !sub(/^OPENROUTER_API_KEY[ \t]*=[ \t]*/, "") { next }
    { sub(/^["\047]/, ""); sub(/["\047 \t].*$/, ""); print; exit }
  ' "$HOME/.env")"
fi
[[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "FATAL: OPENROUTER_API_KEY not set"; exit 1; }

mkdir -p "$WORK_DIR" "$OUT" "$TRAPQA_JUDGE_CACHE"

# ======================= ENV (one-time bootstrap) ============================
# ms-swift is the Qwen-native framework; its Qwen3.5/3.6 best practices cover
# GRPO. Pin recent versions: Qwen3.6's Gated DeltaNet layers need a transformers
# build that ships the qwen3_6 model class -- older code paths fall back to
# Qwen3.5 and corrupt thinking traces. Cross-check versions against:
# https://swift.readthedocs.io/en/latest/BestPractices/Qwen3_5-Best-Practice.html
# TRAPQA_PY_MODULE loads a python module (e.g. python/3.11) so compute nodes see
# the same interpreter the venv was built from.
[[ -n "${TRAPQA_PY_MODULE:-}" ]] && module load "$TRAPQA_PY_MODULE"
if [[ ! -d "$WORK_DIR/venv" ]]; then
  python3 -m venv "$WORK_DIR/venv"
  echo "[env] venv built from: $(readlink -f "$WORK_DIR/venv/bin/python" 2>/dev/null)"
fi
source "$WORK_DIR/venv/bin/activate"
# A venv symlinks the interpreter that built it; if that path only exists on
# the login node, `python` vanishes here on compute nodes. Rebuild the venv
# from a python on the shared filesystem.
if ! command -v python >/dev/null 2>&1; then
  echo "[env] venv's base interpreter is not visible on this node: $(readlink -f "$WORK_DIR/venv/bin/python" 2>/dev/null)"
  echo '[env] On the LOGIN node: rm -rf the venv, rebuild it from a python that lives on the'
  echo '[env] shared filesystem, and verify BEFORE submitting that'
  echo '[env]   readlink -f venv/bin/python'
  echo '[env] prints a shared filesystem path, not /bin or /usr.'
  exit 1
fi
# The ML stack (numba/vllm/torch) does not support Python >=3.14 yet; guard early.
if ! python -c 'import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,14) else 1)'; then
  echo "[env] venv python is $(python -V 2>&1); need >=3.10,<3.14."
  echo "[env] Load a suitable python3 (e.g. module load python/3.11), then: rm -rf $WORK_DIR/venv and resubmit."
  exit 1
fi
if ! python -c "import swift" 2>/dev/null; then
  pip install -U pip
  pip install -U "ms-swift" "vllm" "requests" "pandas" "openpyxl" "qwen_vl_utils>=0.0.14"  # (decord is video-only; not needed)
  # fla pulls in tilelang, whose libcudart_stub.so used to hijack vLLM's
  # loaded-library scan; the mig shim backports vLLM's upstream prefix-match
  # fix, so the two now coexist. (causal-conv1d needs nvcc; skipped.)
  # NO flash-linear-attention: its Hopper backward requires tilelang JIT, which
  # requires a modern nvcc/ptxas (cp.async.bulk.tensor) that this cluster's
  # /usr/bin/nvcc lacks. Torch-fallback GDN backward is correct and proven here.
  # If training-side speed ever matters: pip install nvidia-cuda-nvcc-cu13, set
  # CUDA_HOME to its package dir (PATH+=/bin), then reinstall flash-linear-attention.
  # tilelang stays -- it is vllm's pinned dependency; keep the pin in sync with
  # `pip show vllm` on any vllm upgrade.
  pip install "tilelang==0.1.9" "apache-tvm-ffi==0.1.9" || echo "[env] tilelang unavailable (vllm dep)"
  # causal-conv1d: PyPI has only the sdist; --no-build-isolation lets its setup.py
  # fetch a prebuilt wheel from GitHub releases (no nvcc, no hang). Best-effort.
  pip install ninja packaging
  pip install causal-conv1d --no-build-isolation || echo "[env] no matching causal-conv1d wheel; GDN fast path stays off (correct, slower)"
fi
# Guard: fla's Hopper backward JIT cannot compile on this node's old nvcc and
# there is no working fla path here -- refuse to launch while it's importable.
if python -c "import fla" 2>/dev/null; then
  echo "[env] flash-linear-attention is installed in this venv; its backward will crash."
  echo "[env] Remove it: $WORK_DIR/venv/bin/pip uninstall -y flash-linear-attention"
  exit 1
fi

# Propagate the vLLM shims into every python subprocess: vLLM inspects model
# architectures in an isolated child process, where the parent's monkeypatches
# don't exist. sitecustomize is gated on TRAPQA_SHIM_PATH, so python/pip runs
# outside this job never import anything.
export TRAPQA_SHIM_PATH="$SHIM"
# blank the gate for this probe so a previous run's sitecustomize can't pollute the capture
SITE_DIR="$(TRAPQA_SHIM_PATH= python -c 'import site; print(site.getsitepackages()[0])')"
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

# ====================== DATA PREP (xlsx -> jsonl) ============================
if [[ ! -f "$DATA" ]]; then
  echo "[prep] data file not found: $DATA"
  echo "[prep] Place TRAP-QA.xlsx in $WORK_DIR, or point TRAPQA_DATA at the data file."
  exit 1
fi
if [[ "$DATA" == *.xlsx ]]; then
  JSONL="${DATA%.xlsx}.jsonl"
  if [[ ! -f "$JSONL" || "$DATA" -nt "$JSONL" ]]; then
    python3 - "$DATA" "$JSONL" "$Q_COL" "$C_COL" "$P_COL" "$I_COL" << 'PYEOF'
import json, re, sys
import pandas as pd
src, dst, qc, cc, pc, ic = sys.argv[1:7]
df = pd.read_excel(src)
missing = [c for c in (qc, cc, ic) if c not in df.columns]
if missing:
    sys.exit(f"FATAL: xlsx missing columns {missing}; have {list(df.columns)}")
placeholder = re.compile(r"^\s*(\[?\s*left\s+empty|n/?a|not\s+applicable)", re.I)
n = 0
with open(dst, "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        q = str(row[qc]).strip()
        if not q or q.lower() == "nan":
            continue
        partial = str(row[pc]).strip() if pc in df.columns and pd.notna(row.get(pc)) else ""
        if placeholder.match(partial) or partial.lower() == "nan":
            partial = ""
        rec = {
            "messages": [{"role": "user", "content": q}],
            "rubric_correct": str(row[cc]).strip(),
            "rubric_partial": partial,
            "rubric_incorrect": str(row[ic]).strip(),
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
print(f"[prep] wrote {n} questions -> {dst}")
PYEOF
  fi
  DATA="$JSONL"
fi

# =========================== AUTO-RESUME =====================================
LATEST_CKPT="$(ls -dt "$OUT"/*/checkpoint-* 2>/dev/null | head -1 || true)"
RESUME_ARGS=()
if [[ -n "$LATEST_CKPT" ]]; then
  echo "[resume] continuing from $LATEST_CKPT"
  # NOTE: the resume-time optimizer dtype fix lives in trapqa_reward_plugin.py
  # (loaded via --external_plugins, so it runs in the trainer process). On resume
  # torch restores the Adam moments as fp32 while the bf16 model emits bf16 grads;
  # torch's Adam -- single- AND multi-tensor -- requires the moment and grad to
  # share a dtype, so the plugin casts each grad to its moment's dtype right
  # before optimizer.step(). Editing the checkpoint can't fix this reliably
  # because load restores the moment dtype regardless of what's on disk.
  RESUME_ARGS=(--resume_from_checkpoint "$LATEST_CKPT")
fi

# ================= TIMEOUT HANDLING (600 s before the 48 h wall) =============
requeue_on_usr1() {
  echo "[$(date)] USR1 received: wall limit near. Latest checkpoint will resume on requeue."
  scontrol requeue "$SLURM_JOB_ID" || echo "[warn] requeue failed; resubmit this script manually."
}
trap requeue_on_usr1 USR1

# ============================ TRAIN ==========================================
# Rollouts run with the model's thinking mode ON (Qwen3.6 hybrid-thinking
# default) to match the baseline evaluation condition, where candidates were
# queried at reasoning effort max. Completion lengths are sized for thinking
# traces; overlong_filter drops truncated rollouts from the loss. Qwen3.6's
# hybrid Gated DeltaNet stack keeps KV cost low even at 8K completions.
# Flag names follow ms-swift's GRPO docs (DAPO knobs: epsilon_high,
# dynamic_sample, max_resample_times, overlong_filter).
swift rlhf \
  --rlhf_type grpo \
  --model Qwen/Qwen3.6-27B \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --lora_dtype bfloat16 \
  --torch_dtype bfloat16 \
  --dataset "$DATA" \
  --external_plugins "$PLUGIN" "$SHIM" \
  --reward_funcs trapqa_rubric \
  --num_generations 8 \
  --generation_batch_size 32 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 16 \
  --max_completion_length 8192 \
  --max_length 9216 \
  --temperature 1.0 \
  --learning_rate 1e-5 \
  --optim adamw_torch \
  --beta 0.04 \
  --epsilon 0.2 \
  --epsilon_high 0.28 \
  --dynamic_sample true \
  --max_resample_times 3 \
  --overlong_filter true \
  --log_completions true \
  --enable_thinking true \
  --num_train_epochs 6 \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.5 \
  --sleep_level 2 \
  --vllm_engine_kwargs '{"additional_config": {"gdn_prefill_backend": "triton"}}' \
  --dataloader_num_workers 2 \
  --save_steps 10 \
  --save_total_limit 3 \
  --logging_steps 1 \
  --report_to tensorboard \
  --output_dir "$OUT" \
  "${RESUME_ARGS[@]}" &

TRAIN_PID=$!
wait "$TRAIN_PID"
EXIT=$?
echo "[$(date)] training exited with code $EXIT"
exit $EXIT