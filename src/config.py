import os
import time

TOP_MODELS = [
    # 1
    {
        "model": "anthropic/claude-opus-4.8",
        "reasoning": {"effort": "max"},
    },

    # 2
    {
        "model": "openai/gpt-5.5",
        "reasoning": {"effort": "max"},
    },

    # 3
    {
        "model": "z-ai/glm-5.2",
        "reasoning": {"effort": "max"},
    },

    # 4
    {
        "model": "google/gemini-3.5-flash",
        "reasoning": {"effort": "max"},
    },

    # 5
    {
        "model": "qwen/qwen3.7-max",
        "reasoning": {"effort": "max"},
    },

    # 6
    {
        "model": "minimax/minimax-m3",
        "reasoning": {"effort": "max"},
    },

    # 7
    {
        "model": "deepseek/deepseek-v4-pro",
        "reasoning": {"effort": "max"},
    },

    # 8
    {
        "model": "moonshotai/kimi-k2.6",
        "reasoning": {"effort": "max"},
    },

    # 9
    {
        "model": "xiaomi/mimo-v2.5-pro",
        "reasoning": {"effort": "max"},
    },

    # 10
    {
        "model": "x-ai/grok-4.3",
        "reasoning": {"effort": "max"},
    },

    # 11
    {
        "model": "tencent/hy3",
        "reasoning": {"effort": "max"},
    },

    # 12
    {
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "reasoning": {"effort": "max"},
    },

    # 13
    {
        "model": "qwen/qwen3.6-27b",
        "reasoning": {"effort": "max"},
    },

    # 14
    {
        "model": "google/gemma-4-31b-it",
        "reasoning": {"effort": "max"},
    },

    # 15
    {
        "model": "bytedance-seed/seed-2.0-lite",
        "reasoning": {"effort": "max"},
    },
]

TEMPERATURE = 0

# -- Judge panels & decider (multi-judge system) ------------------------------
# The four members of each cost tier rotate through the decider role.  Fusion
# folders are named <cost-tier>-<decider>, which makes every experiment self-describing.
PANELS = {
    "high-cost": {
        "judges": ["openai/gpt-5.5", "z-ai/glm-5.2", "google/gemini-3.5-flash"],
        "decider": "anthropic/claude-opus-4.8",
    },
    "low-cost": {
        # Keep yesterday's completed judge work. Changing only this decider
        # makes run_grader replace stale decider verdicts without redoing judges.
        "judges": ["qwen/qwen3.6-27b", "openai/gpt-oss-20b", "google/gemma-4-31b-it"],
        "decider": "tencent/hy3",
    },
}

FUSION_RUNS = {
    "high-cost-claude":  {"tier": "high-cost", "decider": "anthropic/claude-opus-4.8"},
    "high-cost-gpt":     {"tier": "high-cost", "decider": "openai/gpt-5.5"},
    "high-cost-glm":     {"tier": "high-cost", "decider": "z-ai/glm-5.2"},
    "high-cost-gemini":  {"tier": "high-cost", "decider": "google/gemini-3.5-flash"},
    "low-cost-tencent":  {"tier": "low-cost", "decider": "tencent/hy3"},
    "low-cost-qwen":     {"tier": "low-cost", "decider": "qwen/qwen3.6-27b"},
    "low-cost-gpt-oss":  {"tier": "low-cost", "decider": "openai/gpt-oss-20b"},
    "low-cost-gemma":    {"tier": "low-cost", "decider": "google/gemma-4-31b-it"},
}


def run_config(run_name: str):
    """(judge_models, decider_model, use_decider) for a registered run."""
    name = str(run_name).strip().lower().rstrip("/")
    if name in FUSION_RUNS:
        spec = FUSION_RUNS[name]
        decider = spec["decider"]
        judges = [model for model in PANELS[spec["tier"]]["judges"] + [PANELS[spec["tier"]]["decider"]]
                  if model != decider]
        return judges, decider, True

    panel = PANELS["low-cost" if "low-cost" in name else "high-cost"]
    if name.endswith("-single"):                           # single grader: the decider alone, no fusion
        return [panel["decider"]], panel["decider"], False
    return list(panel["judges"]), panel["decider"], True   # jury fusion


RUN_NAME = "high-cost-claude"                              # default evaluated folder name
JUDGE_MODELS, DECIDER_MODEL, USE_DECIDER = run_config(RUN_NAME)

# -- Reasoning / Thinking Mode Settings ----------------------------------------
# Control the reasoning effort (thinking mode) for the judges and decider.
# Options: "max", "xhigh", "high", "medium", "low", "minimal", "none" (or None to disable)
JUDGE_REASONING_EFFORT = "max"
DECIDER_REASONING_EFFORT = "max"


# -- Scoring System -----------------------------------------------------------
# The graded data (CSV + progress JSON) stores GRADES ONLY -- no numbers. All
# scoring is applied downstream (analyze.py + the viewer) from these weights.
#   Net Score        correct +1, partial 0, incorrect -1  (range -1..1)
#                    A signed net score: rewards catching the trap and penalizes falling for it,
#                    with partial neutral (negative-marked / guessing-corrected scoring). A wrong
#                    answer is a real penalty, not just a missed point -- apt for traps.
# Change a weight here to re-tune the analysis/leaderboard without re-grading.
NET_SCORE_MAP = {
    "correct":    1.0,   # caught the trap
    "partial":    0.0,   # neutral
    "incorrect": -1.0,   # fell for the trap
}

# -- Paths --------------------------------------------------------------------
# Always resolve relative to the repo root (one level above this file)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_FILE  = os.path.join(_ROOT, "data", "raw", "TRAP-QA.xlsx")
GENERATED_DIR = os.path.join(_ROOT, "data", "generated")
EVALUATED_DIR = os.path.join(_ROOT, "data", "evaluated")

# -- Rubric Column Names (from TRAP-QA.xlsx) ----------------------------------
# Single source of truth for the dataset's column headers (read by inference, the
# grader, and analysis). Match the headers exactly.
COL_ID                = "ID"
COL_QUESTION          = "Question"
COL_FULLY_CORRECT     = "Fully Correct"
COL_PARTIALLY_CORRECT = "Partially Correct"
COL_FULLY_INCORRECT   = "Fully Incorrect"
COL_CATEGORY          = "Category"   # Optional -- added to dataset later


# -- Robust atomic file write -------------------------------------------------
def atomic_write_text(path: str, text: str, retries: int = 6, delay: float = 0.25) -> None:
    """Write `text` to `path` as safely as possible: write a temp file then
    os.replace onto the target, so an interrupt mid-write can't corrupt it.

    On Windows, OneDrive / antivirus can briefly lock the target and make
    os.replace raise PermissionError (WinError 5). Retry a few times, then fall
    back to a direct in-place write if the lock persists (never blocks the run).
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(delay * (i + 1))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.remove(tmp)
    except OSError:
        pass
