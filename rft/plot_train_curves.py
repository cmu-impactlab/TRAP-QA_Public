#!/usr/bin/env python3
"""Plot the FULL GRPO reward curve (all steps, across a requeue/resume).

A requeue makes the trainer write a new TensorBoard run segment starting at the
resume step, so TB shows only the post-requeue tail. HF Trainer carries the full
`log_history` across a resume inside trainer_state.json, so this merges log_history
from *every* checkpoint by step -- one continuous 1..N reward curve even if the
final checkpoint's state was truncated or earlier checkpoints hold the front half.

For GRPO, reward (not the near-zero surrogate loss) is the training signal: it
should rise then plateau; a growing KL from the reference is the over-optimization
tell. This plots reward only.

Usage:  python plot_train_curves.py [OUTPUT_DIR]     # default: ~/rft/output
Writes: train_reward_all.png
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/rft/output")

# checkpoint-<number> only (skip checkpoint-*-merged, which has no trainer_state)
paths = [p for p in glob.glob(os.path.join(OUT, "*", "checkpoint-*", "trainer_state.json"))
         if re.search(r"/checkpoint-\d+/trainer_state\.json$", p)]
if not paths:
    sys.exit(f"no checkpoint trainer_state.json under {OUT}/*/checkpoint-*/")

# merge every checkpoint's history, keyed by step (later files fill/overwrite)
merged = {}
for p in sorted(paths):
    for rec in json.load(open(p)).get("log_history", []):
        step = rec.get("step")
        if step is not None:
            merged.setdefault(step, {}).update(rec)
steps = sorted(merged)

# locate the reward field (swift/HF naming varies across versions)
all_keys = {k for s in steps for k in merged[s]}
reward_keys = sorted(k for k in all_keys
                     if "reward" in k.lower()
                     and not any(x in k.lower() for x in ("std", "count", "max", "min")))
if not reward_keys:
    sys.exit("no reward field in log_history. Available keys:\n  " + "\n  ".join(sorted(all_keys)))
main = "reward" if "reward" in reward_keys else reward_keys[0]   # prefer the aggregate


def series(key):
    xs = [s for s in steps if isinstance(merged[s].get(key), (int, float))]
    return xs, [merged[s][key] for s in xs]


def ema(ys, alpha=0.1):
    out, acc = [], None
    for y in ys:
        acc = y if acc is None else (1 - alpha) * acc + alpha * y
        out.append(acc)
    return out


rx, ry = series(main)
print(f"merged {len(paths)} checkpoint state file(s): {len(steps)} logged steps, {steps[0]}..{steps[-1]}")
extra = [k for k in reward_keys if k != main]
print(f"reward field '{main}': {len(rx)} points" + (f"  (other reward keys present: {extra})" if extra else ""))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(rx, ry, lw=0.7, alpha=0.35, color="tab:green", label="original")
ax.plot(rx, ema(ry), lw=1.6, color="tab:green", label="smoothed")
ax.set_title(f"train/{main} (all steps)")
ax.set_xlabel("step")
ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig("train_reward_all.png", dpi=120)
print("wrote train_reward_all.png")
