# Rubric-guided fine-tuning and general-capability evaluation

This folder holds the GRPO fine-tuning pipeline for TRAP-QA and the evaluation
suite used to check what that fine-tuning does to a model's general ability. It
covers Section 5.4 of the paper; the benchmark itself and its grading pipeline
live elsewhere in this repository.

```
run_trapqa_grpo.sh           rubric-rewarded GRPO fine-tuning (SLURM)
run_trapqa_eval.sh           evaluates base vs. tuned on seven public benchmarks
trapqa_reward_plugin.py      GRPO reward: applies each question's rubric to a rollout
trapqa_core_eval.py          CommonsenseQA, MMLU-Pro, GPQA-Diamond via EvalScope
trapqa_judge_eval.py         HLE, text-only and tool-free, LLM-judged
trapqa_beyondaime_eval.py    BeyondAIME, integer exact match
trapqa_cruxeval_i_eval.py    CRUXEval-I, verified by executing the predicted input
trapqa_mig_shim.py           library-scan fix required for vLLM on a MIG partition
summarize_eval.py            collects every tier into one base/tuned/delta table
plot_train_curves.py         training reward curve from the trainer state
eval/                        the result files behind the paper's capability table
```

## Requirements

One GPU with room for a 27B model in bf16 plus vLLM's KV cache; the reported runs
used a single H200 MIG partition (7g.141gb) under a 64 GB host memory cap.
`pip install -r requirements.txt`, or simply launch the training script, which
bootstraps the environment on first run.

An `OPENROUTER_API_KEY` is required: the GRPO reward and the HLE judge both call a
hosted model. Export it, or place the key in `~/.env`.

## Fine-tuning

```bash
export TRAPQA_WORK=/path/to/workdir        # defaults to ~/rft
cp ../data/raw/TRAP-QA.xlsx "$TRAPQA_WORK"/   # or: export TRAPQA_DATA=$PWD/../data/raw/TRAP-QA.xlsx
sbatch run_trapqa_grpo.sh
```

LoRA rank 32 (alpha 64), eight rollouts per question over all 294 items, effective
batch of 32 sequences, learning rate 1e-5, completions capped at 8,192 tokens, six
epochs. Two DAPO-style stabilizers are enabled: asymmetric clip-higher (0.2 against
0.28) and dynamic sampling. A KL penalty to the base model guards general capability.

Checkpoints land in `$TRAPQA_WORK/output/<run>/checkpoint-*`. Note that the work
directory is deliberately outside the repository: adapters are published on the Hub
rather than committed. The adapter behind the paper's numbers is at
[hangyiw/Qwen3.6-27B-TRAP-QA-GRPO-LoRA](https://huggingface.co/hangyiw/Qwen3.6-27B-TRAP-QA-GRPO-LoRA).

## Evaluation

```bash
sbatch run_trapqa_eval.sh                  # picks up the newest checkpoint
python summarize_eval.py "$TRAPQA_WORK/eval"
```

The script merges the LoRA adapter, then evaluates the base model and the merged
fine-tune under identical decoding — greedy, thinking at maximum effort, 16,384 new
tokens — so any difference comes from the weights rather than the sampler. Each model
is served locally with `swift deploy` and answers seven benchmarks. LiveBench is
cloned automatically into the work directory and installed in its own virtualenv, so
its pinned dependencies cannot perturb the main environment.

Every tier writes a `.done` marker, so an interrupted job resumes where it stopped.
Delete the marker to force a re-run.

### Useful environment variables

| variable | default | effect |
|---|---|---|
| `TRAPQA_WORK` | `~/rft` | working directory for data, checkpoints, results |
| `TRAPQA_DATA` | `$TRAPQA_WORK/TRAP-QA.xlsx` | path to the benchmark workbook |
| `TRAPQA_BASE_MODEL` | `Qwen/Qwen3.6-27B` | model to fine-tune and to use as the baseline |
| `TRAPQA_CKPT` | newest checkpoint | evaluate a specific checkpoint instead |
| `TRAPQA_EVAL_LIMIT` | unset | cap every dataset at N items for a smoke run |
| `TRAPQA_EVAL_MAXTOK` | `16384` | max new tokens per response |
| `TRAPQA_EVAL_BS` | `48` | concurrent requests into the served endpoint |
| `TRAPQA_JUDGE_WORKERS` | `16` | parallel judge calls |
| `TRAPQA_SKIP_LIVEBENCH` | unset | set to `1` to skip the LiveBench tier |
| `TRAPQA_PY_MODULE` | unset | `module load` this before running, if your site needs it |

The workbook's column names can be overridden with `TRAPQA_Q_COL`, `TRAPQA_C_COL`,
`TRAPQA_P_COL` and `TRAPQA_I_COL` (question, and the three grade descriptions).

## Notes on the environment

The `#SBATCH` directives at the top of both scripts describe the cluster this was
developed on; adjust the partition, GPU type and node name for your scheduler.

`trapqa_mig_shim.py` is loaded through `sitecustomize` and backports vLLM's
prefix-match fix for its loaded-library scan. Without it, tilelang's CUDA runtime
stub is mistaken for the real one on a MIG device. It is a no-op elsewhere.

`flash-linear-attention` must stay uninstalled: its Hopper backward pass JITs through
tilelang and needs a recent `nvcc`. The training script refuses to launch while `fla`
is importable, because the Torch fallback is correct and the JIT path is not
available here.

## Links

- Trained adapter: <https://huggingface.co/hangyiw/Qwen3.6-27B-TRAP-QA-GRPO-LoRA>
- Base model: <https://huggingface.co/Qwen/Qwen3.6-27B>