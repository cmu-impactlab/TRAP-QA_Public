# -*- coding: utf-8 -*-
"""CRUXEval-I driver -- input prediction, in-process, NO Docker.

cruxeval-org/cruxeval (split: test): 800 short Python functions with input/output
pairs. The model is shown the function and an output and must supply arguments that
produce it, completing `assert f(??) == output`. Fields: code / input / output / id.

Grading follows the benchmark's own semantics: a predicted input counts as correct
when the function actually returns the target output for it, since more than one
input can be valid. The predicted arguments are parsed with `ast` and every
argument is screened before it runs: imports, dunder attribute access, and names
that reach the filesystem, process or interpreter are rejected, while ordinary
value expressions (a lambda, `dict(a=1)`, `range(...)`) are allowed, as they occur
in the reference inputs. All predictions are then checked in one subprocess that
caps address space and applies a per-item wall-clock timeout, which keeps a
runaway function from stalling the tier. No sandbox image is required.

The prompt is the upstream direct input-prediction template
(github.com/facebookresearch/cruxeval) so answers arrive in its [ANSWER] format.

Runs IN-PROCESS via vLLM (shims via sitecustomize). vLLM v1 spawns workers that
re-import this module, so all executable code is under __main__.

Usage (driven by run_trapqa_eval.sh):
  python trapqa_cruxeval_i_eval.py <model_path> <out_dir> [limit]
Env: TRAPQA_EVAL_MAXTOK (default 16384), TRAPQA_CRUX_TIMEOUT (seconds, default 6)
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPT = """You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the assertion with one such input that will produce the output when executing the function.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {output}
[/PYTHON]
[ANSWER]
"""

RUNNER = r"""
import ast, contextlib, io, json, resource, signal, sys

resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


class _Timeout(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(_Timeout()))
payload = json.load(open(sys.argv[1]))
limit = payload["timeout"]

for item in payload["items"]:
    verdict = False
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        with contextlib.redirect_stdout(io.StringIO()):   # keep the graded code off our stream
            ns = {}
            exec(item["code"], ns)
            result = eval("f(" + item["args"] + ")", ns)
        try:
            verdict = result == ast.literal_eval(item["output"])
        except Exception:
            verdict = repr(result) == item["output"]
    except BaseException:
        verdict = False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    sys.stdout.write(json.dumps({"i": item["i"], "ok": bool(verdict)}) + "\n")
    sys.stdout.flush()
"""


BLOCKED_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "exit", "quit",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
    "os", "sys", "subprocess", "shutil", "socket", "pathlib", "importlib",
    "builtins", "ctypes", "signal", "resource", "tempfile", "glob",
}


def safe_expression(node):
    """Reject anything that reaches outside plain value construction.

    CRUXEval inputs are values, but they are not always literals: lambdas,
    dict(a=1), range(...) and method calls all appear in the reference inputs, so
    the check has to allow expressions. It blocks imports, dunder attribute access
    (the usual route from an object back to the interpreter), and a list of names
    that touch the filesystem, the process, or the interpreter.
    """
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(sub, ast.Attribute) and sub.attr.startswith("__"):
            return False
        if isinstance(sub, ast.Name) and sub.id in BLOCKED_NAMES:
            return False
    return True


def predicted_args(text):
    """Return the arguments of the model's f(...) call as source, or None.

    Reads the [ANSWER] block and parses the completed assertion. The arguments are
    returned as source text and evaluated later alongside the function definition,
    which is how the benchmark itself grades; safe_expression screens them first.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.DOTALL)
    for body in reversed(blocks or [text]):
        body = body.strip()
        lines = body.splitlines()
        for candidate in (body, lines[-1].strip() if lines else ""):
            if not candidate.startswith("assert"):
                candidate = ("assert " + candidate) if candidate else ""
            try:
                node = ast.parse(candidate, mode="exec").body[0]
            except Exception:
                continue
            call = None
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                call = node.test.left
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Compare):
                call = node.value.left
            if not isinstance(call, ast.Call):
                continue
            if not safe_expression(call):
                continue
            try:
                parts = [ast.unparse(a) for a in call.args]
                parts += [f"{k.arg}={ast.unparse(k.value)}" for k in call.keywords if k.arg]
            except Exception:
                continue
            return ", ".join(parts)
    return None


def check_all(items, timeout):
    """Grade every prediction in one subprocess, one wall-clock timeout per item.

    A separate interpreter per prediction is far too slow on a shared filesystem,
    so all checks run in a single child: it enforces the per-item limit with an
    interval timer, caps address space, and streams one verdict per line.
    """
    verdicts = {}
    if not items:
        return verdicts
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"timeout": timeout, "items": items}, fh)
        path = fh.name
    try:
        proc = subprocess.Popen([sys.executable, "-c", RUNNER, path],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        done = 0
        for line in proc.stdout:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            verdicts[rec["i"]] = rec["ok"]
            done += 1
            if done % 100 == 0:
                print(f"[cruxeval-i] checked {done}/{len(items)}", flush=True)
        proc.wait(timeout=timeout + 60)
    finally:
        os.unlink(path)
    return verdicts


def main():
    model_path = sys.argv[1]
    out_dir = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
    maxtok = int(os.environ.get("TRAPQA_EVAL_MAXTOK", "16384"))
    timeout = float(os.environ.get("TRAPQA_CRUX_TIMEOUT", "6"))

    ds = load_dataset("cruxeval-org/cruxeval")["test"]
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def render(ex):
        msgs = [{"role": "user",
                 "content": PROMPT.format(code=ex["code"], output=ex["output"])}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [render(ex) for ex in ds]
    llm = LLM(model=model_path, trust_remote_code=True, dtype="bfloat16",
              gpu_memory_utilization=0.9, max_model_len=maxtok + 2048,
              gdn_prefill_backend="triton")
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=maxtok))

    items = []
    for i, (ex, o) in enumerate(zip(ds, outs)):
        args = predicted_args(o.outputs[0].text)
        if args is None:
            continue
        items.append({"i": i, "code": ex["code"], "args": args, "output": ex["output"]})
    parsed = len(items)
    print(f"[cruxeval-i] grading {parsed} parsed predictions", flush=True)
    verdicts = check_all(items, timeout)
    correct = sum(1 for v in verdicts.values() if v)
    n = len(ds)
    acc = correct / n if n else 0.0
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cruxeval_i_result.json"), "w") as f:
        json.dump({"dataset": "cruxeval_i", "n": n, "correct": correct,
                   "parsed": parsed, "accuracy": acc}, f, indent=2)
    print(f"[cruxeval-i] input prediction accuracy: {acc:.3f} ({correct}/{n}; "
          f"parsed {parsed}/{n}) -> {out_dir}")


if __name__ == "__main__":
    main()