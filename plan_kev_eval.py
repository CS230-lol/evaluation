"""The plan of a Kev evaluation job, for the model's owner to confirm before any GPU job starts.

    python plan_kev_eval.py --model kev-4b-conda                 # full run on every test set
    python plan_kev_eval.py --model kev-4b-conda --smoke         # 20-message smoke test on the model's own test set
    python plan_kev_eval.py --model kev-4b-conda --datasets lol conda

Prints the checkpoint, the GPU, each test set with messages left to run and estimated time, the estimated total time
and cost, the models this one is compared against, and where results go. It runs nothing on the GPU and needs no kev
package. Exit status: 0 = plan printed; 1 = the job cannot run as configured (e.g. the checkpoint is not a local Kev
run folder).

Time estimate: GPU forward time grows with input length, about 1 ms per input token for Kev-4B in fp32 on an L40S
(measured on this pipeline's GameTox and Jigsaw runs: 0.96 and 1.13 ms per token), plus about 2 minutes to load the
model for each test set. If the model has a smoke-test run (--smoke), its own measured ms per token is used instead.
Input tokens are estimated from characters (about 4 characters per token, also measured)."""
import argparse
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from backends.kev_backend import STATE_FORMATS
from common import PROMPT_VERSION, config, load_items, model_spec, read_jsonl, run_dir, user_prompt

MS_PER_TOKEN_DEFAULT = 1.0     # Kev-4B, fp32, L40S (measured 0.96-1.13)
CHARS_PER_TOKEN = 4.0          # measured 3.87-4.03 on GameTox and Jigsaw
LOAD_SECONDS = 120             # model load per test set (run.py loads the checkpoint once per invocation)
SMOKE_N = 20
LLM = "gpt-oss-120b"


def gpu_name():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        return ", ".join(sorted(set(out.splitlines()))) or None
    except (OSError, subprocess.SubprocessError):
        return None


def ec2_instance_type():
    """The EC2 instance type from the instance metadata service (IMDSv2), or None off EC2."""
    try:
        req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request("http://169.254.169.254/latest/meta-data/instance-type",
                                     headers={"X-aws-ec2-metadata-token": token})
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except OSError:
        return None


def check_checkpoint(path):
    """Problems with a checkpoint that must be a local Kev run folder (no Hugging Face download)."""
    p = Path(os.path.expanduser(str(path)))
    if not p.is_absolute():
        return [f"checkpoint {path!r} is not an absolute path; set the full path of the local run folder"]
    if not p.is_dir():
        return [f"checkpoint folder {p} does not exist on this machine"]
    if not (p / "head.pt").exists():
        return [f"{p} has no head.pt: not a Kev run folder (point at the folder that holds head.pt and the weights)"]
    return []


def measured_ms_per_token(model):
    """ms per input token from the model's smoke-test run(s), or None."""
    tokens = ms = 0
    for d in config("datasets"):
        path = run_dir(d, model, tag=f"n{SMOKE_N}-toxic-only") / "predictions.jsonl"
        if path.exists():
            for r in read_jsonl(path):
                if r.get("input_tokens") and r.get("forward_ms") is not None:
                    tokens += r["input_tokens"]; ms += r["forward_ms"]
    return ms / tokens if tokens else None


def done_ids(path):
    if not path.exists():
        return set()
    latest = {}
    for r in read_jsonl(path):
        latest[r["id"]] = r
    return {i for i, r in latest.items() if not r.get("retryable")}


def llm_status(dataset):
    """Whether the LLM's runs on a test set exist yet (they are made separately, on the laptop)."""
    n = len(load_items(dataset))
    have = [f"{effort} {len(done_ids(run_dir(dataset, LLM, mode) / 'predictions.jsonl')):,}/{n:,}"
            for mode, effort in (("off", "low"), ("on", "high"))]
    return "LLM runs so far: " + ", ".join(have)


def fmt_time(seconds):
    m = round(seconds / 60)
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{max(m, 1)} min"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", nargs="+", choices=sorted(config("datasets")), help="default: all")
    ap.add_argument("--smoke", action="store_true", help=f"plan a {SMOKE_N}-message smoke test on the model's own test set")
    a = ap.parse_args()

    spec = model_spec(a.model)
    if spec["kind"] != "kev":
        raise SystemExit(f"{a.model} is not a Kev model")
    datasets = [spec["dataset"]] if a.smoke else (a.datasets or list(config("datasets")))
    limit = SMOKE_N if a.smoke else None
    tag = f"n{SMOKE_N}-toxic-only" if a.smoke else "toxic-only"
    problems = check_checkpoint(spec["checkpoint"])
    state_format = spec.get("state_format")
    if state_format is not None and state_format not in STATE_FORMATS:
        problems.append(f"unknown state_format {state_format!r} in config/models.json: expected one of {sorted(STATE_FORMATS)}")
    state_fn = STATE_FORMATS.get(state_format)   # None: the test set's input as given

    measured = measured_ms_per_token(a.model)
    rate = measured or MS_PER_TOKEN_DEFAULT
    rate_note = (f"{rate:.2f} ms per input token, measured on this model's smoke test" if measured else
                 f"{rate:.2f} ms per input token (Kev-4B, fp32, L40S); a smaller model or faster GPU is quicker. "
                 f"Run the smoke test first for an estimate from this model")

    rows, total_s, total_msgs = [], 0.0, 0
    for d in datasets:
        items = load_items(d, limit)
        out = run_dir(d, a.model, tag=tag)
        done = done_ids(out / "predictions.jsonl")
        todo = [it for it in items if it["id"] not in done]
        records = [{**it["record"], "state": state_fn(it["record"]["state"])} if state_fn else it["record"] for it in todo]
        tokens = sum(len(user_prompt(r)) for r in records) / CHARS_PER_TOKEN
        seconds = (tokens * rate / 1000 + LOAD_SECONDS) if todo else 0
        total_s += seconds; total_msgs += len(todo)
        rows.append((d, len(items), len(done), len(todo), tokens / max(len(todo), 1), seconds, out))

    others = [m for m, s in config("models").items() if s["kind"] == "kev" and m != a.model]
    instance, gpu = ec2_instance_type(), gpu_name()
    price = spec.get("gpu_usd_per_hour")
    lines = [f"KEV EVALUATION PLAN ({'smoke test' if a.smoke else 'full run'}) - confirm with the model's owner before running",
             "",
             f"Model:       {a.model} (fine-tuned for {spec['dataset']})",
             f"Checkpoint:  {spec['checkpoint']}",
             f"GPU:         {gpu or 'not detected (no nvidia-smi)'}; EC2 instance: {instance or 'not detected'}; "
             f"config says: {spec.get('gpu', '?')} at ${price}/h",
             f"Setup:       prompt {PROMPT_VERSION}, toxic question only, fp32, one message at a time, threshold 0.5",
             *([f"Input:       each message alone, \"REPLY:\\n\" + message, ' [SEPA] ' written ' / ' as in CONDA training, "
                f"not the test set's input (state_format "
                f"{state_format}; see config/models.json _notes)"] if state_fn else []),
             "",
             "Test sets:"]
    for d, n, done, todo, mean_tok, seconds, _ in rows:
        state = "already complete" if not todo else f"{todo} to run (~{mean_tok:.0f} tokens each), ~{fmt_time(seconds)}"
        lines.append(f"  - {d:8s} {n:>6,} messages, {done:,} done, {state}")
    lines += ["",
              f"Estimated time:  ~{fmt_time(total_s)} for {total_msgs:,} messages (could be 0.5x to 2x; {rate_note})",
              f"Estimated cost:  ~${total_s / 3600 * price:.2f} of GPU time at ${price}/h" if price else
              "Estimated cost:  unknown (gpu_usd_per_hour missing in config/models.json)",
              "",
              "Compared against:",
              f"  - the other fine-tuned Kev models on the same test sets: {', '.join(others) or '(none registered)'}",
              f"  - {LLM} at low and high reasoning effort, on {spec['dataset']} (paired comparison; "
              f"{llm_status(spec['dataset'])})",
              "",
              "Results go to:"]
    lines += [f"  - {out.relative_to(out.parents[2])}" for *_, out in rows]
    if instance and spec.get("gpu") and instance not in spec["gpu"]:
        problems.append(f"this machine is {instance} but config/models.json says {spec['gpu']!r}: update gpu and "
                        f"gpu_usd_per_hour so the cost is right")
    if problems:
        lines += ["", "CANNOT RUN AS CONFIGURED:"] + [f"  ! {p}" for p in problems]
    else:
        cmd = f"zsh scripts/eval_kev_all.sh {a.model}" + (" --smoke" if a.smoke else "") + \
              (f" --datasets {' '.join(a.datasets)}" if a.datasets and not a.smoke else "") + " --confirmed"
        lines += ["", f"After the owner confirms, run:  {cmd}"]
    print("\n".join(lines))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
