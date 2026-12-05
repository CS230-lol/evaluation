"""Run a kind "vllm" model (config/models.json) on every test set on a Modal GPU, through run.py unchanged.

    modal run --detach modal_vllm.py::go --args "--limit 50"                     # pilot: 50 messages per test set
    modal run --detach modal_vllm.py::go                                          # full run (a pilot is its own folder, -n50)
    modal run --detach modal_vllm.py::go --args "--datasets lol conda"
    modal volume get kev-finetune-runs llama-eval/runs/<set>/<run folder> runs/<set>/   # results back to this clone

One L40S container: it downloads the model's pinned revision (hf_repo, hf_revision) into the kev-hf-cache volume, checks
the safetensors files against weights_sha256, starts vLLM's OpenAI-compatible server on 127.0.0.1 (nothing leaves the
container; vLLM's usage stats are off), then runs `python run.py --model <model> --dataset <set> --reasoning <mode>` for
each test set. runs/ and logs/ live on the kev-finetune-runs volume under llama-eval/, committed after each test set,
so a stopped job resumes where it left off. This folder (code, config, data) is copied into the image.

Options (--args): --model (default llama-3.1-8b-instruct), --datasets (default all four), --limit N (pilot),
--reasoning (off, on or both; default off; the modes are the keys of the entry's max_tokens), --concurrency (requests
in flight, default 64), --max_cost (USD per run folder, default 10), --latency (after the
runs, a 200-message run per test set at concurrency 1, tag latency: the p50 ms that scripts/master_table.py reports).

The job fails (non-zero) if the server exits, if run.py fails, or if a run folder is left with retryable error rows;
running it again resumes and retries them."""
import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VLLM_VERSION = "0.33.0"
DATASETS = ["gametox", "lol", "jigsaw", "conda"]
HF, RUNS = "/hf", "/runs"
PORT = 8000

app = modal.App("llama-eval")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub")
         .env({"HF_HOME": HF, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
               "PYTHONUNBUFFERED": "1",
               # FlashInfer's sampler JIT-compiles CUDA code and the image has no nvcc; PyTorch's sampler is enough
               # for greedy decoding
               "VLLM_USE_FLASHINFER_SAMPLER": "0"})
         .add_local_dir(HERE, "/eval", ignore=[".git", ".venv", "runs", "logs", "output", "reports", "**/__pycache__"]))
hf_cache = modal.Volume.from_name("kev-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("kev-finetune-runs", create_if_missing=True)


def parse(argv):
    ap = argparse.ArgumentParser(prog="modal_vllm.py::go")
    ap.add_argument("--model", default="llama-3.1-8b-instruct")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max_cost", type=float, default=10.0)
    ap.add_argument("--latency", action="store_true", help="also a 200-message concurrency-1 run per test set")
    ap.add_argument("--reasoning", choices=["off", "on", "both"], default="off")
    return ap.parse_args(argv)


def leftover_errors(dataset, model, reasoning, tag):
    """Messages whose latest row is a retryable error, in that run folder."""
    from common import read_predictions, run_dir
    folder = run_dir(dataset, model, reasoning, tag=tag)
    if not (folder / "predictions.jsonl").exists():
        return None
    return sum(1 for r in read_predictions(folder).values() if r.get("error") and r.get("retryable"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch_weights(spec):
    """The pinned revision in the HF cache, its safetensors checked against weights_sha256. Returns the local folder."""
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(spec["hf_repo"], revision=spec["hf_revision"],
                                  allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))
    hf_cache.commit()
    expected = spec["weights_sha256"]
    found = sorted(p.name for p in path.glob("*.safetensors"))
    if found != sorted(expected):
        raise SystemExit(f"safetensors files {found} differ from weights_sha256 {sorted(expected)}")
    for name, digest in expected.items():
        got = sha256(path / name)
        if got != digest:
            raise SystemExit(f"{name}: sha256 {got} != {digest}: not the expected weights")
    print(f"weights OK: {len(expected)} files match weights_sha256 ({spec['hf_repo']}@{spec['hf_revision'][:12]})", flush=True)
    return path


def start_server(spec, path, log):
    cmd = ["vllm", "serve", str(path), "--served-model-name", spec["model_id"], "--host", "127.0.0.1",
           "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", str(spec.get("max_model_len", 8192)),
           "--generation-config", "vllm", "--disable-log-requests", *spec.get("vllm_args", [])]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    deadline = time.time() + 1200
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vllm serve exited with {proc.returncode}: see its log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    print("vllm server ready", flush=True)
                    return proc
        except OSError:
            pass
        time.sleep(5)
    proc.kill()
    raise SystemExit("vllm server not ready after 20 minutes")


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=6 * 3600, retries=0,
              volumes={HF: hf_cache, RUNS: runs})
def run_all(argv):
    a = parse(argv)
    work = Path(RUNS) / "llama-eval"
    for d in ("runs", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)
        os.symlink(work / d, f"/eval/{d}")
    sys.path.insert(0, "/eval")
    os.chdir("/eval")
    from common import model_spec
    spec = model_spec(a.model)
    if spec["kind"] != "vllm":
        raise SystemExit(f"{a.model} is kind {spec['kind']!r}, not vllm")
    path = fetch_weights(spec)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    with open(f"/eval/logs/{a.model}-vllm-{stamp}.log", "w") as log:
        server = start_server(spec, path, log)
        modes = ["off", "on"] if a.reasoning == "both" else [a.reasoning]
        missing = [m for m in modes if m not in spec["max_tokens"]]
        if missing:
            raise SystemExit(f"{a.model} has no reasoning mode {missing}: its modes are {sorted(spec['max_tokens'])}")
        jobs = [(d, m, a.limit, a.concurrency, None) for m in modes for d in a.datasets]
        if a.latency:
            jobs += [(d, m, 200, 1, "latency") for m in modes for d in a.datasets]
        try:
            for d, mode, limit, concurrency, tag in jobs:
                if server.poll() is not None:
                    raise SystemExit(f"vllm server exited ({server.returncode}) before {d}: see its log")
                cmd = [sys.executable, "-u", "run.py", "--model", a.model, "--dataset", d, "--reasoning", mode,
                       "--concurrency", str(concurrency), "--max_cost", str(a.max_cost)]
                cmd += ["--limit", str(limit)] if limit else []
                cmd += ["--tag", tag] if tag else []
                print("===", " ".join(cmd[2:]), flush=True)
                log_path = f"/eval/logs/{a.model}-{mode}-{d}{'-' + tag if tag else ''}-{stamp}.log"
                with open(log_path, "w") as out:
                    p = subprocess.run(cmd, cwd="/eval", stdout=out, stderr=subprocess.STDOUT, text=True)
                runs.commit()
                print("\n".join(Path(log_path).read_text().splitlines()[-3:]), flush=True)
                if p.returncode:
                    raise SystemExit(f"run.py failed on {d} (exit {p.returncode}); see {log_path[6:]}")
                if server.poll() is not None:
                    raise SystemExit(f"vllm server exited ({server.returncode}) during {d}: see its log")
                run_tag = "-".join(t for t in [tag, f"n{limit}" if limit else None] if t) or None
                left = leftover_errors(d, a.model, mode, run_tag)
                if left:
                    raise SystemExit(f"{d}: {left} messages still have a retryable error; run the job again to retry them")
        finally:
            server.terminate()
            runs.commit()
    return 0


@app.local_entrypoint()
def go(args: str = ""):
    parse(args.split())   # fail fast on bad options, before a GPU starts
    print("exit", run_all.remote(args.split()))
