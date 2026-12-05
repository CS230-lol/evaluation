"""Predictions of one model on one test set, in a common format, for a fine-tuned Kev model or an LLM.

    python run.py --model kev-4b-gametox                                  # on the GPU box; dataset from the model
    python run.py --model sonnet-5.5 --dataset gametox --reasoning off --limit 50
    python run.py --model gpt-6.2-sol --dataset lol --reasoning on --concurrency 16 --max_cost 40

Writes runs/<dataset>/<model>[-reasoning-<on|off>][-effort-<e>][-<tag>]-dataset-toxicity-v1/:
  predictions.jsonl   one row per message: id, label, pred, p_toxic, p_method, raw_output, input/output tokens,
                      latency_ms, cost_usd, error (plus backend-specific fields)
  run.json            the model, request settings, and per-session timings (for throughput)

Resumable: ids already in predictions.jsonl are skipped, except rows marked retryable (throttling, server errors).
--limit takes a fixed random sample, the same for every model, so pilots are paired. --max_cost stops an LLM run once
the money spent in this directory passes the limit (default $5, so a full run has to ask for it)."""
import argparse
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

from common import PROMPT_VERSION, SYSTEM, PredictionWriter, config, load_items, model_spec, read_jsonl, run_dir, toxic_question


def backend_for(spec, a):
    kind = spec["kind"]
    if kind == "kev":
        from backends.kev_backend import KevBackend
        return KevBackend(spec, device=a.device, dtype=a.kev_dtype, toxic_only=a.toxic_only)
    if a.reasoning is None:
        raise SystemExit(f"{spec['name']} is an LLM: pass --reasoning off or --reasoning on")
    if kind == "claude":
        from backends.bedrock_backend import ClaudeBackend
        return ClaudeBackend(spec, a.reasoning, a.effort, a.region, a.concurrency)
    if kind == "converse":
        from backends.bedrock_backend import ConverseBackend
        return ConverseBackend(spec, a.reasoning, a.effort, a.region, a.concurrency)
    if kind == "vllm":
        from backends.vllm_backend import VllmBackend
        if a.effort:
            raise SystemExit(f"{spec['name']} has no reasoning effort: drop --effort")
        return VllmBackend(spec, a.reasoning, a.concurrency)
    raise SystemExit(f"unknown model kind {kind!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a name in config/models.json")
    ap.add_argument("--dataset", choices=sorted(config("datasets")), help="default: the fine-tuned model's own dataset")
    ap.add_argument("--reasoning", choices=["off", "on"], help="LLMs only")
    ap.add_argument("--effort", help="LLMs only: override the effort in config/models.json")
    ap.add_argument("--limit", type=int, help="a fixed random sample of this many messages (pilot)")
    ap.add_argument("--concurrency", type=int, default=8, help="LLM requests in flight")
    ap.add_argument("--max_cost", type=float, default=5.0, help="USD; stop an LLM run past this (counts earlier sessions)")
    ap.add_argument("--region", default="us-east-2")
    ap.add_argument("--device", default="cuda", help="Kev only")
    ap.add_argument("--kev_dtype", choices=["fp32", "bf16"], default="fp32",
                    help="Kev only: fp32 = the exact path the reported numbers use; bf16 = serving speed")
    ap.add_argument("--toxic_only", action="store_true", help="Kev only: ask only the toxic question (default: all, as trained)")
    ap.add_argument("--tag", help="suffix for the run directory")
    a = ap.parse_args(argv)

    spec = model_spec(a.model)
    is_kev = spec["kind"] == "kev"
    dataset = a.dataset or spec.get("dataset")
    if not dataset:
        raise SystemExit("--dataset is required for an LLM")
    if not is_kev and a.reasoning is None:
        raise SystemExit(f"{a.model} is an LLM: pass --reasoning off or --reasoning on")
    if is_kev and (a.reasoning or a.effort):
        print("note: --reasoning / --effort do not apply to Kev; ignored", file=sys.stderr)
        a.reasoning = a.effort = None
    labelers = config("datasets")[dataset].get("labelers", [])
    if a.model in labelers:
        print(f"warning: {a.model} helped label {dataset}; its scores measure self-agreement", file=sys.stderr)

    tag = "-".join(t for t in [a.tag, f"n{a.limit}" if a.limit else None, "toxic-only" if a.toxic_only else None,
                               a.kev_dtype if is_kev and a.kev_dtype != "fp32" else None] if t) or None
    out = run_dir(dataset, a.model, a.reasoning, a.effort, tag)
    writer = PredictionWriter(out)
    items = load_items(dataset, a.limit)
    done = writer.done_ids()
    todo = [it for it in items if it["id"] not in done]
    spent = sum(r.get("cost_usd") or 0 for r in read_jsonl(writer.path)) if writer.path.exists() else 0.0
    print(f"{a.model} on {dataset} ({len(items)} messages): {len(done)} done, {len(todo)} to run -> {out}", flush=True)
    if not todo:
        return out

    backend = backend_for(spec, a)
    concurrency = getattr(backend, "concurrency", 1)
    meta_path = out / "run.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta.update(model=a.model, dataset=dataset, kind=spec["kind"], reasoning=a.reasoning, limit=a.limit,
                prompt_version=PROMPT_VERSION, prompt={"system": None if is_kev else SYSTEM, **toxic_question(dataset)},
                backend=backend.describe, spec={k: v for k, v in spec.items() if k != "name"})

    started, n_ok, n_err, stopped = time.time(), 0, 0, None

    def handle(item, result):
        nonlocal spent, n_ok, n_err
        row = {"id": item["id"], "label": item["label"], "model": a.model, "dataset": dataset,
               "reasoning": a.reasoning, "prompt_version": PROMPT_VERSION, "error": None, **result,
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        writer.write(row)
        spent += row.get("cost_usd") or 0
        if row["error"]:
            n_err += 1
        else:
            n_ok += 1
        if (n_ok + n_err) % 50 == 0:
            print(f"  {n_ok + n_err}/{len(todo)}  errors {n_err}  spent ${spent:.2f}  "
                  f"{(n_ok + n_err) / (time.time() - started):.1f} msg/s", flush=True)

    try:
        if concurrency <= 1:
            for item in todo:
                if not is_kev and spent > a.max_cost:
                    stopped = f"max_cost ${a.max_cost} reached"; break
                handle(item, backend(item))
        else:
            pending, queue = {}, iter(todo)
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                while True:
                    while len(pending) < concurrency and not stopped:
                        if spent > a.max_cost:
                            stopped = f"max_cost ${a.max_cost} reached"; break
                        item = next(queue, None)
                        if item is None:
                            break
                        pending[pool.submit(backend, item)] = item
                    if not pending:
                        break
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        handle(pending.pop(fut), fut.result())   # a ConfigError propagates and stops the run
    except KeyboardInterrupt:
        stopped = "interrupted"
    except Exception as exc:
        stopped = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        wall = time.time() - started
        meta["sessions"].append({"started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
                                 "wall_seconds": round(wall, 1), "messages": n_ok + n_err, "errors": n_err,
                                 "concurrency": concurrency, "stopped": stopped})
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"done: {n_ok} ok, {n_err} errors in {wall:.0f}s; spent ${spent:.2f} in this directory"
          + (f"; stopped: {stopped}" if stopped else ""), flush=True)
    return out


if __name__ == "__main__":
    main()
