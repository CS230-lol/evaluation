"""Turn an earlier kev.benchmark scoring run into a run directory of this pipeline, so a Kev model already scored on
the test set needs no new GPU run.

    python import_kev.py --model kev-4b-gametox \
        --predictions ../gametox-kev-tuning/runs/gametox-kev4b-v1/scores/finetuned/test/predictions.jsonl \
        --calibration_fit ../gametox-kev-tuning/runs/gametox-kev4b-v1/scores/finetuned/calibration_fit.json

    python import_kev.py --model kev-0.8b-lol --temperature 1.8660659830736146 \
        --predictions data/imported/runs/kev/lol-chat-08b-e2-test/development/rows.json

The source is kev.benchmark's predictions.jsonl (raw logits and the forward time of each record) or its rows.json (raw
logits only: no latency, so no cost either). p_toxic = softmax(logits / T) with the fitted temperature T. latency_ms
is the forward time kev.benchmark measured (no encoding time), so it is a little lower than run.py's wall time per
record; run.json records this. Ids "custom/<n>" map to "<dataset>/<n>" and every label is checked against the test
file."""
import argparse
import json
import math
from pathlib import Path

from common import PredictionWriter, load_items, model_spec, read_jsonl, run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--predictions", type=Path, required=True, help="kev.benchmark predictions.jsonl (raw logits)")
    ap.add_argument("--calibration_fit", type=Path, help="calibration_fit.json with the temperature")
    ap.add_argument("--temperature", type=float, help="instead of --calibration_fit")
    a = ap.parse_args()

    spec = model_spec(a.model)
    dataset = spec["dataset"]
    t = a.temperature or json.loads(a.calibration_fit.read_text())["temperature"]
    labels = {it["id"]: it["label"] for it in load_items(dataset)}
    # Historical predictions cannot certify the new standardized inference prompt.
    out = run_dir(dataset, a.model, prompt_version=None)
    if (out / "predictions.jsonl").exists():
        raise SystemExit(f"{out} already has predictions; remove it first")
    writer = PredictionWriter(out)
    usd_per_ms = spec["gpu_usd_per_hour"] / 3600 / 1000
    if a.predictions.suffix == ".jsonl":   # predictions.jsonl: one line per record, with its rows and latency
        sources = [(s["id"], s["rows"], s["prediction"].get("latency_ms"), s["prediction"].get("input_tokens"))
                   for s in read_jsonl(a.predictions)]
    else:                                  # rows.json: one row per question; group = the record's id
        groups = {}
        for r in json.loads(a.predictions.read_text()):
            groups.setdefault(r["group"], []).append(r)
        sources = [(g, rows, None, None) for g, rows in groups.items()]
    n = 0
    for sid, rows, latency, input_tokens in sources:
        i = f"{dataset}/{sid.split('/')[-1]}"
        row = next(r for r in rows if r["question"] == "toxic")
        if row.get("inference_temperature", 1.0) != 1.0:
            raise SystemExit("source logits are not raw (inference_temperature != 1.0)")
        label = row["keys"][row["label"]] == "true"
        if labels.get(i) != label:
            raise SystemExit(f"{i}: label {label} does not match the test file ({labels.get(i)})")
        z = {k: v / t for k, v in zip(row["keys"], row["logits"])}
        m = max(z.values())
        p = math.exp(z["true"] - m) / sum(math.exp(v - m) for v in z.values())
        writer.write({"id": i, "label": label, "model": a.model, "dataset": dataset, "reasoning": None, "error": None,
                      "pred": p >= 0.5, "p_toxic": p, "p_method": "head",
                      "input_tokens": input_tokens, "output_tokens": 0, "reasoning_tokens": 0,
                      "questions_answered": len(rows), "latency_ms": latency,
                      "cost_usd": latency * usd_per_ms if latency is not None else None})
        n += 1
    if n != len(labels):
        print(f"warning: imported {n} of {len(labels)} test messages")
    total_s = sum(r["latency_ms"] or 0 for r in read_jsonl(writer.path)) / 1000
    (out / "run.json").write_text(json.dumps({
        "model": a.model, "dataset": dataset, "kind": "kev", "reasoning": None, "limit": None,
        "imported_from": str(a.predictions.resolve()), "temperature": t,
        "prompt_version": None, "prompt_note": "Historical source prompt; not verified against the standardized prompt",
        "latency_note": "forward time per record from kev.benchmark (fp32, one record at a time), without encoding",
        "backend": {"checkpoint": spec["checkpoint"], "gpu": spec.get("gpu"), "dtype": "fp32"},
        "sessions": [{"wall_seconds": round(total_s, 1), "messages": n, "errors": 0, "concurrency": 1,
                      "note": "sum of forward times, not a measured wall time"}] if total_s else []}, indent=2) + "\n")
    print(f"imported {n} predictions at T = {t:.4f} -> {out}")


if __name__ == "__main__":
    main()
