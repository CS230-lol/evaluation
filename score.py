"""Metrics of one run, and a paired comparison of two runs on the messages both answered. Standard library only.

    python score.py runs/gametox/kev-4b-gametox
    python score.py runs/gametox/kev-4b-gametox runs/gametox/sonnet-5.5-reasoning-off   # adds the paired bootstrap

Quality (toxic = positive class, threshold 0.5 on p_toxic): accuracy, precision, recall, F1, macro-F1, ROC-AUC, PR-AUC
(average precision), plus Brier and ECE for calibration. Every quality metric is given twice:
  all       every test message; a failed row (refusal, parse error, cut off) counts as predicted non-toxic, p = 0.5
  answered  only the messages the model answered
Skipped messages (error "context_overflow": longer than the model's context) are in neither view, nor in the paired
comparison, and are counted under "skipped".
Cost: total and per 1,000 messages. Latency: p50 / p95 / mean model compute time per message (Kev: GPU forward pass;
LLM: Bedrock server-side time; the end-to-end time is in latency_wall_ms), and throughput (messages per second of wall
time, at the run's concurrency). Failures: rate by kind.

The paired bootstrap resamples the shared messages (2,000 times, seed 230) and gives the difference A - B with a 95%
interval for accuracy, F1, macro-F1, ROC-AUC and PR-AUC (the `all` view)."""
import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

from common import read_predictions

SEED = 230


# --- metrics --------------------------------------------------------------------------------------------------------

def roc_auc(y, s):
    pos = sum(y); neg = len(y) - pos
    if not pos or not neg:
        return None
    pairs = sorted(zip(s, y))
    rank_sum, i = 0.0, 0
    while i < len(pairs):   # average ranks over ties (self-reported confidence has many)
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        mid = (i + j) / 2 + 1
        rank_sum += mid * sum(1 for k in range(i, j + 1) if pairs[k][1])
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def average_precision(y, s):
    """PR-AUC as average precision, with tied scores taken as one threshold (so ties do not depend on order)."""
    total = sum(y)
    if not total:
        return None
    order = sorted(range(len(y)), key=lambda i: -s[i])
    tp = fp = 0; ap = 0.0; i = 0
    while i < len(order):
        j = i; tp_block = 0
        while j < len(order) and s[order[j]] == s[order[i]]:
            tp_block += y[order[j]]; j += 1
        tp += tp_block; fp += (j - i) - tp_block
        ap += tp_block / total * tp / (tp + fp)
        i = j
    return ap


def ece(y, p, bins=10):
    """Expected calibration error of the predicted class's confidence, 10 equal-width bins over [0.5, 1]."""
    conf = [max(q, 1 - q) for q in p]
    correct = [int((q >= 0.5) == bool(t)) for q, t in zip(p, y)]
    err = 0.0
    for b in range(bins):
        lo, hi = 0.5 + b * 0.5 / bins, 0.5 + (b + 1) * 0.5 / bins
        idx = [i for i, c in enumerate(conf) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            err += len(idx) / len(y) * abs(sum(conf[i] for i in idx) / len(idx) - sum(correct[i] for i in idx) / len(idx))
    return err


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def quality(y, pred, p, calibration=True):
    n = len(y)
    if not n:
        return {"n": 0}
    tp = sum(1 for t, q in zip(y, pred) if t and q); fp = sum(1 for t, q in zip(y, pred) if not t and q)
    fn = sum(1 for t, q in zip(y, pred) if t and not q); tn = n - tp - fp - fn
    out = {
        "n": n, "positives": sum(y),
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1(tp, fp, fn),
        "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
        "roc_auc": roc_auc(y, p),
        "pr_auc": average_precision(y, p),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
    if calibration:
        out["brier"] = sum((q - t) ** 2 for q, t in zip(p, y)) / n
        out["ece"] = ece(y, p)
    return out


def views(rows):
    """(y, pred, p) for the `all` view (failures as non-toxic, p 0.5) and the `answered` view."""
    all_ = ([int(r["label"]) for r in rows], [bool(r["pred"]) if r["p_toxic"] is not None else False for r in rows],
            [r["p_toxic"] if r["p_toxic"] is not None else 0.5 for r in rows])
    ok = [r for r in rows if r["p_toxic"] is not None]
    answered = ([int(r["label"]) for r in ok], [bool(r["pred"]) for r in ok], [r["p_toxic"] for r in ok])
    return all_, answered


def percentile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


LATENCY_NOTE = ("model compute time per message: Kev = GPU forward pass (forward_ms, or latency_ms of an imported run, "
                "which is already the forward time); LLM = Bedrock's server-side latency (server_latency_ms), the "
                "closest to GPU time Bedrock reports. Falls back to latency_ms when neither is recorded.")


def compute_ms(row):
    """The reported latency: model compute time, without the network or input encoding (see LATENCY_NOTE)."""
    for key in ("forward_ms", "server_latency_ms", "latency_ms"):
        if row.get(key) is not None:
            return row[key]
    return None


def failure_kind(error):
    return error.split(":")[0] if error else None


# Messages the model could not take as input (Kev: longer than its 384-token context; 68 CONDA messages). Decided
# 2026-12-03: skip them rather than truncate. They are left out of every metric, and out of paired comparisons, for
# every model, and reported as "skipped".
SKIPPED_ERROR = "context_overflow"


def is_skipped(row):
    return failure_kind(row.get("error")) == SKIPPED_ERROR


def summarize(run_dir):
    run_dir = Path(run_dir)
    every = list(read_predictions(run_dir).values())
    rows = [r for r in every if not is_skipped(r)]
    skipped = len(every) - len(rows)
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    all_, answered = views(rows)
    n = len(rows)
    kinds = {}
    for r in rows:
        k = failure_kind(r.get("error"))
        if k:
            kinds[k] = kinds.get(k, 0) + 1
    ok_rows = [r for r in rows if not r.get("error")]
    lat_wall = [r["latency_ms"] for r in ok_rows if r.get("latency_ms") is not None]
    lat = [compute_ms(r) for r in ok_rows if compute_ms(r) is not None]
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    sessions = [s for s in meta.get("sessions", []) if s.get("messages")]
    wall = sum(s["wall_seconds"] for s in sessions); msgs = sum(s["messages"] for s in sessions)
    tok_in = [r["input_tokens"] for r in rows if r.get("input_tokens") is not None]
    tok_out = [r["output_tokens"] for r in rows if r.get("output_tokens") is not None]
    return {
        "run": str(run_dir), "model": meta.get("model"), "dataset": meta.get("dataset"), "reasoning": meta.get("reasoning"),
        "prompt_version": meta.get("prompt_version"),
        "reasoning_effort": meta.get("backend", {}).get("additionalModelRequestFields", {}).get("reasoning_effort"),
        "messages": n, "skipped": skipped,
        "quality": {"all": quality(*all_), "answered": quality(*answered)},
        "failures": {"rate": sum(kinds.values()) / n if n else None, "by_kind": kinds,
                     "refusal_rate": kinds.get("refusal", 0) / n if n else None,
                     "parse_failure_rate": kinds.get("parse_error", 0) / n if n else None},
        "cost": {"total_usd": sum(costs) if costs else None,
                 "per_1k_messages_usd": 1000 * sum(costs) / len(costs) if costs else None,
                 "mean_input_tokens": statistics.mean(tok_in) if tok_in else None,
                 "mean_output_tokens": statistics.mean(tok_out) if tok_out else None},
        "latency_ms": {"p50": percentile(lat, 0.5), "p95": percentile(lat, 0.95),
                       "mean": statistics.mean(lat) if lat else None, "measures": LATENCY_NOTE},
        "latency_wall_ms": {"p50": percentile(lat_wall, 0.5), "p95": percentile(lat_wall, 0.95),
                            "mean": statistics.mean(lat_wall) if lat_wall else None,
                            "measures": "end to end as the caller sees it (LLM: includes the network; Kev: encoding + forward)"},
        "throughput": {"messages_per_second": msgs / wall if wall else None,
                       "concurrency": sorted({s.get("concurrency") for s in sessions}) or None},
    }


# --- paired comparison ----------------------------------------------------------------------------------------------

PAIRED = ("accuracy", "f1", "macro_f1", "roc_auc", "pr_auc")


def paired(run_a, run_b, resamples=2000):
    versions = []
    for directory in (run_a, run_b):
        path = Path(directory) / "run.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        versions.append(meta.get("prompt_version"))
    if versions[0] != versions[1]:
        raise SystemExit("the two runs use different prompt versions; rerun both with the standardized prompt")
    a, b = read_predictions(run_a), read_predictions(run_b)
    ids = sorted(i for i in set(a) & set(b) if not is_skipped(a[i]) and not is_skipped(b[i]))
    if not ids:
        raise SystemExit(f"no shared messages between {run_a} and {run_b}")
    ra, rb = [a[i] for i in ids], [b[i] for i in ids]
    if any(x["label"] != y["label"] for x, y in zip(ra, rb)):
        raise SystemExit("the two runs disagree on labels: are they on the same dataset?")
    (ya, pa, sa), _ = views(ra)
    (_, pb, sb), _ = views(rb)

    def metrics(idx):
        y = [ya[i] for i in idx]
        qa = quality(y, [pa[i] for i in idx], [sa[i] for i in idx], calibration=False)
        qb = quality(y, [pb[i] for i in idx], [sb[i] for i in idx], calibration=False)
        return {m: (qa[m] - qb[m]) if qa[m] is not None and qb[m] is not None else None for m in PAIRED}

    point = metrics(range(len(ids)))
    rng = random.Random(SEED)
    draws = {m: [] for m in PAIRED}
    for _ in range(resamples):
        d = metrics([rng.randrange(len(ids)) for _ in ids])
        for m in PAIRED:
            if d[m] is not None:
                draws[m].append(d[m])
    out = {"a": str(run_a), "b": str(run_b), "shared_messages": len(ids), "resamples": resamples, "difference_a_minus_b": {}}
    for m in PAIRED:
        out["difference_a_minus_b"][m] = {"point": point[m], "ci95": [percentile(draws[m], 0.025), percentile(draws[m], 0.975)]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="one run directory, or two for a paired comparison")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    out = {"runs": [summarize(r) for r in a.runs]}
    if len(a.runs) == 2:
        out["paired"] = paired(a.runs[0], a.runs[1], a.bootstrap)
    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
