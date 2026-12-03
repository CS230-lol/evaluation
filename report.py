"""Tables and plots for every run and comparison on a dataset.

    python report.py gametox

Writes reports/<dataset>.md (one row per run, then the paired differences) and, if matplotlib is installed,
reports/<dataset>_f1_vs_cost.png, _f1_vs_latency.png and _reliability.png."""
import argparse
import json
from pathlib import Path

import score
from common import ROOT, RUNS, config

REPORTS = ROOT / "reports"
COLUMNS = [("Acc", "accuracy"), ("P", "precision"), ("R", "recall"), ("F1", "f1"), ("Macro-F1", "macro_f1"),
           ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Brier", "brier"), ("ECE", "ece")]


def fmt(x, digits=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def label(s):
    mode = (f" (reasoning effort {s['reasoning_effort']})" if s.get("reasoning_effort") else
            f" (reasoning {s['reasoning']})" if s.get("reasoning") else "")
    return s["model"] + mode + f" [{s.get('prompt_version') or 'legacy prompt'}]"


def run_row(s):
    q = s["quality"]["all"]
    return ([label(s), str(s["messages"])] + [fmt(q.get(k)) for _, k in COLUMNS] +
            [fmt(s["cost"]["per_1k_messages_usd"], 3), fmt(s["latency_ms"]["p50"], 0), fmt(s["latency_ms"]["p95"], 0),
             fmt(s["throughput"]["messages_per_second"], 1), fmt(s["failures"]["rate"])])


HEADER = ["Model", "N"] + [c for c, _ in COLUMNS] + ["$ / 1k msgs", "p50 ms", "p95 ms", "msg/s", "Failed"]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def diff_rows(result):
    p = result["paired"]
    rows = []
    for m, d in p["difference_a_minus_b"].items():
        lo, hi = d["ci95"]
        rows.append([m, f"{d['point']:+.3f}" if d["point"] is not None else "-",
                     f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "-"])
    return rows


def comparison_table(result):
    out = [table(HEADER, [run_row(result["kev"]), run_row(result["llm_run"])]), "",
           f"Paired bootstrap, {result['paired']['shared_messages']} shared messages, Kev minus LLM:", "",
           table(["Metric", "Difference", "95% CI"], diff_rows(result))]
    return "\n".join(out)


def plots(dataset, summaries):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    for key, xlabel, suffix in [(lambda s: s["cost"]["per_1k_messages_usd"], "USD per 1,000 messages (log)", "f1_vs_cost"),
                                (lambda s: s["latency_ms"]["p50"], "p50 latency per message, ms (log)", "f1_vs_latency")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for s in summaries:
            x, y = key(s), s["quality"]["all"]["f1"]
            if x:
                ax.scatter(x, y, s=40)
                ax.annotate(label(s), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("F1 (toxic)"); ax.set_title(dataset)
        ax.grid(alpha=0.3); fig.tight_layout()
        path = REPORTS / f"{dataset}_{suffix}.png"; fig.savefig(path, dpi=150); plt.close(fig); paths.append(path)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    for s in summaries:
        rows = [r for r in score.read_predictions(s["run"]).values() if r["p_toxic"] is not None]
        bins = [[] for _ in range(10)]
        for r in rows:
            bins[min(int(r["p_toxic"] * 10), 9)].append(r)
        xs = [sum(r["p_toxic"] for r in b) / len(b) for b in bins if b]
        ys = [sum(r["label"] for r in b) / len(b) for b in bins if b]
        ax.plot(xs, ys, marker="o", ms=3, label=label(s))
    ax.set_xlabel("predicted p(toxic)"); ax.set_ylabel("fraction toxic"); ax.set_title(f"{dataset}: reliability")
    ax.legend(fontsize=7); fig.tight_layout()
    path = REPORTS / f"{dataset}_reliability.png"; fig.savefig(path, dpi=150); plt.close(fig); paths.append(path)
    return paths


def build(dataset):
    REPORTS.mkdir(exist_ok=True)
    runs = sorted(p.parent for p in (RUNS / dataset).glob("*/predictions.jsonl"))
    summaries = [score.summarize(r) for r in runs]
    spec = config("datasets")[dataset]
    lines = [f"# {dataset}", "", spec["domain"], "",
             "Threshold 0.5 on p(toxic). Kev p(toxic) is its calibrated head probability; LLM p(toxic) is its "
             "self-reported confidence. Failed rows (refusal, parse error, cut off) count as non-toxic with p = 0.5. "
             "Runs with different N are on different subsets: compare them through the paired table.", ""]
    if spec.get("labelers"):
        lines += [f"**Caution:** {spec.get('labeler_note', '')} Models: {', '.join(spec['labelers'])}.", ""]
    lines += ["## Runs", "", table(HEADER, [run_row(s) + [] for s in summaries]), ""]
    comparisons = sorted((RUNS / dataset / "comparisons").glob("*.json"))
    if comparisons:
        lines += ["## Paired comparisons (Kev minus LLM)", ""]
        for c in comparisons:
            result = json.loads(c.read_text())
            lines += [f"### {label(result['kev'])} vs {label(result['llm_run'])}, "
                      f"{result['paired']['shared_messages']} shared messages", "",
                      table(["Metric", "Difference", "95% CI"], diff_rows(result)), ""]
            if result.get("warning"):
                lines += [f"Warning: {result['warning']}", ""]
    images = plots(dataset, summaries)
    lines += [f"![{p.stem}]({p.name})" for p in images]
    out = REPORTS / f"{dataset}.md"
    out.write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", choices=sorted(config("datasets")))
    print(build(ap.parse_args().dataset))
