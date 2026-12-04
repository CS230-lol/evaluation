"""Cross-dataset table: every fine-tuned Kev model on every test set, from the runs with each dataset's own question.

    python matrix.py                      # all Kev models in config/models.json
    python matrix.py --models kev-4b-gametox kev-0.8b-lol

Reads runs/<dataset>/<model>-toxic-only-dataset-toxicity-v1/ (the run scripts/eval_kev_all.sh makes; a run that
answered every question in the record is used if there is no toxic-only run) and writes reports/kev_matrix.md: one
table per metric, models as rows, test sets as columns. A model's own test set (its "dataset" in config/models.json)
is marked with *. A missing run shows as "-"."""
import argparse

import score
from common import ROOT, config, load_items, run_dir
from report import fmt, table

METRICS = [("F1 (toxic)", lambda s: s["quality"]["all"]["f1"], 3),
           ("Macro-F1", lambda s: s["quality"]["all"]["macro_f1"], 3),
           ("Accuracy", lambda s: s["quality"]["all"]["accuracy"], 3),
           ("ROC-AUC", lambda s: s["quality"]["all"]["roc_auc"], 3),
           ("PR-AUC", lambda s: s["quality"]["all"]["pr_auc"], 3),
           ("ECE", lambda s: s["quality"]["all"].get("ece"), 3),
           ("p50 GPU forward time per message, ms", lambda s: s["latency_ms"]["p50"], 0),
           ("USD per 1,000 messages", lambda s: s["cost"]["per_1k_messages_usd"], 3)]


def find_run(dataset, model):
    for tag in ("toxic-only", None):
        d = run_dir(dataset, model, tag=tag)
        if (d / "predictions.jsonl").exists():
            return d
    return None


def main():
    models = {k: v for k, v in config("models").items() if v["kind"] == "kev"}
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", choices=sorted(models), default=sorted(models))
    a = ap.parse_args()
    datasets = list(config("datasets"))
    sizes = {d: len(load_items(d)) for d in datasets}
    summaries, partial, skipped = {}, [], []
    for m in a.models:
        for d in datasets:
            run = find_run(d, m)
            if run:
                s = summaries[m, d] = score.summarize(run)
                if s["messages"] + s["skipped"] < sizes[d]:
                    partial.append(f"{m} on {d}: {s['messages'] + s['skipped']} of {sizes[d]} messages")
                if s["skipped"]:
                    skipped.append(f"{m} on {d}: {s['skipped']}")
    header = ["Model"] + datasets
    lines = ["# Fine-tuned Kev models on every test set", "",
             "Each test set's own toxic question (prompt dataset-toxicity-v1, config/datasets.json), toxic question only, "
             "threshold 0.5. \\* = the model's own test set. Off-diagonal cells measure transfer to another domain and "
             "another label definition (asked with that test set's question).", ""]
    if partial:
        lines += ["**Incomplete runs** (not the whole test set): " + "; ".join(partial), ""]
    if skipped:
        lines += ["**Skipped messages** (longer than Kev's 384-token context; left out of every metric): "
                  + "; ".join(skipped), ""]
    for name, get, digits in METRICS:
        rows = []
        for m in a.models:
            row = [m]
            for d in datasets:
                s = summaries.get((m, d))
                cell = fmt(get(s), digits) if s else "-"
                row.append(cell + ("\\*" if models[m].get("dataset") == d else ""))
            rows.append(row)
        lines += [f"## {name}", "", table(header, rows), ""]
    out = ROOT / "reports" / "kev_matrix.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"{len(summaries)} of {len(a.models) * len(datasets)} model x dataset runs found -> {out}")


if __name__ == "__main__":
    main()
