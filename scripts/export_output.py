"""Copy one Kev model's evaluation results into output/<own dataset>-kev-<size>/ (for example output/gametox-kev-4b/).

    python scripts/export_output.py kev-4b-gametox
    python scripts/export_output.py kev-4b-gametox kev-0.8b-gametox

For each test set, copies runs/<dataset>/<model>-toxic-only-<prompt version>/ (predictions.jsonl, run.json) to
output/<name>/<dataset>/, and writes output/<name>/summary.json (score.summarize per test set) and
output/<name>/results.md (one table: metrics x test sets). runs/ stays the source the pipeline reads (matrix.py,
compare.py); output/ is a per-model copy for sharing. Missing test sets are listed, not an error."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import score  # noqa: E402
from common import PROMPT_VERSION, config, load_items, model_spec, run_dir  # noqa: E402

ROWS = [("Messages scored", lambda s: s["messages"], 0), ("Skipped (over Kev's context)", lambda s: s["skipped"], 0),
        ("F1 (toxic)", lambda s: s["quality"]["all"]["f1"], 3), ("Macro-F1", lambda s: s["quality"]["all"]["macro_f1"], 3),
        ("Accuracy", lambda s: s["quality"]["all"]["accuracy"], 3), ("ROC-AUC", lambda s: s["quality"]["all"]["roc_auc"], 3),
        ("PR-AUC", lambda s: s["quality"]["all"]["pr_auc"], 3), ("ECE", lambda s: s["quality"]["all"].get("ece"), 3),
        ("p50 GPU forward ms", lambda s: s["latency_ms"]["p50"], 0),
        ("USD per 1,000 messages", lambda s: s["cost"]["per_1k_messages_usd"], 3)]


def output_name(model):
    """kev-4b-gametox -> gametox-kev-4b; a model with no own test set (released Kev) keeps its name."""
    size, home = model.split("-")[1], model_spec(model).get("dataset")
    return f"{home}-kev-{size}" if home else model


def fmt(v, digits):
    if v is None:
        return "-"
    return f"{v:,.0f}" if digits == 0 else f"{v:.{digits}f}"


def export(model):
    spec = model_spec(model)
    out = ROOT / "output" / output_name(model)
    datasets = list(config("datasets"))
    summaries, missing = {}, []
    for d in datasets:
        src = run_dir(d, model, tag="toxic-only")
        if not (src / "predictions.jsonl").exists():
            missing.append(d)
            continue
        dst = out / d
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("predictions.jsonl", "run.json"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        s = summaries[d] = score.summarize(src)
        s["run"] = str(src.relative_to(ROOT))
        s["test_set_size"] = len(load_items(d))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"model": model, "spec": spec, "prompt_version": PROMPT_VERSION,
                                                  "missing": missing, "by_dataset": summaries}, indent=2) + "\n")
    cols = [d for d in datasets if d in summaries]
    lines = [f"# {model} on every test set", "",
             f"Checkpoint `{spec['checkpoint']}`, {spec.get('gpu')}. Prompt {PROMPT_VERSION} (each test set's own toxic "
             f"question), toxic question only, fp32, threshold 0.5. \\* = the model's own test set "
             f"({spec.get('dataset') or 'none: not fine-tuned'}). Copied from `runs/<dataset>/{run_dir(cols[0] if cols else 'gametox', model, tag='toxic-only').name}/`.", ""]
    if missing:
        lines += [f"**Not run yet:** {', '.join(missing)}", ""]
    header = ["Metric"] + [d + ("\\*" if d == spec.get("dataset") else "") for d in cols]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, get, digits in ROWS:
        lines.append("| " + " | ".join([name] + [fmt(get(summaries[d]), digits) for d in cols]) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"{model} -> {out.relative_to(ROOT)} ({len(summaries)} test sets{'; missing ' + ', '.join(missing) if missing else ''})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for m in sys.argv[1:]:
        export(m)
