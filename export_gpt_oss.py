"""Copy the gpt-oss-120b results (current prompt version) into output/gpt-oss-low/ and output/gpt-oss-high/.

    python export_gpt_oss.py

For each effort and test set: output/gpt-oss-<effort>/<dataset>/predictions.jsonl (the latest row per message),
run.json and metrics.json (score.summarize). output/gpt-oss-<effort>/summary.md has one row per test set. Safe to rerun:
it overwrites the copies, so run it again after a job finishes or resumes. runs/ stays the working copy."""
import json
import shutil

import score
from common import PROMPT_VERSION, ROOT, config, load_items, read_predictions, run_dir

MODEL = "gpt-oss-120b"
EFFORTS = {"low": "off", "high": "on"}


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def main():
    for effort, mode in EFFORTS.items():
        out = ROOT / "output" / f"gpt-oss-{effort}"
        rows = []
        for dataset in config("datasets"):
            src = run_dir(dataset, MODEL, mode)
            if not (src / "predictions.jsonl").exists():
                rows.append(f"| {dataset} | not run | | | | | | | |")
                continue
            dst = out / dataset
            dst.mkdir(parents=True, exist_ok=True)
            latest = read_predictions(src)
            with (dst / "predictions.jsonl").open("w", encoding="utf-8") as f:
                for row in sorted(latest.values(), key=lambda r: int(r["id"].split("/")[1])):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (src / "run.json").exists():
                shutil.copy2(src / "run.json", dst / "run.json")
            s = score.summarize(src)
            (dst / "metrics.json").write_text(json.dumps(s, indent=2) + "\n")
            q, total = s["quality"]["all"], len(load_items(dataset))
            done = f"{s['messages']:,} / {total:,}" + ("" if s["messages"] == total else " (incomplete)")
            rows.append(f"| {dataset} | {done} | {fmt(q['accuracy'])} | {fmt(q['f1'])} | {fmt(q['macro_f1'])} | "
                        f"{fmt(q['roc_auc'])} | {fmt(s['failures']['rate'])} | {fmt(s['cost']['total_usd'], 2)} | "
                        f"{fmt(s['latency_ms']['p50'], 0)} |")
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.md").write_text("\n".join([
            f"# {MODEL}, reasoning effort {effort}", "",
            f"Prompt {PROMPT_VERSION} (each test set's own toxic question, config/datasets.json). Threshold 0.5. "
            "Quality is the `all` view: a failed row counts as non-toxic. Latency is Bedrock server time.", "",
            "| Test set | Messages | Accuracy | F1 | Macro-F1 | ROC-AUC | Failure rate | Cost $ | p50 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |", *rows, ""]))
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
