"""Compare one fine-tuned Kev model with one LLM (reasoning off or on) on the fine-tuned model's own test set.

    python compare.py --finetuned kev-4b-gametox --llm sonnet-5.5 --reasoning off --limit 50     # pilot
    python compare.py --finetuned kev-4b-gametox --llm gpt-6.2-sol --reasoning on --max_cost 60  # full test set

1. dataset = the fine-tuned model's dataset (config/models.json).
2. LLM predictions: runs run.py for the LLM unless they are complete (--run none skips this).
3. Kev predictions: read from runs/<dataset>/<finetuned>/. They need a GPU, so by default they are not run here: run
   `python run.py --model <finetuned>` on the GPU box and copy the run directory back (or pass --run both on that box).
   A full Kev run pairs with any LLM pilot: the comparison uses the messages both runs answered.
4. Scores both runs and the paired bootstrap (score.py), writes runs/<dataset>/comparisons/<kev>__vs__<llm>.json,
   prints a summary table and rebuilds reports/<dataset>.md (report.py)."""
import argparse
import json
import sys

import report
import run
import score
from common import RUNS, config, model_spec, run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--finetuned", required=True, help="a kev model in config/models.json")
    ap.add_argument("--llm", required=True, help="an LLM in config/models.json (e.g. sonnet-5.5, gpt-6.2-sol)")
    ap.add_argument("--reasoning", choices=["off", "on"], required=True)
    ap.add_argument("--effort", help="override the LLM's effort")
    ap.add_argument("--limit", type=int, help="pilot: a fixed random sample of this many messages")
    ap.add_argument("--run", choices=["llm", "both", "none"], default="llm", help="which sides to run before scoring")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max_cost", type=float, default=5.0, help="USD cap for the LLM run")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()

    ft = model_spec(a.finetuned)
    if ft["kind"] != "kev":
        raise SystemExit(f"--finetuned must be a Kev model, not {ft['kind']}")
    if model_spec(a.llm)["kind"] == "kev":
        raise SystemExit("--llm must be an LLM")
    dataset = ft["dataset"]

    common = ["--dataset", dataset] + (["--limit", str(a.limit)] if a.limit else [])
    if a.run == "both":
        run.main(["--model", a.finetuned] + common)
    llm_args = ["--model", a.llm, "--reasoning", a.reasoning, "--concurrency", str(a.concurrency),
                "--max_cost", str(a.max_cost)] + common + (["--effort", a.effort] if a.effort else [])
    llm_dir = run.main(llm_args) if a.run != "none" else run_dir(dataset, a.llm, a.reasoning, a.effort,
                                                                  f"n{a.limit}" if a.limit else None)

    # the Kev side: the full run if there is one, else a pilot of the same size; a toxic-only run (one question, like
    # the LLM) is preferred over one that answers every question in the record
    tags = ["toxic-only", None] + ([f"n{a.limit}-toxic-only", f"n{a.limit}"] if a.limit else [])
    kev_dirs = [run_dir(dataset, a.finetuned, tag=t) for t in tags]
    kev_dir = next((d for d in kev_dirs if (d / "predictions.jsonl").exists()), kev_dirs[0])
    if not (kev_dir / "predictions.jsonl").exists():
        raise SystemExit(f"no Kev predictions in {kev_dir}. On the GPU box run:\n"
                         f"  python run.py --model {a.finetuned} --toxic_only" + (f" --limit {a.limit}" if a.limit else "") +
                         f"\nthen copy {kev_dir.relative_to(RUNS.parent)} back here.")
    if not (llm_dir / "predictions.jsonl").exists():
        raise SystemExit(f"no LLM predictions in {llm_dir}")

    result = {"finetuned": a.finetuned, "llm": a.llm, "reasoning": a.reasoning, "dataset": dataset,
              "kev": score.summarize(kev_dir), "llm_run": score.summarize(llm_dir),
              "paired": score.paired(kev_dir, llm_dir, a.bootstrap)}
    labelers = config("datasets")[dataset].get("labelers", [])
    if a.llm in labelers:
        result["warning"] = f"{a.llm} helped label {dataset}: " + config("datasets")[dataset].get("labeler_note", "")
    out = RUNS / dataset / "comparisons" / f"{kev_dir.name}__vs__{llm_dir.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")

    print(report.comparison_table(result))
    if result.get("warning"):
        print(f"\nwarning: {result['warning']}", file=sys.stderr)
    print(f"\nwrote {out}")
    print(f"report: {report.build(dataset)}")


if __name__ == "__main__":
    main()
