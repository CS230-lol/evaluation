"""CONDA (Dota 2 chat) -> data/conda/test.jsonl, the binary toxic test set of this pipeline.

    python prepare_conda.py            # reads ../CONDA/data, writes data/conda/test.jsonl

Test set: CONDA_valid.csv, the labelled split the CONDA reproduction used as its test set (CONDA_test.csv has no
labels). Label: toxic = intent E (explicit) or I (implicit); not toxic = A (action) or O (other).
Input: the utterance, with the earlier utterances of the same conversation (all three CSVs, ordered by chatTime; text
only, no labels) as context, in the THREAD / REPLY format and 1,400-character budget of kev-tuning/to_kev.py, the same
input the earlier zero-shot CONDA evaluation used. The toxic question written here uses CONDA's own definitions;
common.load_items replaces it at run time with the CONDA question in config/datasets.json."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "kev-tuning"))
from to_kev import render   # noqa: E402  (the THREAD / REPLY format Kev was tuned on)

SRC = ROOT.parent / "CONDA" / "data"
OUT = ROOT / "data" / "conda" / "test.jsonl"
TOXIC = {"E": True, "I": True, "A": False, "O": False}
QUESTION = {
    "type": "noul",
    "instructions": "Is the REPLY in this Dota 2 in-game chat toxic?",
    "criteria": {
        "true": "Explicit or implicit toxicity: toxic words, or insults and humiliation that are clear from the text or "
                "conversation (sarcasm, mocking), aimed at others",
        "false": "Not toxic: in-game actions (report, pause, commend), or other talk, including curses, self-deprecation "
                 "or emotion not aimed at others",
    },
}


def clean(text):
    return (text or "").replace(" [SEPA] ", " / ")


def main():
    rows = {s: list(csv.DictReader((SRC / f"CONDA_{s}.csv").open(encoding="utf-8"))) for s in ("train", "valid", "test")}
    conversations = defaultdict(list)
    for split, rs in rows.items():
        for r in rs:
            conversations[r["conversationId"]].append((int(r["chatTime"]), int(r["Id"]), split, r))
    for v in conversations.values():
        v.sort(key=lambda x: x[:3])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = toxic = with_context = 0
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows["valid"]:
            history = conversations[r["conversationId"]]
            here = next(i for i, x in enumerate(history) if x[3] is r)
            context = [{"text": clean(x[3]["utterance"])} for x in history[:here]]
            label = TOXIC[r["intentClass"]]
            record = {"state": render(context, clean(r["utterance"])),
                      "questions": {"toxic": {**QUESTION, "label": label}},
                      "source": {"dataset": "CONDA", "split": "valid", "Id": r["Id"], "intentClass": r["intentClass"]}}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1; toxic += label; with_context += bool(context)
    print(f"{n} messages ({toxic} toxic, {with_context} with earlier chat) -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
