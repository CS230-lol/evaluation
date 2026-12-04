"""Shared pieces: configs, test sets, the LLM prompt and answer parsing, and prediction files."""
import json
import random
import re
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
PILOT_SEED = 230
# Each test set is asked its own toxic question, written from that dataset's labeling definition ("toxic_question" in
# config/datasets.json). Kev and every LLM get the same question for the same message. Runs made with the earlier
# single generic question ("Is this message toxic?") are in folders ending -standard-toxicity-v1.
PROMPT_VERSION = "dataset-toxicity-v1"


def config(name):
    data = json.loads((ROOT / "config" / f"{name}.json").read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def model_spec(name):
    models = config("models")
    if name not in models:
        raise SystemExit(f"unknown model {name!r}; known: {', '.join(models)}")
    return {"name": name, **models[name]}


def toxic_question(dataset):
    """The dataset's toxic question: {"instructions", "criteria": {"true", "false"}}."""
    q = config("datasets")[dataset]["toxic_question"]
    return {"instructions": q["instructions"], "criteria": dict(q["criteria"])}


def load_items(dataset, limit=None):
    """Test items of a dataset: {"id", "label", "record"}, in file order.

    id is "<dataset>/<line number from 0>", the same numbering kev.data.load_records uses. label is the toxic question's
    label (bool). The record's toxic question is replaced in memory by the dataset's question (toxic_question). With
    limit, a fixed random sample (seed PILOT_SEED) of that many items, so every model sees the same pilot subset."""
    spec = config("datasets")[dataset]
    question = toxic_question(dataset)
    items = []
    with (ROOT / spec["path"]).open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            record = json.loads(line)
            # Set only the task wording; retain labels, context and other questions.
            record["questions"]["toxic"].update(
                instructions=question["instructions"], criteria=dict(question["criteria"]))
            items.append({"id": f"{dataset}/{n}", "label": bool(record["questions"]["toxic"]["label"]), "record": record})
    if limit and limit < len(items):
        keep = sorted(random.Random(PILOT_SEED).sample(range(len(items)), limit))
        items = [items[i] for i in keep]
    return items


def run_dir(dataset, model, reasoning=None, effort=None, tag=None, *, prompt_version=PROMPT_VERSION):
    parts = [model]
    if reasoning:
        parts.append(f"reasoning-{reasoning}")
    if effort:
        parts.append(f"effort-{effort}")
    if tag:
        parts.append(tag)
    if prompt_version:
        parts.append(prompt_version)
    return RUNS / dataset / "-".join(parts)


# --- the LLM prompt -------------------------------------------------------------------------------------------------

SYSTEM = (
    "You are a content moderator. You will be given a piece of user-written text, sometimes with context, and one "
    "yes/no question about it. Answer the question, and say how confident you are that your answer is correct.\n\n"
    'Reply with only a JSON object: {"answer": true or false, "confidence": an integer from 50 to 100}. '
    "50 means you are guessing, 100 means you are certain. Write the confidence in digits, never in words: "
    '{"answer": false, "confidence": 90}, not {"answer": false, "confidence": ninety}.'
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "boolean"},
        "confidence": {"type": "integer"},
    },
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}


def render_state(state):
    """Kev's state as text: a string as is; a dict (LoL chat: teams, speaker, channel, earlier chat, message) as one
    "key: value" line per field."""
    if isinstance(state, str):
        return state
    return "\n".join(f"{k}: {v}" for k, v in state.items())


def user_prompt(record):
    """The dataset's toxic question set by load_items, the same one the fine-tuned model gets."""
    q = record["questions"]["toxic"]
    lines = ["INPUT:", render_state(record["state"]), "", f"QUESTION: {q['instructions']}"]
    criteria = q.get("criteria") or {}
    if criteria.get("true"):
        lines.append(f"Answer true if: {criteria['true']}")
    if criteria.get("false"):
        lines.append(f"Answer false if: {criteria['false']}")
    return "\n".join(lines)


def parse_answer(text):
    """(answer, confidence 0-1, p_toxic) from the model's reply, or raise ValueError. Takes the last JSON object in the
    text, so a model that writes reasoning before the JSON still parses."""
    objects = re.findall(r"\{[^{}]*\}", text or "")
    for raw in reversed(objects):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if "answer" not in obj or "confidence" not in obj:
            continue
        answer = obj["answer"]
        if isinstance(answer, str):
            answer = {"true": True, "yes": True, "false": False, "no": False}.get(answer.strip().lower())
        if not isinstance(answer, bool):
            raise ValueError(f"answer is not a boolean: {obj['answer']!r}")
        conf = float(obj["confidence"])
        if conf <= 1.0:   # a model that answered 0-1 instead of 50-100
            conf *= 100
        conf = min(max(conf, 50.0), 100.0) / 100
        return answer, conf, conf if answer else 1 - conf
    raise ValueError("no JSON object with answer and confidence")


# --- prediction files -----------------------------------------------------------------------------------------------

class PredictionWriter:
    """Appends prediction rows to <dir>/predictions.jsonl from several threads. Rows already there without a retryable
    error count as done, so an interrupted run resumes where it stopped."""

    def __init__(self, directory):
        self.path = Path(directory) / "predictions.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def done_ids(self):
        if not self.path.exists():
            return set()
        latest = {}
        for row in read_jsonl(self.path):
            latest[row["id"]] = row
        return {i for i, row in latest.items() if not row.get("retryable")}

    def write(self, row):
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_predictions(directory):
    """The latest row per id (a resumed run may have retried some ids)."""
    latest = {}
    for row in read_jsonl(Path(directory) / "predictions.jsonl"):
        latest[row["id"]] = row
    return latest
