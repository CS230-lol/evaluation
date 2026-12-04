"""A fine-tuned Kev checkpoint on a local GPU. Needs the kev package (run from the kev repo's environment).

p_toxic is Kev's probability of "true" for the toxic question, at the temperature stored in the checkpoint (calibrated).
latency_ms is the wall time of one record (encoding plus the forward pass, one record at a time); cost is that time
at the instance's on-demand price. A record longer than Kev's context is skipped with error "context_overflow"
(68 CONDA messages with the test set's input; none with state_format reply_only; no message in the other test sets).

A model entry with "state_format": "reply_only" (config/models.json) is given each message alone instead of the test
set's input: see reply_only."""
import copy
import time

REPLY = "REPLY:\n"


def reply_only(state):
    """The message alone, in the format the CONDA models were trained on: "REPLY:\\n" + message, with no THREAD, teams,
    speaker, channel or earlier chat, and ' [SEPA] ' read as ' / ' as in the CONDA training data. Byte for byte the
    states of the kev-conda training-format eval sets: lol 2,729/2,729, conda 8,974/8,974, jigsaw 1,000/1,000."""
    if isinstance(state, dict):                 # lol: teams, speaker, channel, earlier chat, message
        message = state["message"]
    elif state.startswith("THREAD:\n"):         # conda, jigsaw: the earlier chat, then the reply
        _, sep, message = state.partition("\n\nREPLY:\n")
        if not sep:
            raise ValueError("a THREAD state without a REPLY part")
    elif state.startswith(REPLY):               # conda, jigsaw: a reply with no earlier chat
        message = state[len(REPLY):]
    else:                                       # gametox: the bare message
        message = state
    return REPLY + message.replace(" [SEPA] ", " / ")


STATE_FORMATS = {"reply_only": reply_only}   # "state_format" in config/models.json; absent = the test set's input


class KevBackend:
    concurrency = 1   # one GPU, one record at a time
    state_format = None   # a key of STATE_FORMATS, from the model entry; None = the test set's input as given

    def __init__(self, spec, device="cuda", dtype="fp32", toxic_only=False):
        import torch
        from kev.checkpoint import LoadOptions
        from kev.predictors import LocalPredictor

        self.state_format = spec.get("state_format")
        if self.state_format is not None and self.state_format not in STATE_FORMATS:
            raise ValueError(f"unknown state_format {self.state_format!r}: expected one of {sorted(STATE_FORMATS)}")
        opts = LoadOptions(dtype=None if dtype == "fp32" else torch.bfloat16)   # temperature None = the checkpoint's
        self.predictor = LocalPredictor(spec["checkpoint"], device, opts)
        self.usd_per_second = spec["gpu_usd_per_hour"] / 3600
        self.toxic_only = toxic_only
        self.describe = {"checkpoint": spec["checkpoint"], "device": device, "dtype": dtype, "gpu": spec.get("gpu"),
                         "temperature": self.predictor.temperature, "toxic_only": toxic_only}
        if self.state_format:
            self.describe["state_format"] = self.state_format

    def record(self, item):
        """A kev.data.load_records-style record: the questions in the file (all of them, as trained, unless toxic_only),
        each with a src, plus _meta. With a state_format, the state is rewritten by it (the questions are not)."""
        r = copy.deepcopy(item["record"])
        if self.state_format:
            r["state"] = STATE_FORMATS[self.state_format](r["state"])
        if self.toxic_only:
            r["questions"] = {"toxic": r["questions"]["toxic"]}
        for q in r["questions"].values():
            q.setdefault("src", f"custom_{q['type']}")
        r["_meta"] = {"source": "custom", "variant": "clean", "id": item["id"], "group_id": item["id"], "split": "custom"}
        return r

    def __call__(self, item):
        from kev.model import ContextOverflow

        record = self.record(item)
        start = time.perf_counter()
        try:
            out = self.predictor(record)
        except ContextOverflow as e:
            # The input is longer than Kev's context (max_state, 384 tokens). Kev cannot score it, so the message is
            # skipped: recorded as done (not retryable) and left out of every metric by score.py (SKIPPED_ERROR).
            return {"pred": None, "p_toxic": None, "error": f"context_overflow: {e}", "retryable": False,
                    "input_tokens": getattr(e, "state_tokens", None), "output_tokens": 0, "reasoning_tokens": 0,
                    "questions_answered": 0, "latency_ms": None, "forward_ms": None, "cost_usd": 0.0}
        wall_ms = 1000 * (time.perf_counter() - start)
        p = out["probabilities"]["toxic"]["true"]
        return {
            "pred": p >= 0.5, "p_toxic": p, "p_method": "head",
            "raw_output": {"probabilities": out["probabilities"]},
            "input_tokens": out.get("input_tokens"), "output_tokens": 0, "reasoning_tokens": 0,
            "questions_answered": len(record["questions"]),
            "latency_ms": wall_ms, "forward_ms": out["latency_ms"],
            "cost_usd": wall_ms / 1000 * self.usd_per_second,
        }
