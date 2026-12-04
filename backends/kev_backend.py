"""A fine-tuned Kev checkpoint on a local GPU. Needs the kev package (run from the kev repo's environment).

p_toxic is Kev's probability of "true" for the toxic question, at the temperature stored in the checkpoint (calibrated).
latency_ms is the wall time of one record (encoding plus the forward pass, one record at a time); cost is that time
at the instance's on-demand price. A record longer than Kev's context is skipped with error "context_overflow"
(68 CONDA messages; no message in the other test sets)."""
import copy
import time


class KevBackend:
    concurrency = 1   # one GPU, one record at a time

    def __init__(self, spec, device="cuda", dtype="fp32", toxic_only=False):
        import torch
        from kev.checkpoint import LoadOptions
        from kev.predictors import LocalPredictor

        opts = LoadOptions(dtype=None if dtype == "fp32" else torch.bfloat16)   # temperature None = the checkpoint's
        self.predictor = LocalPredictor(spec["checkpoint"], device, opts)
        self.usd_per_second = spec["gpu_usd_per_hour"] / 3600
        self.toxic_only = toxic_only
        self.describe = {"checkpoint": spec["checkpoint"], "device": device, "dtype": dtype, "gpu": spec.get("gpu"),
                         "temperature": self.predictor.temperature, "toxic_only": toxic_only}

    def record(self, item):
        """A kev.data.load_records-style record: the questions in the file (all of them, as trained, unless toxic_only),
        each with a src, plus _meta."""
        r = copy.deepcopy(item["record"])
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
