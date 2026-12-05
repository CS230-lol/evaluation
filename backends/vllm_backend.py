"""An open-weights LLM served by vLLM's OpenAI-compatible server (kind "vllm" in config/models.json).

The model gets exactly what the Bedrock LLMs get (common.SYSTEM as the system message, common.user_prompt as the user
message, the test set's own toxic question) and its reply is parsed the same way (bedrock_backend.finish, so the same
error kinds and the same p_toxic: the self-reported confidence turned into a probability of toxic). Greedy decoding
(temperature 0), so a rerun gives the same answers.

The server is started by modal_vllm.py on the same GPU container (base_url, default http://127.0.0.1:8000/v1); this
module only sends HTTP requests (standard library, no extra package).

Also recorded, not used by score.py: p_toxic_logprob, the probability of true among true/false at the answer token,
from the server's top logprobs (None when the answer token is not found).

latency_ms is the wall time of the request on the container itself (no network), queueing in vLLM's batch included,
so at concurrency 64 it is not comparable with Bedrock's server time or Kev's forward pass: scripts/master_table.py
takes Llama's p50 from a separate concurrency-1 run (modal_vllm.py --latency). cost_usd is the GPU's price for that time divided by the requests in flight (concurrency),
an estimate of the GPU time each message used; the exact total is the run's wall time x gpu_usd_per_hour
(run.json sessions).

Row errors: as in bedrock_backend ("max_tokens", "parse_error" final). A refused connection (the server is gone), an HTTP
4xx other than 429 (the request is wrong), or MAX_CONSECUTIVE_FAILURES failed requests in a row raise ConfigError,
which stops run.py with a non-zero exit instead of writing an error row for every remaining message. Other failed
requests (timeouts, 429, 5xx) are retryable, so running run.py again retries them."""
import json
import math
import threading
import time
import urllib.error
import urllib.request

from backends.bedrock_backend import ConfigError, finish
from common import SYSTEM, user_prompt

ANSWER_TOKENS = {"true": True, "false": False}
MAX_CONSECUTIVE_FAILURES = 20


def p_true_from_logprobs(content):
    """P(true) among true/false at the first generated token that is the answer (" true" / "false"), or None."""
    for tok in content or []:
        if tok.get("token", "").strip().lower() not in ANSWER_TOKENS:
            continue
        mass = {True: 0.0, False: 0.0}
        for alt in tok.get("top_logprobs") or [tok]:
            key = ANSWER_TOKENS.get(alt.get("token", "").strip().lower())
            if key is not None:
                mass[key] += math.exp(alt["logprob"])
        total = mass[True] + mass[False]
        return mass[True] / total if total else None
    return None


class VllmBackend:
    def __init__(self, spec, reasoning, concurrency=32, base_url=None):
        if reasoning != "off":
            raise SystemExit(f"{spec.get('name', spec['model_id'])} has no reasoning mode: pass --reasoning off")
        self.spec, self.concurrency = spec, concurrency
        self.base_url = (base_url or spec.get("base_url") or "http://127.0.0.1:8000/v1").rstrip("/")
        self.max_tokens = spec["max_tokens"]["off"]
        self.usd_per_second = spec["gpu_usd_per_hour"] / 3600
        self.failures, self.lock = 0, threading.Lock()
        self.describe = {"api": "vllm (OpenAI-compatible chat completions)", "model_id": spec["model_id"],
                         "hf_repo": spec["hf_repo"], "hf_revision": spec["hf_revision"], "gpu": spec.get("gpu"),
                         "max_tokens": self.max_tokens, "temperature": 0, "concurrency": concurrency}

    def request(self, item):
        body = {"model": self.spec["model_id"], "temperature": 0, "max_tokens": self.max_tokens,
                "logprobs": True, "top_logprobs": 5,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": user_prompt(item["record"])}]}
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())

    def __call__(self, item):
        start = time.perf_counter()
        try:
            resp = self.request(item)
        except (urllib.error.URLError, OSError, ValueError) as e:
            detail = ""
            if isinstance(e, urllib.error.HTTPError):
                try:
                    detail = e.read().decode(errors="replace")[:300]
                except OSError:
                    pass
            message = f"{type(e).__name__}: {e} {detail}".strip()[:500]
            refused = isinstance(e, ConnectionRefusedError) or isinstance(getattr(e, "reason", None), ConnectionRefusedError)
            bad_request = isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429
            with self.lock:
                self.failures += 1
                too_many = self.failures >= MAX_CONSECUTIVE_FAILURES
            if refused or bad_request or too_many:
                raise ConfigError(f"{self.base_url}: {message}" + (f" ({self.failures} failures in a row)" if too_many else ""))
            return {"pred": None, "p_toxic": None, "error": message, "retryable": True,
                    "latency_ms": 1000 * (time.perf_counter() - start)}
        with self.lock:
            self.failures = 0
        latency_ms = 1000 * (time.perf_counter() - start)
        choice = resp["choices"][0]
        text = choice["message"].get("content") or ""
        stop = "max_tokens" if choice.get("finish_reason") == "length" else choice.get("finish_reason")
        u = resp.get("usage") or {}
        return {
            **finish(text, stop, False),
            "p_method": "self_reported", "raw_output": text, "reasoning_text": None,
            "p_toxic_logprob": p_true_from_logprobs((choice.get("logprobs") or {}).get("content")),
            "stop_reason": choice.get("finish_reason"),
            "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
            "reasoning_tokens": None,
            "latency_ms": latency_ms,
            "cost_usd": latency_ms / 1000 * self.usd_per_second / self.concurrency,
        }
