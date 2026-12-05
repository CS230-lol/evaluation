"""An open-weights LLM served by vLLM's OpenAI-compatible server (kind "vllm" in config/models.json).

The model gets exactly what the Bedrock LLMs get (common.SYSTEM as the system message, common.user_prompt as the user
message, the test set's own toxic question) and its reply is parsed the same way (bedrock_backend.finish, so the same
error kinds and the same p_toxic: the self-reported confidence turned into a probability of toxic).

Reasoning modes are the keys of the entry's max_tokens ("off" only for a model with no thinking). Per mode, the entry
can set "sampling" (request fields; default greedy, temperature 0, so a rerun gives the same answers) and
"chat_template_kwargs" (e.g. Qwen3.5's enable_thinking). With thinking, vLLM's reasoning parser (vllm_args in the
entry) returns the thinking apart from the answer; a reply that still holds "<think>...</think>" is split here, and
only the text after the thinking is parsed for the answer.

The server is started by modal_vllm.py on the same GPU container (base_url, default http://127.0.0.1:8000/v1); this
module only sends HTTP requests (standard library, no extra package).

Also recorded, not used by score.py: p_toxic_logprob, the probability of true among true/false at the answer token (the
first true/false token after the last token containing "answer", so not one inside the thinking), from the server's
top logprobs (None when the answer token is not found).

latency_ms is the wall time of the request on the container itself (no network), queueing in vLLM's batch included,
so at concurrency 64 it is not comparable with Bedrock's server time or Kev's forward pass: scripts/master_table.py
takes a vLLM model's p50 from a separate concurrency-1 run (modal_vllm.py --latency). cost_usd is the GPU's price for that time divided by the requests in flight (concurrency),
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
    """P(true) among true/false at the answer token (" true" / "false" after the last "answer" token), or None."""
    content = content or []
    marks = [i for i, tok in enumerate(content) if "answer" in tok.get("token", "").lower()]
    for tok in content[marks[-1] + 1:] if marks else []:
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
        modes = sorted(spec["max_tokens"])
        if reasoning not in modes:
            raise SystemExit(f"{spec.get('name', spec['model_id'])}: --reasoning {reasoning} not configured; use one of {modes}")
        self.spec, self.reasoning, self.concurrency = spec, reasoning, concurrency
        self.base_url = (base_url or spec.get("base_url") or "http://127.0.0.1:8000/v1").rstrip("/")
        self.max_tokens = spec["max_tokens"][reasoning]
        self.sampling = dict(spec.get("sampling", {}).get(reasoning, {"temperature": 0}))
        self.template_kwargs = spec.get("chat_template_kwargs", {}).get(reasoning)
        self.usd_per_second = spec["gpu_usd_per_hour"] / 3600
        self.failures, self.lock = 0, threading.Lock()
        self.describe = {"api": "vllm (OpenAI-compatible chat completions)", "model_id": spec["model_id"],
                         "hf_repo": spec["hf_repo"], "hf_revision": spec["hf_revision"], "gpu": spec.get("gpu"),
                         "max_tokens": self.max_tokens, **self.sampling, "concurrency": concurrency,
                         **({"chat_template_kwargs": self.template_kwargs} if self.template_kwargs else {})}

    def request(self, item):
        body = {"model": self.spec["model_id"], "max_tokens": self.max_tokens, **self.sampling,
                "logprobs": True, "top_logprobs": 5,
                **({"chat_template_kwargs": self.template_kwargs} if self.template_kwargs else {}),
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
        message = choice["message"]
        text = message.get("content") or ""
        thinking = message.get("reasoning_content") or message.get("reasoning") or ""
        if "</think>" in text:   # no reasoning parser: the thinking is in the content
            head, _, text = text.rpartition("</think>")
            thinking = thinking or head.replace("<think>", "", 1).strip()
        stop = "max_tokens" if choice.get("finish_reason") == "length" else choice.get("finish_reason")
        u = resp.get("usage") or {}
        return {
            **finish(text, stop, False),
            "p_method": "self_reported", "raw_output": text, "reasoning_text": thinking or None,
            "p_toxic_logprob": p_true_from_logprobs((choice.get("logprobs") or {}).get("content")),
            "stop_reason": choice.get("finish_reason"),
            "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
            "reasoning_tokens": None,
            "latency_ms": latency_ms,
            "cost_usd": latency_ms / 1000 * self.usd_per_second / self.concurrency,
        }
