"""LLMs on Amazon Bedrock, with reasoning off or on.

ClaudeBackend   Claude through the Messages API (anthropic SDK): AnthropicBedrock (InvokeModel on bedrock-runtime, a
                us.* inference profile) by default, or AnthropicBedrockMantle with "api": "mantle". Structured output
                (output_config.format) makes the reply a JSON object; reasoning is set by `thinking` and effort.
ConverseBackend any Bedrock model through the Converse API (boto3); the reply is parsed from text. Reasoning is set by
                additionalModelRequestFields from config/models.json.

Both use the AWS credential chain (aws login, AWS_PROFILE) and set the output token limit on every call. p_toxic is
the model's self-reported confidence turned into a probability of toxic: confidence if it answered toxic, else
1 - confidence. latency_ms is the wall time of the request; cost_usd is from the token counts Bedrock returns.

Row errors: "refusal", "max_tokens" and "parse_error" are final (a retry would see the same thing); throttling and
server errors after the SDK's own retries are marked retryable, so running run.py again retries them. A request the
API rejects as invalid raises ConfigError, which stops the run: the config, not the row, is wrong."""
import time

from common import ANSWER_SCHEMA, SYSTEM, parse_answer, user_prompt


class ConfigError(RuntimeError):
    pass


def cost(spec, input_tokens, output_tokens):
    price = spec["usd_per_mtok"]
    return (input_tokens or 0) * price["input"] / 1e6 + (output_tokens or 0) * price["output"] / 1e6


def finish(text, stop_reason, refused):
    """pred / p_toxic / error fields from the reply text."""
    if refused:
        return {"pred": None, "p_toxic": None, "error": "refusal", "retryable": False}
    if stop_reason == "max_tokens":
        return {"pred": None, "p_toxic": None, "error": "max_tokens", "retryable": False}
    try:
        answer, confidence, p = parse_answer(text)
    except ValueError as e:
        return {"pred": None, "p_toxic": None, "error": f"parse_error: {e}", "retryable": False}
    return {"pred": answer, "p_toxic": p, "confidence": confidence, "error": None, "retryable": False}


class ClaudeBackend:
    def __init__(self, spec, reasoning, effort=None, region="us-east-2", concurrency=8):
        import anthropic

        self.anthropic = anthropic
        api = spec.get("api", "invoke")
        client = anthropic.AnthropicBedrockMantle if api == "mantle" else anthropic.AnthropicBedrock
        self.client = client(aws_region=region, max_retries=8, timeout=900)
        self.spec, self.reasoning, self.concurrency = spec, reasoning, concurrency
        self.effort = effort or spec["effort"][reasoning]
        self.max_tokens = spec["max_tokens"][reasoning]
        self.fields = spec["reasoning"][reasoning]
        self.describe = {"api": f"messages ({api})", "model_id": spec["model_id"], "region": region,
                         "effort": self.effort, "max_tokens": self.max_tokens, **self.fields}

    def __call__(self, item):
        a = self.anthropic
        start = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=self.spec["model_id"], max_tokens=self.max_tokens, system=SYSTEM,
                messages=[{"role": "user", "content": user_prompt(item["record"])}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
                **self.fields)
        except (a.BadRequestError, a.NotFoundError, a.PermissionDeniedError) as e:
            raise ConfigError(f"{self.spec['model_id']}: {e}") from e
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APITimeoutError) as e:
            return {"pred": None, "p_toxic": None, "error": f"{type(e).__name__}: {e}", "retryable": True,
                    "latency_ms": 1000 * (time.perf_counter() - start)}
        latency_ms = 1000 * (time.perf_counter() - start)
        text = "".join(b.text for b in resp.content if b.type == "text")
        thinking = "".join(getattr(b, "thinking", "") or "" for b in resp.content if b.type == "thinking")
        u = resp.usage
        return {
            **finish(text, resp.stop_reason, resp.stop_reason == "refusal"),
            "p_method": "self_reported", "raw_output": text, "reasoning_text": thinking or None,
            "stop_reason": resp.stop_reason,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "reasoning_tokens": None,   # the Messages API counts thinking inside output_tokens
            "latency_ms": latency_ms, "cost_usd": cost(self.spec, u.input_tokens, u.output_tokens),
        }


class ConverseBackend:
    # InvalidSignatureException: a signed request sent more than 5 minutes late (e.g. the laptop slept); a later
    # attempt signs it again.
    RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "InternalServerException",
                 "ModelTimeoutException", "ModelNotReadyException", "ServiceQuotaExceededException",
                 "InvalidSignatureException"}

    def __init__(self, spec, reasoning, effort=None, region="us-east-2", concurrency=8):
        import boto3
        from botocore.config import Config

        self.client = boto3.client("bedrock-runtime", region_name=region, config=Config(
            retries={"max_attempts": 10, "mode": "adaptive"}, read_timeout=900, max_pool_connections=concurrency + 4))
        self.spec, self.reasoning, self.concurrency = spec, reasoning, concurrency
        self.max_tokens = spec["max_tokens"][reasoning]
        self.fields = dict(spec["reasoning"][reasoning])
        if effort:   # --effort overrides the reasoning effort in the config
            extra = dict(self.fields.get("additionalModelRequestFields", {}))
            extra["reasoning_effort"] = effort
            self.fields["additionalModelRequestFields"] = extra
        self.describe = {"api": "converse (bedrock-runtime)", "model_id": spec["model_id"], "region": region,
                         "max_tokens": self.max_tokens, **self.fields}

    def __call__(self, item):
        from botocore.exceptions import ClientError

        start = time.perf_counter()
        for signature_retries in range(3):
            try:
                # Each SDK call signs a fresh request. A delayed request's signature
                # can expire even while the underlying AWS session remains valid.
                resp = self.client.converse(
                    modelId=self.spec["model_id"], system=[{"text": SYSTEM}],
                    messages=[{"role": "user", "content": [{"text": user_prompt(item["record"])}]}],
                    inferenceConfig={"maxTokens": self.max_tokens}, **self.fields)
                break
            except ClientError as e:
                error = e.response.get("Error", {})
                code = error.get("Code", "")
                expired_signature = (code == "InvalidSignatureException" and
                                     "Signature expired:" in error.get("Message", ""))
                if expired_signature and signature_retries < 2:
                    continue
                if code in self.RETRYABLE or expired_signature:
                    return {"pred": None, "p_toxic": None, "error": f"{code}: {e}", "retryable": True,
                            "signature_retries": signature_retries,
                            "latency_ms": 1000 * (time.perf_counter() - start)}
                raise ConfigError(f"{self.spec['model_id']}: {code}: {e}") from e
        latency_ms = 1000 * (time.perf_counter() - start)
        content = resp["output"]["message"]["content"]
        text = "".join(c.get("text", "") for c in content)
        reasoning = "".join(c["reasoningContent"].get("reasoningText", {}).get("text", "")
                            for c in content if "reasoningContent" in c)
        stop = resp.get("stopReason")
        u = resp.get("usage", {})
        return {
            **finish(text, stop, stop in ("guardrail_intervened", "content_filtered")),
            "p_method": "self_reported", "raw_output": text, "reasoning_text": reasoning or None,
            "signature_retries": signature_retries,
            "stop_reason": stop,
            "input_tokens": u.get("inputTokens"), "output_tokens": u.get("outputTokens"),
            "reasoning_tokens": None,   # Converse reports one output count, reasoning included
            "latency_ms": latency_ms, "server_latency_ms": resp.get("metrics", {}).get("latencyMs"),
            "cost_usd": cost(self.spec, u.get("inputTokens"), u.get("outputTokens")),
        }
