"""Offline tests of backends/vllm_backend.py against a fake OpenAI-compatible server (no GPU, no vllm package).

    python -m unittest test_vllm_backend"""
import json
import math
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from backends.bedrock_backend import ConfigError
from backends.vllm_backend import MAX_CONSECUTIVE_FAILURES, VllmBackend, p_true_from_logprobs
from common import SYSTEM, load_items, model_spec, run_dir, user_prompt


def tokens(*pairs):
    """Logprob content: [(token, {alt: p, ...}), ...]."""
    return [{"token": t, "logprob": math.log(alts[t]),
             "top_logprobs": [{"token": k, "logprob": math.log(v)} for k, v in alts.items()]} for t, alts in pairs]


class Fake(BaseHTTPRequestHandler):
    reply = {}
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        if Fake.reply.get("status"):
            self.send_response(Fake.reply["status"]); self.end_headers(); self.wfile.write(b"overloaded"); return
        out = {"choices": [{"message": {"content": Fake.reply["text"]}, "finish_reason": Fake.reply.get("finish", "stop"),
                            "logprobs": {"content": Fake.reply.get("logprobs")}}],
               "usage": {"prompt_tokens": 300, "completion_tokens": 12}}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class VllmBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.spec = model_spec("llama-3.1-8b-instruct")
        cls.backend = VllmBackend(cls.spec, "off", concurrency=4, base_url=f"http://127.0.0.1:{cls.server.server_port}/v1")
        cls.item = load_items("lol", 1)[0]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Fake.seen.clear()

    def test_same_prompt_as_bedrock_llms(self):
        Fake.reply = {"text": '{"answer": true, "confidence": 80}'}
        self.backend(self.item)
        body = Fake.seen[0]
        self.assertEqual(body["messages"], [{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": user_prompt(self.item["record"])}])
        self.assertEqual((body["temperature"], body["model"]), (0, "llama-3.1-8b-instruct"))

    def test_parsed_like_gpt_oss(self):
        Fake.reply = {"text": '{"answer": false, "confidence": 90}',
                      "logprobs": tokens(('{"', {'{"': 1.0}), ("answer", {"answer": 1.0}), ('":', {'":': 1.0}),
                                         (" false", {" false": 0.75, " true": 0.25}))}
        r = self.backend(self.item)
        self.assertEqual((r["pred"], r["error"], r["p_method"]), (False, None, "self_reported"))
        self.assertAlmostEqual(r["p_toxic"], 0.1)
        self.assertAlmostEqual(r["p_toxic_logprob"], 0.25)
        self.assertEqual((r["input_tokens"], r["output_tokens"]), (300, 12))
        self.assertNotIn("server_latency_ms", r)
        self.assertAlmostEqual(r["cost_usd"], r["latency_ms"] / 1000 * 1.95 / 3600 / 4)

    def test_errors(self):
        Fake.reply = {"text": '{"answer": true, "confi', "finish": "length"}
        self.assertEqual(self.backend(self.item)["error"], "max_tokens")
        Fake.reply = {"text": "I think it is toxic."}
        self.assertTrue(self.backend(self.item)["error"].startswith("parse_error"))
        Fake.reply = {"status": 503}
        r = self.backend(self.item)
        self.assertTrue(r["retryable"]); self.assertIn("HTTPError", r["error"])
        Fake.reply = {"status": 400}
        with self.assertRaises(ConfigError):
            self.backend(self.item)

    def test_dead_server_stops_the_run(self):
        dead = VllmBackend(self.spec, "off", base_url="http://127.0.0.1:9/v1")   # nothing listens on port 9
        with self.assertRaises(ConfigError):
            dead(self.item)

    def test_repeated_failures_stop_the_run(self):
        Fake.reply = {"status": 503}
        b = VllmBackend(self.spec, "off", base_url=self.backend.base_url)
        for _ in range(MAX_CONSECUTIVE_FAILURES - 1):
            self.assertTrue(b(self.item)["retryable"])
        with self.assertRaises(ConfigError):
            b(self.item)

    def test_logprob_helper(self):
        self.assertIsNone(p_true_from_logprobs(None))
        self.assertIsNone(p_true_from_logprobs(tokens(("{", {"{": 1.0}))))
        self.assertAlmostEqual(p_true_from_logprobs(tokens(("answer", {"answer": 1.0}),
                                                           ("true", {"true": 0.6, "false": 0.2, "maybe": 0.2}))), 0.75)
        # a true/false inside the thinking, before the answer, is not the answer token
        self.assertAlmostEqual(p_true_from_logprobs(tokens((" false", {" false": 0.9, " true": 0.1}),
                                                           ("answer", {"answer": 1.0}), ('":', {'":': 1.0}),
                                                           (" true", {" true": 0.8, " false": 0.2}))), 0.8)

    def test_no_reasoning_mode(self):
        with self.assertRaises(SystemExit):
            VllmBackend(self.spec, "on")

    def test_llama_request_unchanged(self):
        """The Llama runs' request body: greedy, no chat_template_kwargs."""
        Fake.reply = {"text": '{"answer": true, "confidence": 80}'}
        self.backend(self.item)
        self.assertEqual(sorted(Fake.seen[0]), ["logprobs", "max_tokens", "messages", "model", "temperature", "top_logprobs"])
        self.assertEqual((Fake.seen[0]["temperature"], Fake.seen[0]["max_tokens"]), (0, 512))

    def test_qwen_thinking_modes(self):
        qwen = model_spec("qwen3.5-4b")
        url = self.backend.base_url
        Fake.reply = {"text": '{"answer": true, "confidence": 70}'}
        VllmBackend(qwen, "off", base_url=url)(self.item)
        off = Fake.seen[-1]
        self.assertEqual((off["chat_template_kwargs"], off["temperature"], off["max_tokens"]),
                         ({"enable_thinking": False}, 0, 512))
        # thinking on, no reasoning parser: a decoy JSON object inside <think> must not be taken as the answer
        Fake.reply = {"text": '<think>\nmaybe {"answer": false, "confidence": 99}\n</think>\n\n{"answer": true, "confidence": 70}'}
        r = VllmBackend(qwen, "on", base_url=url)(self.item)
        on = Fake.seen[-1]
        self.assertEqual((on["chat_template_kwargs"], on["temperature"], on["top_p"], on["top_k"], on["seed"], on["max_tokens"]),
                         ({"enable_thinking": True}, 0.6, 0.95, 20, 230, 16000))
        self.assertEqual((r["pred"], r["raw_output"].strip()), (True, '{"answer": true, "confidence": 70}'))
        self.assertIn("maybe", r["reasoning_text"])

    def test_run_folder(self):
        self.assertEqual(run_dir("lol", "llama-3.1-8b-instruct", "off").name,
                         "llama-3.1-8b-instruct-reasoning-off-dataset-toxicity-v1")


if __name__ == "__main__":
    unittest.main()
