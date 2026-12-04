"""Offline checks for state_format "reply_only": the kev-*-conda-reply-only entries get each message alone."""
import unittest

import common
from backends.kev_backend import REPLY, KevBackend, reply_only

SEP = "\n\nREPLY:\n"


class ReplyOnlyTests(unittest.TestCase):
    def test_reply_only_keeps_only_the_message(self):
        seen = set()
        for dataset in common.config("datasets"):
            for item in common.load_items(dataset):
                state = item["record"]["state"]
                out = reply_only(state)
                self.assertTrue(out.startswith(REPLY))
                if isinstance(state, dict):
                    seen.add("dict")
                    self.assertEqual(out, REPLY + state["message"].replace(" [SEPA] ", " / "))
                elif state.startswith("THREAD:\n"):
                    seen.add("thread")
                    self.assertIn(SEP, state)
                    self.assertEqual(out, REPLY + state.split(SEP, 1)[1].replace(" [SEPA] ", " / "))
                    self.assertLess(len(out), len(state))
                elif state.startswith(REPLY):
                    seen.add("reply")
                    self.assertEqual(out, state.replace(" [SEPA] ", " / "))
                else:
                    seen.add("bare")
                    self.assertEqual(out, REPLY + state)
        self.assertEqual(seen, {"dict", "thread", "reply", "bare"})

    def test_reply_only_entries_reuse_the_conda_checkpoints(self):
        models = common.config("models")
        for name in ("kev-4b-conda", "kev-0.8b-conda"):
            entry = models[f"{name}-reply-only"]
            self.assertEqual(entry["state_format"], "reply_only")
            self.assertEqual({k: v for k, v in entry.items() if k != "state_format"}, models[name])
        for name, entry in models.items():
            if entry.get("state_format"):
                self.assertTrue(name.endswith("-reply-only"), name)

    def test_backend_rewrites_only_the_state_and_only_when_asked(self):
        for dataset in common.config("datasets"):
            item = common.load_items(dataset, 1)[0]
            plain = KevBackend.__new__(KevBackend)
            plain.toxic_only = True
            reply = KevBackend.__new__(KevBackend)
            reply.toxic_only, reply.state_format = True, "reply_only"
            a, b = plain.record(item), reply.record(item)
            self.assertEqual(a["state"], item["record"]["state"])
            self.assertEqual(b["state"], reply_only(item["record"]["state"]))
            self.assertEqual(a["questions"], b["questions"])
            self.assertEqual(b["questions"]["toxic"]["instructions"], common.toxic_question(dataset)["instructions"])
            self.assertEqual(item["record"]["state"], common.load_items(dataset, 1)[0]["record"]["state"])

    def test_reply_only_runs_get_their_own_directories(self):
        for dataset in common.config("datasets"):
            for name in ("kev-4b-conda", "kev-0.8b-conda"):
                self.assertNotEqual(common.run_dir(dataset, f"{name}-reply-only", tag="toxic-only"),
                                    common.run_dir(dataset, name, tag="toxic-only"))


if __name__ == "__main__":
    unittest.main()
