"""Offline regression checks for expired AWS request signatures."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError

import common
import run
from backends.bedrock_backend import ConfigError, ConverseBackend


class BedrockRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.backend = ConverseBackend.__new__(ConverseBackend)
        self.backend.spec = common.model_spec('gpt-oss-120b')
        self.backend.max_tokens = 4000
        self.backend.fields = {'additionalModelRequestFields': {'reasoning_effort': 'low'}}
        self.backend.client = Mock()
        self.item = {'record': {'state': 'test message', 'questions': {'toxic': common.toxic_question('gametox')}}}
        self.response = {
            'output': {'message': {'content': [{'text': '{"answer": false, "confidence": 90}'}]}},
            'stopReason': 'end_turn', 'usage': {'inputTokens': 10, 'outputTokens': 15},
            'metrics': {'latencyMs': 20},
        }

    def error(self, code='InvalidSignatureException', message='Signature expired: old timestamp'):
        return ClientError({'Error': {'Code': code, 'Message': message}}, 'Converse')

    def test_expired_signature_reissues_request_and_retains_prediction(self):
        self.backend.client.converse.side_effect = [self.error(), self.response]
        result = self.backend(self.item)
        self.assertIsNone(result['error'])
        self.assertFalse(result['pred'])
        self.assertEqual(result['signature_retries'], 1)
        self.assertEqual(self.backend.client.converse.call_count, 2)
        for call in self.backend.client.converse.call_args_list:
            self.assertEqual(call.kwargs['additionalModelRequestFields']['reasoning_effort'], 'low')

    def test_signature_retries_are_bounded_and_row_remains_resumable(self):
        self.backend.client.converse.side_effect = self.error()
        result = self.backend(self.item)
        self.assertTrue(result['retryable'])
        self.assertEqual(result['signature_retries'], 2)
        self.assertEqual(self.backend.client.converse.call_count, 3)

    def test_other_signature_errors_still_fail_without_retry(self):
        self.backend.client.converse.side_effect = self.error(message='Signature mismatch')
        with self.assertRaises(ConfigError):
            self.backend(self.item)
        self.assertEqual(self.backend.client.converse.call_count, 1)

    def test_expired_credentials_still_fail_without_retry(self):
        self.backend.client.converse.side_effect = self.error('ExpiredTokenException', 'Session expired')
        with self.assertRaises(ConfigError):
            self.backend(self.item)
        self.assertEqual(self.backend.client.converse.call_count, 1)

    def test_failed_run_records_reason_for_stopping(self):
        backend = Mock()
        backend.concurrency = 1
        backend.describe = {'api': 'offline-test'}
        backend.side_effect = ConfigError('invalid test configuration')
        with tempfile.TemporaryDirectory() as directory, patch.object(common, 'RUNS', Path(directory)), \
                patch.object(run, 'backend_for', return_value=backend), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ConfigError):
                run.main(['--model', 'gpt-oss-120b', '--dataset', 'gametox',
                          '--reasoning', 'off', '--limit', '1'])
            metadata = list(Path(directory).rglob('run.json'))
            self.assertEqual(len(metadata), 1)
            session = json.loads(metadata[0].read_text())['sessions'][-1]
            self.assertIn('failed: ConfigError', session['stopped'])


if __name__ == '__main__':
    unittest.main()
