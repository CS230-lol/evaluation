"""Offline checks for the dataset-specific toxic questions, paired samples and run isolation."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import common
import report
import run
import score
from backends.kev_backend import KevBackend


class DatasetQuestionTests(unittest.TestCase):
    def test_all_datasets_preserve_inputs_labels_and_other_questions(self):
        for dataset, spec in common.config('datasets').items():
            originals = common.read_jsonl(common.ROOT / spec['path'])
            items = common.load_items(dataset)
            self.assertEqual(len(originals), len(items))
            for index, (original, item) in enumerate(zip(originals, items)):
                expected = json.loads(json.dumps(original))
                expected['questions']['toxic'].update(common.toxic_question(dataset))
                self.assertEqual(item['record'], expected)
                self.assertEqual(item['label'], bool(original['questions']['toxic']['label']))
                self.assertEqual(item['id'], f'{dataset}/{index}')
            # Normalization happens in memory; source dataset prompts remain untouched.
            self.assertEqual(common.read_jsonl(common.ROOT / spec['path']), originals)

    def test_kev_and_llm_receive_identical_question_and_criteria(self):
        backend = KevBackend.__new__(KevBackend)
        backend.toxic_only = False
        for dataset in common.config('datasets'):
            item = common.load_items(dataset, 1)[0]
            kev_record = backend.record(item)
            q = kev_record['questions']['toxic']
            prompt = common.user_prompt(item['record'])
            expected = common.toxic_question(dataset)
            self.assertEqual(q['instructions'], expected['instructions'])
            self.assertEqual(q['criteria'], expected['criteria'])
            self.assertIn(f"QUESTION: {q['instructions']}", prompt)
            for answer, criteria in q['criteria'].items():
                self.assertIn(f'Answer {answer} if: {criteria}', prompt)
            self.assertEqual(kev_record['state'], item['record']['state'])
            self.assertEqual([x['id'] for x in common.load_items(dataset, 50)],
                             [x['id'] for x in common.load_items(dataset, 50)])

    def test_modes_resume_independently_without_reusing_legacy_predictions(self):
        class FakeBackend:
            concurrency = 1
            describe = {'api': 'offline-test'}

            def __init__(self):
                self.calls = []

            def __call__(self, item):
                self.calls.append(item['id'])
                return {'pred': False, 'p_toxic': .1, 'p_method': 'offline-test',
                        'error': None, 'cost_usd': 0, 'latency_ms': 1}

        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as directory, patch.object(common, 'RUNS', Path(directory)), \
                patch.object(run, 'backend_for', return_value=backend), contextlib.redirect_stdout(io.StringIO()):
            legacy = common.run_dir('gametox', 'gpt-oss-120b', 'off', tag='n3', prompt_version=None)
            common.PredictionWriter(legacy).write({'id': 'gametox/0'})
            paths = []
            for mode in ('off', 'on'):
                args = ['--model', 'gpt-oss-120b', '--dataset', 'gametox', '--reasoning', mode, '--limit', '3']
                path = run.main(args)
                paths.append(path)
                count = len(backend.calls)
                run.main(args)
                self.assertEqual(len(backend.calls), count)
                meta = json.loads((path / 'run.json').read_text())
                self.assertEqual(meta['prompt_version'], common.PROMPT_VERSION)
                self.assertEqual(meta['prompt']['instructions'], common.toxic_question('gametox')['instructions'])
                self.assertEqual(len(common.read_jsonl(path / 'predictions.jsonl')), 3)
            self.assertEqual(len(backend.calls), 6)
            self.assertNotEqual(paths[0], paths[1])
            self.assertNotEqual(paths[0], legacy)
            self.assertEqual(set(common.read_predictions(paths[0])), set(common.read_predictions(paths[1])))
            self.assertEqual(score.paired(*paths, resamples=2)['shared_messages'], 3)
            with self.assertRaisesRegex(SystemExit, 'different prompt versions'):
                score.paired(paths[0], legacy, resamples=2)

    def test_every_dataset_has_its_own_question(self):
        datasets = common.config('datasets')
        questions = {d: common.toxic_question(d) for d in datasets}
        for d, q in questions.items():
            self.assertTrue(q['instructions'].strip())
            self.assertTrue(q['criteria']['true'].strip() and q['criteria']['false'].strip())
        self.assertEqual(len({q['instructions'] for q in questions.values()}), len(datasets))
        self.assertIn('World of Tanks', questions['gametox']['instructions'])
        self.assertIn('League of Legends', questions['lol']['instructions'])
        self.assertIn('Dota 2', questions['conda']['instructions'])
        self.assertIn('leave the discussion', questions['jigsaw']['instructions'])

    def test_reports_name_gpt_oss_effective_effort(self):
        spec = common.model_spec('gpt-oss-120b')
        for mode, effort in [('off', 'low'), ('on', 'high')]:
            self.assertEqual(spec['reasoning'][mode]['additionalModelRequestFields']['reasoning_effort'], effort)
            label = report.label({'model': 'gpt-oss-120b', 'reasoning': mode,
                                  'reasoning_effort': effort, 'prompt_version': common.PROMPT_VERSION})
            self.assertIn(f'reasoning effort {effort}', label)
            self.assertIn(common.PROMPT_VERSION, label)


if __name__ == '__main__':
    unittest.main()
