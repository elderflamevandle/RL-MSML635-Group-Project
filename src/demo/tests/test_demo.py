"""Fast checks of the portable assets and actual HTTP handler without inference."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server
from assets import load_catalog, verify_assets
from demo_support import LocalComparison, model_labels, passages_from_text


class DemoTests(unittest.TestCase):
    def handler(self, path, data=None, token=None):
        handler = object.__new__(server.Handler)
        handler.path = path
        body = json.dumps(data).encode() if data is not None else b''
        handler.headers = {'Content-Length': str(len(body)), 'X-Demo-Token': token or ''}
        handler.rfile = io.BytesIO(body)
        handler.send = Mock()
        return handler

    def test_bundled_assets_and_relative_paths(self):
        self.assertGreater(verify_assets(include_base=False), 50)
        catalog = load_catalog()
        self.assertEqual(len(catalog['models']), 6)
        for row in catalog['models'].values():
            self.assertFalse(Path(row['adapter_path']).is_absolute())
            self.assertTrue((ROOT / row['adapter_path']).is_dir())
            self.assertNotIn('step', row)

    def test_featured_cases_and_static_pages_have_no_saved_answers(self):
        examples = server.featured_examples()
        self.assertEqual(len(examples), 6)
        self.assertEqual(len({row['sample_id'] for row in examples}), 6)
        for row in examples:
            self.assertNotIn('saved_predictions', row)
            self.assertEqual(passages_from_text('\n\n---\n\n'.join(row['retrieved_passages'])),
                             row['retrieved_passages'])
        for path in ('/', '/custom', '/app.js', '/shared.js', '/featured.js', '/style.css', '/api/models', '/api/examples'):
            handler = self.handler(path)
            handler.do_GET()
            self.assertEqual(handler.send.call_args.args[0], 200, path)
        handler = self.handler('/../catalog.json')
        handler.do_GET()
        self.assertEqual(handler.send.call_args.args[0], 404)

    def test_input_validation_and_paired_selection(self):
        for key in load_catalog()['models']:
            question, passages, selected = server.validate_request(
                {'question': 'Where?', 'reference': 'First\n---\nSecond', 'model': key})
            self.assertEqual(selected, ['Baseline', key])
            self.assertEqual(passages, ['First', 'Second'])
        for data in ({'question': ''}, {'question': 'Where?', 'model': 'other'},
                     {'question': 'Where?', 'reference': []}, []):
            with self.assertRaises(ValueError):
                server.validate_request(data)

    def test_generation_handler_auth_and_dispatch(self):
        payload = {'question': 'Where?', 'reference': 'Pinehaven.', 'model': 'DAPO_R2'}
        handler = self.handler('/api/generate', payload)
        handler.do_POST()
        self.assertEqual(handler.send.call_args.args[0], 403)
        fake = Mock()
        fake.compare.return_value = {'results': {}}
        handler = self.handler('/api/generate', payload, server.TOKEN)
        with patch.object(server, 'MODEL', fake):
            handler.do_POST()
        self.assertEqual(handler.send.call_args.args[0], 200)
        self.assertEqual(fake.compare.call_args.kwargs['models'], ['Baseline', 'DAPO_R2'])
        self.assertFalse(server.LOCK.locked())

    def test_prompt_uses_shared_non_thinking_template(self):
        class Tokenizer:
            def apply_chat_template(inner, messages, **kwargs):
                self.assertFalse(kwargs['enable_thinking'])
                return messages[0]['content']
        model = object.__new__(LocalComparison)
        model.tokenizer = Tokenizer()
        prompt = model.prompt('Where is the observatory?', ['The observatory is in Pinehaven.'])
        self.assertIn('Pinehaven', prompt)
        self.assertNotIn('Gold:', prompt)
        self.assertEqual(len(model_labels()), 7)


if __name__ == '__main__':
    unittest.main()
