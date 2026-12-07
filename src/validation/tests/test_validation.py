"""Portable integrity/scoring tests; no model loading or network required."""
from pathlib import Path
import json,sys,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from validation_support.runner import load_catalog,verify_assets,sample_rows,score_prediction,summarize
from validation_support.common.types import Sample


class ValidationTests(unittest.TestCase):
    def test_copied_assets_and_no_external_paths(self):
        result=verify_assets(include_base=False)
        self.assertGreater(result['checked_files'],70)
        catalog=load_catalog()
        self.assertEqual(len(catalog['models']),6)
        for key,item in catalog['models'].items():
            self.assertTrue((ROOT/item['adapter_path']).resolve().is_relative_to(ROOT))
            self.assertTrue((ROOT/item['adapter_path']/'adapter_model.safetensors').exists())
        self.assertFalse(any(p.is_symlink() for folder in ['models','assets/base_model','data','configs','validation_support'] for p in (ROOT/folder).rglob('*')))

    def test_tokenizer_semantics_match(self):
        reference=None
        for item in load_catalog()['models'].values():
            p=ROOT/item['adapter_path']
            tokenizer=json.loads((p/'tokenizer.json').read_text())
            tokenizer.pop('padding',None);tokenizer.pop('truncation',None)
            spec=(tokenizer,json.loads((p/'tokenizer_config.json').read_text()),(p/'chat_template.jinja').read_text())
            if reference is None:reference=spec
            self.assertEqual(spec,reference)

    def test_saved_predictions_rescore_identically(self):
        samples={row['sample_id']:Sample(**{k:v for k,v in row.items() if k!='prompt'}) for row in sample_rows()}
        for folder in sorted((ROOT/'reference_results').iterdir()):
            expected=json.loads((folder/'metrics.json').read_text())
            originals=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
            selected=[samples[row['sample_id']] for row in originals]
            predictions=[score_prediction(sample,row['raw_response']) for sample,row in zip(selected,originals)]
            metrics,_=summarize(predictions,selected)
            for metric in ['em_answerable','abstention_unanswerable','balanced_accuracy','format_valid_rate']:
                self.assertAlmostEqual(metrics[metric],expected[metric],places=12,msg=f'{folder.name}/{metric}')
            for key in ['r0','r1','r2']:
                self.assertAlmostEqual(metrics['mean_rewards'][key],expected['mean_rewards'][key],places=12)

    def test_snapshot_counts(self):
        rows=sample_rows()
        self.assertEqual(len(rows),500)
        self.assertEqual(sum(r['is_answerable'] for r in rows),274)
        self.assertEqual(len({r['sample_id'] for r in rows}),500)
        self.assertTrue(all(len(r['retrieved_passages'])==5 for r in rows))


if __name__=='__main__':unittest.main()
