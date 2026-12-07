"""Real model smoke test; writes explicit subset results under outputs/."""
import json
from pathlib import Path
from datetime import datetime,timezone
from validation_support.runner import Validator,load_catalog,verify_assets,write_json

if __name__=='__main__':
    print(verify_assets())
    validator=Validator(device='auto',max_new_tokens=128)
    prepared,split=validator.prepare()
    wanted={'5abd94525542992ac4f382d2','5a88658955429938390d3f47'}
    prepared=[item for item in prepared if item[0].sample_id in wanted]
    assert len(prepared)==2
    split.update(evaluated=2,subset=True,n_answerable=1,selection='fixed answer correction and abstention cases')
    output=Path(__file__).resolve().parent/'outputs'/('inference_check_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
    output.mkdir(parents=True)
    baseline=[]
    for sample,prompt,_ in prepared:
        baseline.append(validator.generate_one(prompt,'Baseline')[0])
    changed=False
    for key in load_catalog()['models']:
        result=validator.evaluate(key,prepared,split,output/key,log_every=1)
        assert result['n']==2
        generated=[json.loads(line)['raw_response'] for line in (output/key/'predictions.jsonl').read_text().splitlines()]
        changed=changed or generated!=baseline
        assert not any(p.requires_grad for p in validator.model.parameters())
    assert changed, 'No trained condition changed either diagnostic response'
    for expected,(_,prompt,_) in zip(baseline,prepared):
        assert validator.generate_one(prompt,'Baseline')[0]==expected
    write_json(output/'check.json',dict(status='passed',all_six_adapters_generated=True,
               baseline_independent_of_adapter_state=True,all_parameters_frozen=True,device=validator.device))
    print('PASS: actual inference for all six, baseline equality, and frozen parameters:',output,flush=True)
