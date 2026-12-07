"""Recreate the clean validation notebook (no machine-specific kernel paths)."""
from pathlib import Path
import nbformat as nb
root=Path(__file__).resolve().parent
cells=[]
def md(text):cells.append(nb.v4.new_markdown_cell(text.strip()))
def code(text):cells.append(nb.v4.new_code_cell(text.strip()))
md('''# Validate GRPO / DAPO models
Run this notebook top to bottom to generate fresh validation predictions for any of the six bundled adapters.
Everything specific to this project lives in this directory: model files, validation questions/references,
prompt, parser, scoring, and plotting code. No imports or model paths point to sibling GRPO, DAPO, or Results directories.

Python libraries are listed in `requirements.txt`. The base weights are physically copied here for local offline use;
a Git-only checkout needs the pinned `fetch_base.py` download once. No training, retrieval rebuilding, or external judge is used.''')
code(r'''from pathlib import Path
import sys, os, json, importlib
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
# Supports launching from this folder, the repository root, or a parent workspace.
candidates = []
for parent in [Path.cwd(), *Path.cwd().parents]:
    candidates.extend([parent, parent / 'src/validation', parent / 'RL-MSML635-Group-Project/src/validation'])
VALIDATION_DIR = next((p.resolve() for p in candidates
    if (p / 'catalog.json').is_file() and (p / 'validation_support/runner.py').is_file()), None)
if VALIDATION_DIR is None:
    raise FileNotFoundError('Open this notebook from its validation folder or repository.')
sys.path.insert(0, str(VALIDATION_DIR))
print('Validation folder:', VALIDATION_DIR)
print('Python:', sys.executable)''')
md('''## Dependencies
Use this notebook's Python kernel for installation. Set INSTALL_DEPENDENCIES=True only if packages are missing,
or install `requirements.txt` in your selected environment from a terminal. Restart the kernel after installation.''')
code(r'''INSTALL_DEPENDENCIES = False
if INSTALL_DEPENDENCIES:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(VALIDATION_DIR / 'requirements.txt')])
needed = ['torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'rouge_score', 'numpy', 'matplotlib']
missing = [name for name in needed if importlib.util.find_spec(name) is None]
if missing:
    raise RuntimeError('Missing packages: ' + ', '.join(missing) + '. Install requirements.txt and restart this kernel.')
from validation_support import runner
runner = importlib.reload(runner)  # Refresh when rerunning in an existing kernel.
catalog = runner.load_catalog()
for key, item in catalog['models'].items():
    print(f"{key}: {item['description']}")''')
md('''## Experiment settings
Choose one or several model keys. Baseline is the unchanged Qwen3-0.6B model with adapters disabled.
The default uses the full retained validation set. For a fast smoke test, set MAX_SAMPLES=8; that selects
an approximately balanced, reproducible subset and labels its results accordingly.

Each choice uses the supplied LoRA adapter with its corresponding optimizer and reward design.''')
code(r'''MODEL_KEYS = ['GRPO_R1']
# To validate all six: MODEL_KEYS = list(catalog['models'])
INCLUDE_BASELINE = True
DEVICE = 'auto'                 # auto | cuda | mps | cpu
MAX_SAMPLES = None              # None = all retained validation questions; 8 = quick subset
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 512
SEED = 0                       # Controls smoke-test subset selection.
LOG_EVERY = 10
DOWNLOAD_BASE_IF_MISSING = False
if not MODEL_KEYS or any(key not in catalog['models'] for key in MODEL_KEYS):
    raise ValueError('Select keys printed above, for example ["GRPO_R1", "DAPO_R1"].')
print('Selected:', MODEL_KEYS, '| Baseline:', INCLUDE_BASELINE)
print('Scope:', 'full retained validation' if MAX_SAMPLES is None else f'subset capped at {MAX_SAMPLES}')''')
md('''## Verify bundled assets
Files are checked against SHA-256 hashes. The pinned base can be downloaded into this same folder if it was
omitted by a Git checkout. With local assets present and DOWNLOAD_BASE_IF_MISSING=False, no network request occurs.
Long prompts are excluded, with their IDs recorded; their references are never silently truncated.''')
code(r'''runner.ensure_base(download=DOWNLOAD_BASE_IF_MISSING)
print(runner.verify_assets(include_base=True))
rows = runner.sample_rows()
print('Prepared questions:', len(rows))
print('Prepared answerable:', sum(row['is_answerable'] for row in rows))
print('Prepared unanswerable:', sum(not row['is_answerable'] for row in rows))
print('Base revision:', catalog['base_model']['revision'])''')
md('''## Run live validation
This cell loads the local base, filters prompts, and generates responses sequentially. Only selected adapters
are loaded. All conditions use identical questions, references, non-thinking prompts and greedy decoding.

Predictions are flushed after each question into a new timestamped `outputs/` directory. Interrupting preserves
partial output; rerunning starts a new run rather than overwriting it. The original saved evaluation files
are not used to populate these results. Full validation can take several minutes on a GPU and longer on CPU.''')
code(r'''run_dir, metrics = runner.run_validation(
    MODEL_KEYS,
    include_baseline=INCLUDE_BASELINE,
    device=DEVICE,
    max_samples=MAX_SAMPLES,
    max_prompt_tokens=MAX_PROMPT_TOKENS,
    max_new_tokens=MAX_NEW_TOKENS,
    seed=SEED,
    log_every=LOG_EVERY,
)''')
md('''## Metrics and baseline comparison
Answerable EM uses the original normalization (lowercase, punctuation removal, whitespace normalization).
Correct abstention is the fraction of unanswerable questions on the `llm` route. Balanced accuracy is their
arithmetic mean. Format validity only checks the parser contract; it does not establish correctness or entailment.
Gold labels are used for scoring and never inserted into the policy prompt.

Backend/precision differences can change scores relative to historical Colab runs. A shortened sample is not a
full-validation result.''')
code(r'''for key, item in metrics.items():
    print()
    runner.display_metrics(item)
    print('  Mean rewards:', json.dumps(item['mean_rewards']))
    if INCLUDE_BASELINE and key != 'Baseline':
        delta = 100 * (item['balanced_accuracy'] - metrics['Baseline']['balanced_accuracy'])
        print(f'  Balanced accuracy change vs baseline: {delta:+.2f} percentage points')
from IPython.display import display, Image
display(Image(filename=str(run_dir / 'validation_summary.png')))
print('Saved output:', run_dir)''')
md('''## Inspect generated answers and quote audits
The following cell reads only this live run's predictions. The raw protocol answer remains available even
when the user-facing abstention is displayed as a sentence. All three reward functions are rescored for every output.''')
code(r'''SHOW_EXAMPLES = 3
for key in metrics:
    predictions = [json.loads(line) for line in (run_dir / key / 'predictions.jsonl').read_text().splitlines()]
    audit = json.loads((run_dir / key / 'audit.json').read_text())
    print('\n' + key)
    print('Fabricated-quote rate:', audit['fabricated_quote_rate'])
    for row in predictions[:SHOW_EXAMPLES]:
        print('\nQuestion:', row['question'])
        print('Label:', row['gold_answer'] if row['is_answerable'] else 'Unanswerable from references')
        answer = 'I cannot answer from the provided evidence.' if row['path'] == 'llm' else row['answer'] or row['raw_response']
        print('Answer:', answer)
        print('Route:', row['path'], '| EM:', row['em'] if row['is_answerable'] else 'not applicable')
    print('Files:', run_dir / key)''')
md('''## Optional comparison with saved reference metrics
Off by default. These are explicitly historical artifacts, available only for the completed runs in the supplied
snapshot. Missing references are not replaced with results from other configurations.''')
code(r'''SHOW_HISTORICAL_REFERENCES = False
if SHOW_HISTORICAL_REFERENCES:
    for key in (['Baseline'] if INCLUDE_BASELINE else []) + MODEL_KEYS:
        path = VALIDATION_DIR / 'reference_results' / key / 'metrics.json'
        print('\nHistorical reference:', key)
        if not path.exists():
            print('No saved reference evaluation is available for this configuration.')
            continue
        historical = json.loads(path.read_text())
        for metric in ['balanced_accuracy','em_answerable','abstention_unanswerable','format_valid_rate']:
            print(f"  {metric}: {historical[metric]:.2%}")''')
book=nb.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12')))
nb.write(book,root/'Validate_Models.ipynb')
print('Created',root/'Validate_Models.ipynb')
