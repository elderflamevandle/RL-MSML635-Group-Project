# Standalone model validation

Open **Validate_Models.ipynb** and run top to bottom. Set `MODEL_KEYS` to any
combination of `GRPO_R0`, `GRPO_R1`, `GRPO_R2`, `DAPO_R0`, `DAPO_R1`, `DAPO_R2`.
The default evaluates GRPO R1 plus vanilla/baseline on the full retained split.
Set `MAX_SAMPLES=8` for a quick, balanced smoke test. A subset is always labeled
as a subset. Every result is generated live; saved reference predictions are
never substituted for missing inference.

## Installation and launch

From this folder, using Python 3.12 or 3.13:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash launch_notebook.sh
```

Or select an existing environment containing these packages in VS Code/Jupyter.
No `pip install -e` of the parent repository is needed. All project imports are
under `validation_support/`; this folder can be moved out of the repository.

## Run validation on Google Colab

1. Open [Validate_Models.ipynb in Colab](https://colab.research.google.com/github/elderflamevandle/RL-MSML635-Group-Project/blob/main/src/validation/Validate_Models.ipynb).
   This link uses the version pushed to `main`. You can also upload the notebook
   using **File → Upload notebook**. Opening a notebook does not copy its supporting files.
2. Choose **Runtime → Change runtime type → GPU**. GPU availability and session
   limits depend on Colab; see the [official FAQ](https://research.google.com/colaboratory/faq.html).
3. Insert the following setup cells **above the notebook's first cell**. First,
   clone the repository and enter the standalone validation directory:

   ```python
   !git clone https://github.com/elderflamevandle/RL-MSML635-Group-Project.git /content/RL-MSML635-Group-Project
   %cd /content/RL-MSML635-Group-Project/src/validation
   %pip install -r requirements.txt
   ```

   Run the clone command once per fresh runtime. If the directory already exists,
   skip cloning and run the `%cd` and installation commands. No parent-project
   installation, training packages, or data-preparation scripts are required.
4. Restart the Python session after installation if prompted, then run a separate
   setup cell to restore the working directory, check CUDA, and download the base:

   ```python
   %cd /content/RL-MSML635-Group-Project/src/validation
   import torch
   print("PyTorch:", torch.__version__)
   print("CUDA available:", torch.cuda.is_available())
   if not torch.cuda.is_available():
       raise RuntimeError("Select a GPU runtime before running validation.")
   print("GPU:", torch.cuda.get_device_name(0))
   !python fetch_base.py
   ```

   The base download is approximately 1.4 GB. The six adapters and prepared
   references come from the repository; no Drive training files are needed.
5. Run the original notebook cells in order. Leave `INSTALL_DEPENDENCIES = False`
   because setup is complete. In **Experiment settings**, use:

   ```python
   MODEL_KEYS = ['GRPO_R1']        # Any subset of the six adapter names
   INCLUDE_BASELINE = True
   DEVICE = 'cuda'
   MAX_SAMPLES = 8                # Setup check; use None for full validation
   DOWNLOAD_BASE_IF_MISSING = False
   ```

   To compare every adapter, set `MODEL_KEYS = list(catalog['models'])`. After a
   successful setup check, change `MAX_SAMPLES` to `None` and rerun from
   **Experiment settings** onward. Full validation generates responses separately
   for baseline and each selected adapter, so selecting more models takes longer.
6. Download the generated results before the runtime is deleted. After validation,
   add a cell using the notebook's `run_dir` variable:

   ```python
   import shutil
   from google.colab import files
   archive = shutil.make_archive('/content/validation-results', 'zip', str(run_dir))
   files.download(archive)
   ```

   The archive includes predictions, metrics, audits, settings, and comparison plots.
   Runtime files under `/content` are temporary; saving the notebook alone does
   not preserve those files. This procedure performs inference and evaluation only.

## Included dependencies

- `models/`: actual six LoRA adapters and tokenizers, copied as regular files.
- `assets/base_model/`: actual pinned Qwen3-0.6B weights and configuration,
  copied locally so the current folder can run offline after package installation.
- `data/val.jsonl`: all 500 prepared questions, exact references and gold labels.
- `validation_support/`: copied prompt, parser, types, evaluation metrics, R0/R1/R2
  rewards, audit code, and a standalone runner/plotter. No imports from `src` or
  references to external GRPO, DAPO or Results directories.
- `configs/`: training hyperparameters for the selected adapter configurations.
- `reference_results/`: historical prediction/metric snapshots, explicitly separate
  from fresh validation.
- `catalog.json`, `asset_manifest.json`, `COPIED_SOURCES.json`: relative paths,
  model identifiers, file hashes and copied-source attribution.

Base revision: `c1899de289a04d12100db370d81485cdf75e47ca`.
The embedding/retrieval model is not needed: the exact retrieved passages are
already stored in the validation data. Python libraries are declared in
requirements.txt rather than copying an operating-system-specific virtualenv.

## Git and portability

The six small adapter `.safetensors` files are explicitly allowed by this
folder's `.gitignore`, overriding the repository's model exclusion. No files
have been staged or committed automatically.

The 1.4 GB base-weight file is intentionally ignored by Git because it exceeds
GitHub's normal file limit. It **is physically present in this local folder**.
After a Git-only clone, restore it into this same folder with:

```bash
python fetch_base.py
```

This performs a pinned Hugging Face download and checks the exact SHA-256.
It never falls back to an unpinned model or an external workspace cache.
To transfer the folder entirely offline, copy assets/base_model/ as well as the
tracked files. All runtime assets are regular files, not symlinks to sibling folders.

## What each adapter means

Each adapter contains learned LoRA changes to the same Qwen3-0.6B base model.

- **GRPO_R0**: GRPO training with the additive reward for formatting, routing, and answer/evidence overlap.
- **GRPO_R1**: GRPO training with the cost-sensitive reward with an unsupported-answer penalty and quote-containment check.
- **GRPO_R2**: GRPO training with the hard-gated reward requiring valid formatting, grounded quotations, and the correct route.
- **DAPO_R0**: DAPO training with the additive reward for formatting, routing, and answer/evidence overlap.
- **DAPO_R1**: DAPO training with the cost-sensitive reward with an unsupported-answer penalty and quote-containment check.
- **DAPO_R2**: DAPO training with the hard-gated reward requiring valid formatting, grounded quotations, and the correct route.

GRPO compares rewards within groups of sampled responses. DAPO adds dynamic
sampling, asymmetric clipping, and token-level loss aggregation. Selecting an
adapter activates only its learned changes; baseline disables all adapters.

## Protocol and outputs

- 2,048-token prompt limit; 512 new tokens by default; greedy decoding.
- Shared non-thinking Qwen chat template; no gold labels inserted into the prompt.
- All 500 rows are checked. The default prompt limit retains 499 (274 answerable,
  225 unanswerable) and reports the excluded sample ID.
- Native BF16 on supported CUDA GPUs, otherwise CUDA/MPS FP16; CPU FP32.
  Hardware/precision differences can change predictions relative to older runs.
- Baseline disables all adapters on the same base; only the selected adapters
  run, with no merging or training. Parameter freezing is checked afterward.
- Metrics: normalized answerable EM, correct unanswerable routing, balanced
  accuracy, format validity, route shares, all three rewards, and quote audits.
  Original normalization and parser semantics are preserved, including known
  limitations of tag/substring checks. These are not semantic entailment scores.
- `outputs/<UTC-run-id>/<model>/` holds predictions.jsonl, metrics.json, audit.json,
  settings.json and status.json. Each prediction is flushed to disk immediately.
  An interrupted run keeps its partial predictions; a new run never overwrites it.
- The comparison chart and aggregate JSON are stored at the run directory root.

CLI alternative:

```bash
python validate.py --model GRPO_R1 --baseline
python validate.py --model GRPO_R0 GRPO_R1 GRPO_R2 DAPO_R0 DAPO_R1 DAPO_R2 --max-samples 8
```

Lightweight checks (no model download/generation):

```bash
python -m unittest discover -s tests -v
```

The bundled snapshot is derived from the parent project's prompt/parser/reward
implementation. `COPIED_SOURCES.json` records original paths and hashes. The
upstream project MIT license is included in LICENSE when available; pretrained
weights and HotpotQA remain subject to their upstream licenses and attribution.
