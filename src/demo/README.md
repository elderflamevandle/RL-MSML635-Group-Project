# Live model comparison demo

This folder contains a portable HTML demo for vanilla Qwen3-0.6B and six trained
LoRA adapters: GRPO R0/R1/R2 and DAPO R0/R1/R2. It can run inside the repository
or be copied to another location on its own. All code, adapters, tokenizers, and
featured questions/references are contained here. No files from `Results`, other
experiment directories, or `src/validation` are needed at runtime.

## Setup and run

From the repository root, using Python 3.12 or 3.13:

```bash
cd src/demo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_base.py
bash launch_demo.sh
```

Open **http://127.0.0.1:8765**. Stop the server with Ctrl+C.
On Windows, activate with `.venv\Scripts\activate` and run `python server.py`
instead of the shell launcher. The server uses only Python's standard HTTP library;
no Node.js installation, frontend build, or parent-project installation is required.

The first question loads the base and six adapters into memory. Device selection
automatically chooses CUDA, Apple MPS, then CPU. CPU generation takes longer.
To choose explicitly or change the port:

```bash
python server.py --device cpu --port 8766
```

## Using the demo

- The main page retains the six featured validation questions and references.
  Labels show the correct answer or mark the question unanswerable from references.
  Answers appear only after clicking **Run live**.
- Select one adapter to compare it with baseline, or choose **All models**.
  Baseline means vanilla Qwen with all LoRA adapters disabled. Models generate
  sequentially using the same prompt and references.
- The **Custom question** page accepts a question and pasted reference text or
  a UTF-8 `.txt` upload. Use a line containing `---` to separate passages.
  No local search is performed. Try the sample files in `web/`: the answerable
  file supplies the answer to the default Rovelli question; the other omits it.
- Abstentions display **I cannot answer from the provided evidence.** Raw output,
  route, format validity, output tokens, and generation time remain available.

R0 is the additive reward, R1 is cost-sensitive, and R2 uses hard gates for
formatting, grounding, and routing. The prefix identifies the training optimizer.
Featured examples illustrate behavior; use [the validation notebook](../validation/README.md)
for aggregate evaluation. Live answers can vary across devices and precision.

## Assets and portability

`models/` includes all six adapters and tokenizers. `data/examples.json` contains
only the featured questions, reference passages, and gold labels, with no saved
model answers. `demo_core/` contains the copied shared prompt/parser/EM code.
`catalog.json` uses paths relative to this folder. `asset_manifest.json` records
asset hashes; `python fetch_base.py` verifies them after setup.

The approximately 1.4 GB base weights are excluded from Git. After cloning, run
`python fetch_base.py` once to download the pinned public Qwen base into
`assets/base_model/`. Inference then uses local files only. To transfer fully
offline, copy that directory along with the rest of this folder and install the
Python dependencies on the target machine. No machine-specific environment is bundled.

The server binds to loopback only. Questions and references are processed in
memory and are not saved or sent to an external inference service. It accepts up
to 500 KB text uploads; the final prompt must fit 2,048 tokens and generation is
capped at 512 new tokens. Overlong prompts are rejected without truncating references.

## Checks

```bash
python -m unittest discover -s tests -v
python check_inference.py --device cpu
```

The first command checks assets, inputs, and HTTP behavior without generation.
The second runs short real generations with baseline and all six adapters. It
checks execution and adapter switching, rather than answer accuracy at that short
output budget. The included MIT license applies to project code; pretrained weights
and HotpotQA retain their upstream licenses and attribution.
