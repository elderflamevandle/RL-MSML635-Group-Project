# RL-Assisted RAG — Reward Design

## Reproduce the submitted results — start here

**For grading and reproducibility, use [`src/validation/`](src/validation/README.md).**
Open [`Validate_Models.ipynb`](src/validation/Validate_Models.ipynb) to run fresh
validation with any of the six trained GRPO/DAPO adapters and compare against the
vanilla Qwen3-0.6B baseline. The directory includes the adapters, prepared validation
questions and references, evaluation code, metrics, and plotting dependencies.

- **Local setup:** follow [Installation and launch](src/validation/README.md#installation-and-launch).
- **Google Colab:** follow [Run validation on Google Colab](src/validation/README.md#run-validation-on-google-colab).
- **Live HTML demo:** follow [`src/demo/README.md`](src/demo/README.md) to compare
  baseline and trained models on featured examples or your own question and text file.
- Start with `MAX_SAMPLES = 8` to check setup, then set `MAX_SAMPLES = None` for
  full validation. Select models using `MODEL_KEYS`; keep `INCLUDE_BASELINE = True`
  for comparison. Report full-validation metrics separately from smoke-test results.
- A Git clone requires a one-time base-model download using `fetch_base.py`, as
  described in the validation README. Predictions and comparison plots are generated live.

**Training is not required for this evaluation.** The remaining sections document
the development and training workflows; use the validation instructions above to
evaluate the supplied models without rebuilding retrieval or retraining.

---

[![ci](https://github.com/elderflamevandle/RL-MSML635-Group-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/elderflamevandle/RL-MSML635-Group-Project/actions/workflows/ci.yml)
[![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](.python-version)
[![uv](https://img.shields.io/badge/env-uv%20locked-261230.svg)](uv.lock)
[![license MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

MSML635 Group 5. Reward design for RL-assisted RAG, extending GRACE with cost-sensitive (R1) and hard-gated (R2) reward variants, plus optimizer comparison (GRPO vs DAPO) on HotpotQA with cross-domain stretch on QASPER.

- Spec + plan: `docs/superpowers/` — **not committed** (local planning artifacts; see `docs/README.md`)
- **Live status:** `docs/STATUS.md` (what's done, what's left, what's possible where)
- **Target reproduction:** GRACE paper (<https://arxiv.org/abs/2601.04525>, repo <https://github.com/YiboZhao624/Grace>) — verl pinned at commit `4aa02fe1663d8048b9c204345b2abe5197870df3`.

---

## TL;DR — where we are

- ✅ Weeks 0-2 scaffolding complete and verified (37 → 159 tests passing locally)
- ✅ Week 3 Task 3.2 code done — R1 + R2 rewards + reward-hacking audit utilities
- ✅ Week 3 Task 3.1 code skeleton done — Groq judge with on-disk cache
- ✅ Week 4 Tasks 4.2, 4.3-code, 4.4-stretch done — aggregate, audit runner, QASPER loader
- ✅ `scripts/setup_env.sh` has the pinned verl commit filled in
- ✅ Local pipeline smoke-tested end-to-end on RTX 4050 (`scripts/local_sanity.py`)
- ✅ Report scaffolding + log templates pre-written
- ✅ R0 + DAPO runnable on Colab (`notebooks/RL_RAG_Colab_R0_DAPO.ipynb`, `src/training/dapo.py`)

**Remaining critical path (requires humans + GPU server):**
Task 0.1 (team logistics, 30 min) → Task 1.1 (walking skeleton on server) → Task 2.1 server retrieval build → Task 2.3 server first R0+GRPO run (Week 2 Gate).

Detailed state in `docs/STATUS.md`. Full plan in `docs/superpowers/plans/`.

---

## Repository layout

```
pyproject.toml    Dependency ranges + tool config (pytest, setuptools, uv)
uv.lock           Resolved lockfile: exact versions + hashes for win/macOS/linux (committed)
.python-version   CPython 3.12 pin that uv honours when creating .venv (committed)
src/
  common/      Shared types (Sample, ParsedResponse) + parse_response()
  data/        HotpotQA/QASPER loaders, retrievers (BM25 + Qwen3 dense), cache, balanced split
  prompts/     Single source of truth for prompt format (RAG_SYSTEM + build_prompt)
  rewards/     R0 (GRACE baseline), R1 (cost-sensitive), R2 (hard-gated), audit utilities,
               overlong.py (DAPO soft length penalty; off by default)
  eval/        evaluate.py CLI, metrics (EM/TNR/balanced), aggregate, Groq judge
  training/    run_naming (<reward>_<optimizer>_<model>_s<seed>_<ts>),
               dapo.py (DAPO settings + DAPOTrainer dynamic sampling)
  validation/  Standalone evaluation notebook, six adapters, data, metrics and plots (start here)
  demo/        Portable live HTML comparison demo with featured and custom questions
  experiments/ (empty — Week 4+)
configs/
  skeleton.yaml       — Week 1 walking skeleton (1 step, laptop sanity)
  r0_grpo.yaml        — Week 2 full-size GRPO baseline
  r0_dapo.yaml        — full-size R0 + DAPO (server, verl)
  r0_dapo_colab.yaml  — R0 + DAPO as run on Colab (record of settings)
scripts/
  download_hotpot_tiny.py  — 50 samples, laptop-safe
  download_hotpot_full.py  — 2000 train + 500 val
  build_retrieval.py       — BM25 + Qwen3 dense; cache; balanced split
  local_sanity.py          — base-model inference smoke test, laptop
  launch_run.sh            — server-only verl launcher
  setup_env.sh             — server-only env install (verl pinned at 4aa02fe)
  setup_uv.sh              — reproducible env from uv.lock (any OS); EXTRAS=dev,train
  make_comparison_table.py — writes docs/results-table.{md,csv}
  compare_optimizers.py    — GRPO vs DAPO on one baseline; refuses unlike protocols
  run_audits.py            — writes results/<run>/audit.json
tests/            — 159 fast tests + 1 slow (dense retriever) passing
notebooks/
  RL_RAG_Colab.ipynb           — full-size reference run (400 GRPO steps, 8 responses)
  RL_RAG_Colab_20_Steps.ipynb  — reduced GRPO run (20 steps, 4 responses)
  RL_RAG_Colab_R0_DAPO.ipynb   — R0 + DAPO (see "Run R0 + DAPO on Colab" below)
docs/
  STATUS.md             — current session snapshot (read first)
  team.md               — Task 0.1 fillable skeleton
  rewards.md            — reward design reference
  results-convention.md — results/<run_id>/ layout
  log/                  — TEMPLATE-skeleton-run.md, TEMPLATE-week2-gate.md
  report/               — REPORT.md + section stubs (reward-design/training/results/failure-cases)
  figures/              — Week 5 fills
data/           (generated, gitignored — created by the download/build scripts)
  raw/        HotpotQA jsonl (regenerate with download_hotpot_*)
  cache/      bm25_{train,val}.jsonl + dense_{train,val}.jsonl + retrieval/*.json
results/        (generated, gitignored) Each run: config.yaml, train.log, metrics.json,
                predictions.jsonl, audit.json
```

`data/` and `results/` are not tracked: they are rebuilt by the scripts above, and run
outputs belong in Drive or an artifact store rather than in git history.

---

## Training on Google Colab (no HPC queue)

For the shorter implementation, open **`notebooks/RL_RAG_Colab_20_Steps.ipynb`**.
It runs **20 optimizer updates (1/20 of 400)** with **four questions/update** and
**four responses/question**. This is **320 training responses**, versus 102,400 in
the full configuration (1/320 of its training response count). Model/reward settings
and the 2,000/500 dataset are preserved. The short run processes 80 training question
presentations, not a complete pass through the training dataset. Four sampled
responses give GRPO within-question reward comparisons; a single response cannot
supply that group-relative signal. Smaller groups/batches can increase training variability.
Validation probes run at steps 0, 5, 10, 15 and 20; checkpoints save every step
with the last two retained. Full baseline and final validation are preserved.
The cache/checkpointing generation fix and all diagnostic plots are included.
Use a new `retrieval20_q4_g4_...` experiment directory. Measure optimizer step
latency again: the previous 12–13 minutes/update was for a much larger batch.
Setup, retrieval and full evaluations are unchanged and may dominate runtime.
This reduces the training budget without guaranteeing equivalent model quality
or a proportional end-to-end speedup.

The CLI now defaults to `--steps 20 --num-generations 4
--gradient-accumulation-steps 16 --eval-every 5 --save-every 1`.
The original `RL_RAG_Colab.ipynb` remains the 400-step configuration and passes
its intervals explicitly. The descriptions below refer to that full notebook.

Package the shorter version with:

```bash
python scripts/package_colab.py --out rl-rag-colab-20-steps.zip
```

Open `notebooks/RL_RAG_Colab.ipynb` in [Google Colab](https://colab.research.google.com/)
using **File → Upload notebook**, then select **Runtime → Change runtime type → GPU**.
The intended GPU target is a T4 or better. Colab availability/session limits apply.

Package your current checkout on your computer:

```bash
python3 scripts/package_colab.py
```

Upload the generated `rl-rag-colab.zip` when the notebook asks, then run the cells
in order. No remote push is needed. The archive excludes environments, raw data,
results and credentials. The notebook downloads its own public dataset/model.

The notebook now uses original-style defaults: **2,000 train / 500 validation
examples, dense top-5 retrieval, deterministic distractor swaps, 400 GRPO steps,
eight rollouts, LoRA rank 16 / alpha 32, 2,048-token prompts, 512-token completions,
learning rate 1e-5 and KL coefficient 0.001**. BM25 and the old oracle contexts are
explicit alternative modes. Both classes and disjoint train/validation IDs are checked.
Long prompts are excluded with counts/IDs recorded, rather than truncating evidence.

The notebook prints timestamped stage progress, generation answers, commands and
elapsed time. It saves:

- A dataset manifest with hashes and class counts, plus experiment/environment settings.
- Baseline and final metrics, predictions, reward rescoring and evidence audits.
- Per-step training metrics, sampled responses and reward components; `progress.png`
  refreshes every validation interval and can be viewed during a long run.
- Fixed balanced validation-probe results at step zero and every 50 steps.
- Plots of reward contrast, gradients, loss, KL, truncation, output lengths,
  learning rate, validation accuracy, routing and before/after task success.
- A paired comparison CSV, Markdown report and class-stratified bootstrap interval
  for the change in balanced accuracy; improved and regressed examples are counted.
- A final adapter and the last two resumable checkpoints (saved every 100 steps).

The implementation keeps `trl==0.19.1` and Transformers generation to avoid verl,
vLLM and FlashAttention installation complexity. It is closer to the server experiment,
but is **not an exact GRACE reproduction**: the tokenizer chat template is now applied with
thinking disabled, and generation/training are serialized more aggressively. DAPO is
implemented for this path as well — see "Run R0 + DAPO on Colab" below — on TRL rather than
verl, so its clip, loss-normalization and dynamic-sampling behaviour comes from
`src/training/dapo.py` and not from verl's DAPO implementation. The default `ACCUMULATION=256` matches 32 unique prompts × eight
rollouts per optimizer update using a training microbatch of one. Generation processes
one eight-response group at a time. An explicit smaller pilot can use
`ACCUMULATION=32` (four unique prompts/update); record it as a different experiment.
The target is T4 or better, but the full defaults have not been benchmarked on Colab.
Do not silently shrink contexts or rollout groups to recover from an OOM; record any
changed setting as a new experiment. Lowering accumulation reduces update batch size,
not the peak memory of generating one group.

The sampled preflight stops if none of four training prompts has within-group reward
variation. Inspect `preflight.json` and `preflight_rollouts.jsonl` before changing settings.
Rollout generation temporarily uses evaluation mode with KV caching, then restores
training mode and gradient checkpointing for loss computation. This avoids the repeated
Qwen cache/checkpointing warning and preserves cached generation.
Five consecutive zero-gradient steps stop training with an explicit status. These checks
prevent a completed execution from being mistaken for learning. The existing R1/R2
mismatch between the `unknown` fallback target and original-answer quality terms is
preserved and documented rather than changing the reward definition mid-comparison.

Equivalent commands in an already configured GPU environment:

```bash
python -m pip install -r requirements-colab.txt
python -m pip install -e ".[dev]"
python scripts/prepare_colab.py --retriever dense
python scripts/evaluate_colab.py --split data/cache/colab/val.jsonl --output results/colab_baseline
python scripts/train_colab.py --reward r0 --steps 400 --num-generations 8 --gradient-accumulation-steps 256 --eval-every 50 --save-every 100 --output results/colab_r0
python scripts/evaluate_colab.py --checkpoint results/colab_r0/adapter \
    --split data/cache/colab/val.jsonl --output results/colab_r0/evaluation
python scripts/analyze_colab.py --baseline results/colab_baseline --run results/colab_r0
```

Use a unique experiment directory for each reward/seed/settings combination. To resume,
reuse the experiment name and pass `--resume <output>/checkpoint-N`; data hashes,
prompt protocol and training settings must match. The CLI permits extending total steps.
The notebook can store dataset files and outputs in Drive, verifies cached datasets and
baseline settings, streams commands into `commands.log`, and downloads a ZIP of the
experiment. A full 400-step run may require multiple sessions. The report describes
validation-example uncertainty, not uncertainty across training seeds.

For older results, the analyzer can read `checkpoint-*/trainer_state.json` when per-step
JSONL telemetry is absent. It marks missing protocol metadata and unavailable telemetry
explicitly. Old raw-prompt scores are not directly comparable to the new chat-formatted run.

---

## Run R0 + DAPO on Colab

Open **`notebooks/RL_RAG_Colab_R0_DAPO.ipynb`**. It trains **R0 (the GRACE baseline reward)
with DAPO instead of GRPO**, on the same model, retrieval, splits, LoRA settings, prompt
protocol, probes and analysis, so a difference against a GRPO run is attributable to the
optimizer. DAPO is no longer absent from the Colab path.

Package and run:

```bash
python scripts/package_colab.py --out rl-rag-colab-dapo.zip
```

Upload the ZIP when the first cell asks, set **Runtime → Change runtime type → GPU**, run
top to bottom. Settings default to `OPTIMIZER='dapo'`, `REWARD='r0'`, 75 steps,
8 questions x 4 responses.

### What DAPO changes

Four components map onto TRL settings; dynamic sampling needs the `DAPOTrainer` subclass in
`src/training/dapo.py`.

| Component | Effect | Where |
|---|---|---|
| Clip-Higher | Decoupled clip bounds (0.2 low, 0.28 high) let low-probability tokens gain more before clipping | `epsilon`, `epsilon_high` |
| Dynamic sampling | Groups whose responses all score the same give a zero advantage to every member; they are discarded and another prompt is drawn | `DAPOTrainer._generate_and_score_completions` |
| Token-level loss | Normalize over batch tokens instead of averaging per sequence first | `loss_type='bnpo'` |
| No KL penalty | KL to the reference policy removed | `beta=0.0` |
| Overlong filtering | Completions that never emitted EOS contribute no gradient | `mask_truncated_completions=True` |

Settings are recorded in `configs/r0_dapo_colab.yaml` (documentation, not an input file) and
in each run's `run_config.json` under `optimizer_settings`.

**Which component is doing the work here.** The 75-step GRPO reference run logged
`frac_reward_zero_std` rising to 0.625-0.75 late in training — five to six of every eight
sampled groups produced no gradient. It also logged `completions/clipped_ratio = 0.0` at
every step, with mean completion lengths of 22-35 tokens against a 512-token budget, so
overlong filtering and the soft overlong penalty are effectively inert on this task. Expect
the measurable effect from dynamic sampling and Clip-Higher.

**The reward is not modified.** DAPO's soft overlong punishment is implemented
(`src/rewards/overlong.py`, `--overlong-buffer-tokens`) but off by default, because adding a
length term to R0 would confound optimizer with reward. `run_config.json` records
`reward_is_unmodified`, and `scripts/compare_optimizers.py` raises it as a caveat if it is false.

**Dynamic sampling costs generation.** Discarded groups were still generated, so a DAPO run
of N steps generates more rollouts than a GRPO run of N steps — up to
`1 + max_resample_attempts` times as many in the worst case. `run_status.json` records
`generated_groups`, `discarded_groups` and `extra_generation_fraction`; the comparison report
states that equal step counts are not equal compute. A group that exhausts its resample
budget is kept and contributes no gradient, exactly as under GRPO, and that is counted in
`exhausted_attempts` rather than hidden.

### Comparing GRPO and DAPO

A comparison is only meaningful when both runs were evaluated on the same validation split
with the same decoding protocol. The notebook arranges this with `REUSE_EXPERIMENT`, which
points the DAPO run at an existing experiment's `data/` and `baseline/` instead of rebuilding
them — faster, since dense retrieval and the 500-example baseline dominate wall-clock time,
and safer, since re-running dense retrieval can reorder near-tied passages and change the
split hash.

```bash
python scripts/compare_optimizers.py --baseline <experiment>/baseline \
    --run <experiment>/r0_grpo --run <experiment>/r0_dapo \
    --output <experiment>/optimizer_comparison
```

Writes `optimizer_comparison.{json,md,csv,png}`: a metric table, per-example paired deltas,
a class-stratified bootstrap interval for the DAPO-minus-GRPO balanced accuracy gap, and
caveats. It **refuses to write a comparison** when the recorded evaluation protocols differ
or protocol metadata is missing, rather than reporting a number that mixes two setups.
Non-fatal differences (step count, group size, seed, reward) are reported as caveats. With
one seed per optimizer, a gap of a few points is within the range single-seed RL runs vary
by, and the report says so.

### Equivalent commands in a configured GPU environment

```bash
python scripts/train_colab.py --reward r0 --optimizer dapo --steps 75 \
    --num-generations 4 --gradient-accumulation-steps 32 --eval-every 5 --save-every 1 \
    --clip-ratio-low 0.2 --clip-ratio-high 0.28 --max-resample-attempts 4 \
    --output results/colab_r0_dapo
python scripts/evaluate_colab.py --checkpoint results/colab_r0_dapo/adapter \
    --split data/cache/colab/val.jsonl --output results/colab_r0_dapo/evaluation
python scripts/analyze_colab.py --baseline results/colab_baseline --run results/colab_r0_dapo
```

`--optimizer` defaults to `grpo`, so every existing command keeps its previous behaviour:
per-sequence loss, symmetric clip at 0.2, KL from `--beta`, no truncation masking. Individual
DAPO components can be switched off (`--no-dynamic-sampling`, `--no-token-level-loss`,
`--no-overlong-filtering`, `--dapo-kl-coef`) to ablate them one at a time. A checkpoint
written before these options existed can still be resumed.

Extra artifacts on a DAPO run: `dapo_sampling.jsonl` (one record per generation call: attempts,
discarded prompts, whether the budget ran out), `dapo` in `run_status.json`, DAPO columns in
`training_metrics.jsonl` (`dapo_resample_attempts`, `dapo_discarded_groups`,
`dapo_post_filter_zero_std`), and `analysis/dapo_diagnostics.png`.

---

## Setup — the environment, reproducibly (any machine)

The environment is pinned by two committed files: `.python-version` (CPython
3.12) and `uv.lock` (exact versions + hashes for all 244 packages, resolved for
Windows, macOS and Linux in one pass). [uv](https://docs.astral.sh/uv/) rebuilds
it identically anywhere — including on a machine with no Python installed,
because uv fetches the interpreter itself.

**1. Install uv** (a standalone binary; nothing Python-side needed first):

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Create the environment** — one command, identical on every OS:

```bash
uv sync --extra dev          # project + pytest/ruff/mypy, into ./.venv
```

Or use the wrapper, which checks that uv is present and prints a
torch/CUDA/import verification at the end:

```bash
bash scripts/setup_uv.sh                      # laptop (dev extras)
EXTRAS="dev,train" bash scripts/setup_uv.sh   # GPU box (+ vLLM, accelerate, peft, wandb)
```

**3. Run things.** `uv run` executes inside the project env — no activation, and
it re-syncs first if the lock changed, so you cannot accidentally run against a
stale environment:

```bash
uv run pytest -q
uv run python scripts/local_sanity.py --n 3 --device cuda --max-new-tokens 128
```

**Expected from the test run:** `159 passed, 1 skipped, 1 deselected` (the slow
test is the dense retriever's full model download — safe to deselect on laptops
that already ran it).

Prefer an activated shell? `.venv` is an ordinary virtualenv:

```bash
source .venv/Scripts/activate   # Git Bash on Windows
source .venv/bin/activate       # macOS / Linux
```

### Changing dependencies

Go through uv so the lock never drifts from `pyproject.toml`:

```bash
uv add "rank-bm25>=0.2.2"                 # runtime dep (edits pyproject + uv.lock)
uv add --optional dev pytest-xdist        # into the [dev] extra
uv remove bert-score
uv lock --upgrade-package transformers    # re-resolve one package
uv lock                                   # re-lock after hand-editing pyproject
```

Then **commit `uv.lock`** together with `pyproject.toml`. Teammates and CI install
with `uv sync --frozen`, which refuses to run against a stale lock — that is the
guardrail that stops "works on my machine".

### Legacy pip path (still supported)

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -e ".[dev]"
pytest -q
```

`scripts/setup_venv.sh` (laptop, CUDA torch) and `scripts/setup_env.sh` (GPU
server, + verl) still drive this path. They resolve from the version ranges in
`pyproject.toml` rather than from the lock, so installs can drift between
machines — prefer the uv path when you want the exact environment.

> Colab is separate: the notebooks keep Colab's preinstalled CUDA torch and pin
> only the HF stack via `requirements-colab.txt`. Do not `uv sync` on Colab.

### Known env knobs
- `pyproject.toml` pins `transformers<5`, `datasets<5`, `sentence-transformers<5` because torch 2.5 CUDA 12.1 wheels don't support `torch.accelerator` (added in torch 2.6). If you upgrade torch, you can relax all four.

---

## Setup — GPU server (Linux + CUDA 12.4 + ≥16 GB VRAM recommended)

```bash
bash scripts/setup_env.sh
```

Installs:
- `~/rl-rag-venv` with `torch` cu121, `transformers`, `vllm`, `peft`, `accelerate`, `wandb`
- `verl` pinned at `4aa02fe1663d8048b9c204345b2abe5197870df3` (GRACE's reference commit)

Expected final output: `Setup OK.` with torch CUDA available and vllm version printed.

uv alternative (exact pinned versions, but no verl — install that separately):

```bash
EXTRAS="dev,train" bash scripts/setup_uv.sh
uv pip install "git+https://github.com/volcengine/verl.git@4aa02fe1663d8048b9c204345b2abe5197870df3"
```

---

## How to run — the critical path

### 1. Walking skeleton (Task 1.1, team on server)
```bash
bash scripts/launch_run.sh configs/skeleton.yaml
```
Expect failures. Verl's YAML field names drift between commits; read errors, patch `configs/skeleton.yaml`, retry. Record the final working config in `docs/log/<date>-skeleton-run.md` (copy from `docs/log/TEMPLATE-skeleton-run.md`).

### 2. Full retrieval build (Task 2.1 server portion)
```bash
python scripts/download_hotpot_full.py          # 2000 train + 500 val
PYTHONPATH=. python scripts/build_retrieval.py  # BM25 + Qwen3 dense, cached, balanced
```
Writes `data/cache/{bm25,dense}_{train,val}.jsonl` + `data/cache/retrieval/*.json` cache.

Flags on constrained GPUs:
- `--dense-device cpu` — force CPU embedding (slow but no VRAM)
- `--dense-batch 4` — small batch for low-VRAM GPUs
- `--no-dense` — BM25 only

Watch the printed `ans:unans` ratios. The script asserts `0.1 < ans_rate < 0.95` per split; if it fires, debug the gold-passage string normalization in `_hotpot_row_to_sample`.

### 3. First R0+GRPO run (Task 2.3 — Week 2 Gate)
```bash
bash scripts/launch_run.sh configs/r0_grpo.yaml                                  # 2-6h GPU
python -m src.eval.evaluate --checkpoint results/<run>/last \
    --split data/cache/dense_val.jsonl --out results/<run>/metrics.json
```
**Gate:** `balanced_accuracy ∈ [0.71, 0.91]` (within 10 points of GRACE's HotpotQA 0.81). If not, HALT; team pair-debugs before Week 3. Record in `docs/log/<date>-week2-gate.md` (copy from template).

### 4. Groq Judge validation (Task 3.1)
```bash
export GROQ_API_KEY=<key from password manager>
# Build 50-sample validation set:
python scripts/make_lj_validation.py                 # (Week 3 — to be written)
# Hand-label the 50 (humans).
python scripts/validate_lj.py                        # Must print agreement ≥ 85%.
```

### 5. Grid runs + audits (Tasks 4.1 + 4.3)
```bash
bash scripts/run_grid.sh must                        # (Week 3 — to be written)
python -m src.eval.evaluate --checkpoint ... --out ...   # per run
python scripts/run_audits.py                             # writes audit.json per run
python scripts/make_comparison_table.py                  # writes docs/results-table.{md,csv}
```

### 6. Report assembly (Task 5.4)
Fill in `docs/report/REPORT.md` + section stubs (`reward-design.md`, `training.md`, `results.md`, `failure-cases.md`). Figures to `docs/figures/`.

---

## Local sanity check (any laptop with CUDA)

Prove the full pipeline (data → prompt → generate → parse → score) works end-to-end against the base Qwen3-0.6B model:

```bash
python scripts/local_sanity.py --n 3      # fast: 3 samples, 37s each on RTX 4050
python scripts/local_sanity.py --n 20     # fuller baseline
python scripts/local_sanity.py --device cpu --n 3   # if no CUDA
```

Output lands in `results/local_sanity/<timestamp>/`. Expect low EM (untrained base model) — pipeline health is confirmed by exit code 0.

---

## Tests

```bash
pytest -q -m "not slow"   # 159 fast tests (~6s)
pytest -q                 # +1 slow dense-retriever test (~1 min, model download first run)
pytest tests/test_r1.py -v  # single file
```

TDD convention: every new reward/metric/loader gets failing-first tests. See `src/rewards/r0_grace.py` + `tests/test_r0.py` as the canonical example.

---

## Where to go next

- **If you've never seen this project:** read `docs/STATUS.md`, then `docs/README.md` for what each doc covers, then this README.
- **If you're ready to execute:** `docs/team.md` → fill it. Then push to a remote, send clone URL to teammates, schedule the walking-skeleton session.
- **If you want to extend a reward:** read `docs/rewards.md`, then `src/rewards/r0_grace.py`, mimic the (config dataclass, pure function, `(reward, parts)` return) pattern.
- **If you want to extend the eval:** `src/eval/evaluate.py` runs the model; `src/eval/metrics.py` + `src/eval/judge.py` compute per-metric scores; `src/eval/aggregate.py` collects across runs.

---

## Troubleshooting cheat sheet

| Symptom | Likely cause | Fix |
|---|---|---|
| `AttributeError: module 'torch' has no attribute 'accelerator'` | `transformers 5.x` installed over `torch 2.5` | `pip install "transformers>=4.44,<5"` (already pinned in pyproject) |
| `ImportError: cannot import name 'BucketNotFoundError'` | `datasets 5.x` over `huggingface_hub 0.x` | `pip install "datasets>=2.20,<5"` (already pinned in pyproject) |
| `Feature type 'List' not found` | `datasets < 4` loading newer dataset metadata | `pip install "datasets>=4,<5"` |
| `ModuleNotFoundError: No module named 'src'` running a script | script missing `sys.path.insert` | run as `PYTHONPATH=. python scripts/<x>.py` |
| `CUDA out of memory` during dense retrieval | Qwen3-Embedding batch too big for VRAM | `python scripts/build_retrieval.py --dense-batch 4` or `--dense-device cpu` |
| Walking skeleton rejects config field | verl API drift from GRACE's pinned commit | Read error, patch YAML, iterate; record in `docs/log/<date>-skeleton-run.md` |
| Week 2 Gate `balanced_accuracy` out of [0.71, 0.91] | Prompt drift, wrong LoRA rank, LR too high, path collapse | See `docs/log/TEMPLATE-week2-gate.md` diagnostic checklist |

---

## Credits

Project team: MSML635 Group 5 (Members 1, 2, 3 — assignment in `docs/team.md`).
Builds on GRACE (Zhao et al. 2026) + verl + Qwen3 + HotpotQA + QASPER.
