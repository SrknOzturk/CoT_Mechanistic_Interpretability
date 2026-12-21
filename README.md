# Mechanistic Interpretability of CoT via Sequential Activation Patching

This repository contains the implementation and experiment scripts for the paper **“Mechanistic Interpretability of CoT via Sequential Activation Patching.”** The project studies how activations produced during Chain-of-Thought (CoT) generation influence a model's final-answer computation.

## Overview

The method has three main stages:

1. **Sequential single-head localization.** For each generated CoT token position, patch each attention head's clean-run activation (`hook_z`) individually into the matched No-CoT execution at the final-answer position. Evaluate each intervention against the clean CoT reference.
2. **POS-guided selection and joint patching.** Group token-level results by part-of-speech (POS) category. For each metric, select high-scoring heads within each category, deduplicate repeated layer–head pairs while retaining the strongest individual score and its associated source activation, and jointly patch the resulting set.
3. **Mean ablation.** Replace selected heads throughout generation with their dataset-level mean No-CoT activations. Compare accuracy with the unablated baseline and an equally sized random-head control, using the same replacement rule for random heads.

The mean for each layer and head is computed over all questions in the evaluated selection, using the activation at the first token generated after each No-CoT prompt. The same mean vector is applied at every processed token position; each question contributes equally.

The main `normal` run scans generated CoT positions before the answer trigger; the final prompt token and the trigger itself are excluded. For each selected head, the joint patch uses its best-scoring source token within the selected POS category.

Generation is limited to at most 256 new tokens per trajectory, including reasoning and answer tokens; the prompt is not part of this limit. Ablation baselines and interventions use the same limit. Runs that do not reach or finish an answer within the budget may be incomplete. Patching and ablation checkpoints are separated by generation budget.

A **Random Activation Patching** control uses a distinct random activation matrix for every reasoning-token position. For each position, every layer/head candidate is patched and scored separately. Candidates are ranked by the requested metric; selection skips repeated heads and continues until it matches the unique head count from the corresponding normal patching result. The selected head receives the random vector from the position where it achieved its best-ranked score. Seeds form one continuous stream across examples, starting at 1 and advancing by each example's token-level trace length from the normal result file. Therefore, the normal patching result is required before the random run.

The two main metrics are **Jensen–Shannon divergence (JSD)** and **Margin Recovery Ratio (MRR)**. Lower JSD and higher MRR indicate stronger alignment with the clean CoT reference. In result filenames, the implementation uses `margin` for MRR.

## Models and tasks

The main paper evaluates three base models and three reasoning tasks.

| Model key | Model | Notes |
|---|---|---|
| `qwen2.5-0.5b` | Qwen2.5-0.5B | Base model |
| `olmo2-1b` | OLMo-2-0425-1B | Base model |
| `llama3.2-1b` | Llama-3.2-1B | Base model |

| Dataset key | Task |
|---|---|
| `svamp` | Arithmetic word problems |
| `bigbench_boolean_expressions` | BIG-bench Boolean Expressions |
| `bigbench_web_of_lies` | BIG-bench Web of Lies |


The default prompt template is `step_by_step`, which uses a one-shot demonstration and an explicit CoT cue on the clean side. The alternative `plan_solve_plus` template is intended for SVAMP experiments; `qa1shot` is retained for reproduction checks.

## Repository structure

```text
.
├── data/
│   ├── raw/                    # Source datasets
│   └── processed/              # Curated examples and candidate pools
├── experiments/
│   ├── run_parallel.py         # Main patching + optional automatic ablation driver
│   ├── run_patchings.py        # Patching implementations and CLI
│   ├── run_ablation_parallel.py# Standalone ablation for completed patching runs
│   ├── run_ablations.py        # Sequential ablation runner
│   ├── run_k_pipeline.py       # Resume-safe k-sensitivity workflow
│   ├── rescore_k_sweep.py      # Re-score saved token-level results at different k
│   ├── run_queue.py            # Run a queue of experiments
│   └── report_statistics.py    # Statistical summaries
├── src/
│   ├── models.py               # Model registry
│   ├── tasks.py                # Dataset/task registry and answer parsing
│   ├── templates.py            # Matched CoT and No-CoT prompt templates
│   ├── patching.py             # Activation-patching hooks
│   ├── patching_pipelines.py   # Token-wise scoring and joint patching
│   ├── ablation.py             # Mean-ablation implementation
│   ├── metrics.py              # JSD and MRR calculations
│   ├── analysis.py             # Statistical analysis
│   └── visualization.py        # Heatmap plotting
├── prepare_dataset.py          # Build curated datasets and candidate pools
└── requirements.txt
```

## Installation

Use Python 3.10 or newer. A CUDA-capable GPU is recommended for the full activation-patching sweeps.

```bash
git clone https://github.com/SrknOzturk/CoT_Mechanistic_Interpretability.git
cd CoT_Mechanistic_Interpretability

python -m venv .venv
```

Activate the environment, then install dependencies:

**Linux/macOS**
```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The Llama-3.2-1B checkpoint is gated. Accept its Hugging Face access terms and authenticate before running it:

```bash
hf auth login
```

## Prepare the datasets

The repository includes the source files and prebuilt BIG-bench source splits used by the preparation script. Run:

```bash
python prepare_dataset.py
```

To prepare only one task:

```bash
python prepare_dataset.py --only svamp
python prepare_dataset.py --only bigbench_boolean_expressions
python prepare_dataset.py --only bigbench_web_of_lies
```

The script writes the curated data and candidate pools under `data/processed/`. Candidate pools are larger than the target sample count so examples whose CoT generation never reaches the answer anchor can be replaced.

## Run the main experiments

A basic run for one model and one task:

```bash
python experiments/run_parallel.py \\
  --model qwen2.5-0.5b \\
  --dataset svamp \\
  --target-n 64 \\
  --workers 1
```

Use the following dataset keys for the main paper:

```text
svamp
bigbench_boolean_expressions
bigbench_web_of_lies
```

Repeat the command for each model–dataset combination. The available model keys are `qwen2.5-0.5b`, `olmo2-1b`, and `llama3.2-1b`.

By default, `run_parallel.py` runs both the standard Sequential Activation Patching experiment (`normal`) and the Random Activation Patching control (`random`). After those finish, it scores the best single-position head sets from the normal heatmaps, then runs fixed-vector CoT activation steering (alpha 0.5) for normal and best-position JSD/MRR selections. Mean ablation follows for normal, random activation, and best-position selections. Steering runs only for attention-head experiments; MLP runs skip it. These post-patching stages can be disabled with `--no-ablation`. The random-activation run uses the matching standard-run outputs, so run the default workflow or complete the `normal` run before requesting `random` by itself.

Each mean-ablation condition reports both a global-random-head control and a layer-matched random-head control, alongside the selected-head ablation. Both controls replace their sampled heads with the same dataset-level mean activations. Each patching result JSON record, mean-ablation CSV row, and steering result JSON record includes `experiment_elapsed_seconds`, the measured wall-clock duration for that experiment stage. Patching records share the duration of the complete patching run; each ablation condition and the steering run are timed separately.

Useful options:

| Option | Purpose |
|---|---|
| `--target-n 64` | Target number of successfully patched examples; skipped examples can be replaced from the reserve pool. |
| `--n N` | Restrict the candidate pool to its first `N` rows before selecting the target and reserve examples. |
| `--heads-per-pos 3` | Number of candidates retained per POS category; the main paper uses `k = 3`. |
| `--global-top-k K` | Optionally cap the final joint intervention to the best `K` distinct selected units. |
| `--no-ablation` | Run patching without the automatic CoT/No-CoT mean-ablation stage. |
| `--workers N` | Number of worker processes. Start with `1` if GPU memory is limited. |
| `--gpu-total-gb GB` | Supply total GPU memory when automatic worker sizing cannot detect it. |
| `--max-steps N` | Maximum CoT token positions scanned per example. |
| `--ablation-max-new-tokens N` | Generation budget for ablation runs. |
| `--fresh` | Discard checkpoints for the requested run and start it from scratch. |
| `--dry-run` | Print the execution plan without loading the model or spawning workers. |

The runner checkpoints progress by example and resumes when the same command is rerun. If a worker encounters CUDA out-of-memory, the parallel runner retries pending work with fewer workers.

### Outputs

Patching outputs are written to `results/`. The default combined runs produce separate files for each metric, for example:

```text
results/
  qwen2.5-0.5b__svamp__step_by_step__normal__margin.json
  qwen2.5-0.5b__svamp__step_by_step__normal__jsd.json
  qwen2.5-0.5b__svamp__step_by_step__random__margin.json
  qwen2.5-0.5b__svamp__step_by_step__random__jsd.json
  ablation/
    ...
```

The `margin` suffix corresponds to MRR in the paper. Ablation CSVs and checkpoints are stored under `results/ablation/` and `results/checkpoints/`, respectively.

## Additional paper experiments

### CoT activation steering toward No-CoT

`experiments/run_cot_activation_steering.py` evaluates CoT generation only. It runs automatically inside `run_parallel.py` after the normal patching/head-selection stage and before mean ablation; it can also be run directly for reselected legacy outputs.
For each question and each JSD/MRR-selected head, it adds
`0.5 * (z_nocot_first_generated - z_cot_selected_source)` at each generation
step. The first intervention is at the last prompt position, which predicts
the first generated token. The script regenerates and checks the clean CoT
trace against saved token IDs; incompatible or over-budget traces are not
silently reused. An unsteered CoT baseline and the two steered conditions are
recorded separately. It accepts both normal outputs and the reselected JSONs:

```bash
python experiments/run_cot_activation_steering.py \
  --jsd results/reselected/qwen_svamp/reselected_jsd.json \
  --margin results/reselected/qwen_svamp/reselected_margin.json \
  --model qwen2.5-0.5b --dataset svamp --output-dir results/steering
```

### Reuse legacy token-level heatmaps for ablation

For older normal results containing per-token `hm_matrix` values, reselect heads
without rerunning the full sweep. Supply the matching JSD and margin JSON files:

```bash
python experiments/reselect_legacy_heads.py \
  --jsd path/to/old_normal_jsd.json \
  --margin path/to/old_normal_margin.json \
  --output-dir results/reselected/qwen_svamp --heads-per-pos 3
```

This writes `reselected_jsd.json` and `reselected_margin.json`. Each contains
filtered token scores and new head selections, but no recomputed joint-patching
metrics. Source files are unchanged. Run ablation for each metric separately:

```bash
python experiments/run_ablation_parallel.py --model qwen2.5-0.5b --dataset svamp \
  --metric jsd --results-file results/reselected/qwen_svamp/reselected_jsd.json \
  --output-stem reselected_qwen_svamp_jsd --workers 1
python experiments/run_ablation_parallel.py --model qwen2.5-0.5b --dataset svamp \
  --metric margin --results-file results/reselected/qwen_svamp/reselected_margin.json \
  --output-stem reselected_qwen_svamp_margin --workers 1
```

Use a separate output directory and output stems for each model and dataset.
Old results are not automatically treated as new-policy k-sweep results.

The following commands correspond to experiments beyond the default sequential/random activation-patching workflow. Each command uses the repository's current script and argument names.

### Direct-Equation ablation (SVAMP only)

The Direct-Equation condition is an **ablation condition**, not a separate head-localization algorithm. It evaluates the selected heads when the prompt is built from the equation representation. The processed SVAMP data must contain the `Equation` column.

To run sequential and random-activation patching and include Direct-Equation in the automatic ablation stage:

```bash
python experiments/run_parallel.py \
  --model qwen2.5-0.5b \
  --dataset svamp \
  --template step_by_step \
  --target-n 64 \
  --experiments normal random \
  --equation-ablation \
  --workers 1
```

If patching results already exist and only the ablation needs to be run again, use:

```bash
python experiments/run_ablation_parallel.py \
  --model qwen2.5-0.5b --dataset svamp \
  --template step_by_step --experiment normal --metric both \
  --equation-ablation --workers 1
```

The second command uses the existing `normal` result files. Use `--experiment random` instead if you want to ablate heads selected by the Random Activation Patching control.

### Plan-and-Solve+ prompt condition (SVAMP only)

To run the same pipeline with the Plan-and-Solve+ CoT prompt, set `--template plan_solve_plus`. Its outputs are stored separately from `step_by_step` results.

```bash
python experiments/run_parallel.py \
  --model qwen2.5-0.5b \
  --dataset svamp \
  --template plan_solve_plus \
  --target-n 64 \
  --experiments normal random \
  --workers 1
```

This command runs the standard and random-activation patching experiments, followed by the default CoT/No-CoT ablation stage. It does not overwrite the `step_by_step` results.

### Cross-example activation patching (fixed configuration)

The cross-example experiment uses a donor question's CoT activations to intervene on a different target question's No-CoT execution. The script is intentionally fixed to Qwen2.5-0.5B, SVAMP, `step_by_step`, 32 target questions, and `k=3` heads per POS category. It runs both MRR and JSD and then runs CoT/No-CoT ablations for the cross-selected heads.

First validate the donor–target pairing without loading the model:

```bash
python experiments/run_cross_svamp_qwen.py --plan-only
```

Then run the complete GPU experiment:

```bash
python experiments/run_cross_svamp_qwen.py --device cuda
```

The outputs and checkpoints are written to `results/cross/` by default. This script does not accept arbitrary model or dataset arguments; change its constants in `experiments/run_cross_svamp_qwen.py` only if you intentionally want a different experiment configuration.

### k-sensitivity analysis

The k-sweep reuses saved token-level results to evaluate selection budgets from 1 to 30 without repeating the full localization sweep. First run the preparation stage:

```bash
python experiments/run_k_pipeline.py prepare \
  --model olmo2-1b --dataset svamp \
  --workers 1 --gpu-total-gb 48
```

Inspect the results under `results/k_sweep/`, then run the completion stage with the chosen MRR and JSD budgets. The values below are examples and should be replaced with those chosen from your sweep:

```bash
python experiments/run_k_pipeline.py complete \
  --model olmo2-1b --dataset svamp \
  --margin-k 6 --jsd-k 15 \
  --workers 1 --gpu-total-gb 48
```

The completion stage creates the matching Random Activation Patching controls and runs ablation for the selected head sets.

### MLP-level interventions

The repository also supports an exploratory MLP-level variant, where an MLP output at a layer is treated as the intervention unit instead of an attention head. Run the held-out SVAMP pilot over several global layer budgets:

```bash
python experiments/run_queue.py mlp-k-pilot --ks 1 2 3 4 5 --workers 1
python experiments/summarize_mlp_k_pilot.py
```

After choosing a budget, run the full MLP experiments. Replace `3` with the budget selected from the pilot:

```bash
python experiments/run_queue.py mlp-full --k 3 \
  --models qwen2.5-0.5b olmo2-1b llama3.2-1b \
  --datasets svamp bigbench_boolean_expressions bigbench_web_of_lies \
  --workers 1
```

MLP results are saved separately from attention-head results and should not be combined with the main head-based results.

### Statistical reporting script

The repository includes `experiments/report_statistics.py` for bootstrap confidence intervals, paired comparisons, and related analyses of the **legacy result-file layout**. It expects `multi_head_patching_with_jsd_results.json`, `multi_head_cross_patching_with_jsd_results.json`, and `random_patching_jsd_results.json` under the supplied results directory:

```bash
python experiments/report_statistics.py --results-dir results --n-boot 10000 --seed 42
```

The current `run_parallel.py` pipeline writes model/dataset/template-specific filenames (for example, `<model>__<dataset>__<template>__normal__jsd.json`). These are not automatically renamed to the legacy filenames, so the report script will only analyze the intended data if those expected files exist.

## Reproducibility notes

- Use the same model, dataset, template, target count, generation budget, and decoding options when comparing standard and random-activation runs.
- Some base-model generations may fail to reach the final-answer anchor within the token budget. These are recorded as skipped; the runner can draw replacements from the candidate reserve pool.
- `--repetition-penalty` and `--no-repeat-ngram-size` are available for tasks where base models repeat text instead of reaching the answer anchor. They are off by default.
- The repository contains additional task and exploratory experiment code beyond the main paper workflow. The commands above describe the primary three-model, three-task evaluation.

## Scope and limitations

The experiments use small base models and a bounded set of reasoning tasks.
Scores are measured at the first token of the final-answer span. POS categories
are a reproducible grouping heuristic, not a direct annotation of a head's
computational role. Conclusions should therefore be read as evidence that the
selected components carry causally relevant CoT-conditioned information in this
setting, not as a complete account of how a model reasons.
