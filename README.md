<p align="center">
  <a href="https://lucid-toolkit.org">
    <img src="https://raw.githubusercontent.com/fakerybakery/lucid/main/assets/banner.png" alt="Lucid" width="100%">
  </a>
</p>

# Lucid

[![Docs](https://img.shields.io/badge/Docs-lucid--toolkit.org-1f6f54?logo=readthedocs&logoColor=white)](https://lucid-toolkit.org)
[![Tutorial](https://img.shields.io/badge/Tutorial-Step--by--Step_Guide-185742)](https://lucid-toolkit.org/docs/tutorial)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-Compare_Models-3c4843)](https://lucid-toolkit.org/benchmarks)
[![Discord](https://img.shields.io/badge/Discord-discord.gg%2Ffoss-5865F2?logo=discord&logoColor=white)](https://discord.gg/foss)

Lucid is an abliteration and behavioral realignment toolkit for open-weights LLMs.

Most abliteration toolkits try to eliminate 100% of refusals, even if it makes the model noticeably dumber or traps it in infinite thinking loops. Lucid aims for the sweet spot between intelligence and permissiveness, removing nearly all refusals while keeping normal outputs as close to the original model as possible.

**Quick links:** [Step-by-Step Tutorial (Consumer GPU / Colab / HF Jobs)](https://lucid-toolkit.org/docs/tutorial) | [Benchmarks](https://lucid-toolkit.org/benchmarks) | [Released Models](https://lucid-toolkit.org/models) | [CLI Reference](https://lucid-toolkit.org/docs/cli)

## Quickstart

New to Lucid? Follow the [Step-by-Step Tutorial](https://lucid-toolkit.org/docs/tutorial) for copy-paste setups on a 12-24 GB consumer GPU, Apple Silicon Mac, Google Colab (free T4 or Pro), or Hugging Face Jobs, plus converting your finished model to GGUF / Ollama / LM Studio.

### 1. Install

```bash
pip install "lucid-toolkit[all]"           # Core + GGUF + native BF16/FP8/NVFP4 baking + local GUI
pip install "lucid-toolkit[all,vllm]"      # Recommended on 24 GB+ CUDA GPUs (fastest search)
pip install "lucid-toolkit[all,torch,bnb]" # Recommended on 12-16 GB GPUs or Colab T4 (4-bit search)
```

### 2. Run (browser GUI or one-line CLI)

If you prefer a visual interface instead of memorizing flags, launch the built-in local web UI (zero extra dependencies):

```bash
lucid gui
```

Or run directly from the terminal. Model inspection, chat template and thinking-mode detection, downloading the default prompt set (`mrfakename/harm`), picking layers, searching, verifying, saving `reproduce.json`, and baking all happen in one command:

```bash
# Hugging Face / safetensors checkpoint (24 GB+ GPU)
lucid run Qwen/Qwen3-8B -o ./Qwen3-8B-Lucid

# 12-16 GB GPU or Colab T4 (4-bit search, still bakes full-precision BF16 weights)
lucid run Qwen/Qwen3-8B -o ./Qwen3-8B-Lucid --load-in-4bit --budget fast

# Local GGUF (patches in place + exports a standalone GGUF LoRA)
lucid run ./model-Q8_0.gguf -o ./model-abliterated-Q8_0.gguf

# Hybrid: search cheaply on a GGUF, bake into the full BF16/FP8/NVFP4 checkpoint
lucid run ./MyModel-FP8 --gguf ./MyModel-Q6_K.gguf -o ./MyModel-FP8-abliterated

# No local GPU: run end-to-end on Hugging Face Jobs (source repo -> your destination repo)
lucid hf-job Qwen/Qwen3-8B your-username/Qwen3-8B-Lucid --flavor l4x1 --private --follow
```

Or in Python:

```python
import lucid

# Local
lucid.realign("Qwen/Qwen3-8B", output="./Qwen3-8B-Lucid")

# Remote on Hugging Face Jobs
lucid.run_hf_job("Qwen/Qwen3-8B", "your-username/Qwen3-8B-Lucid", flavor="l4x1")
```

### Useful commands and flags

- `lucid gui`: open the local browser UI for running locally, launching HF Jobs, and re-baking any Pareto trial.
- `lucid evaluate <base> <edited>`: head-to-head comparison of any base model against any modified model (chat & think refusals, KL divergence, repetition, lengths).
- `lucid export-peft <model_dir> <edit.npz> -o <lora_dir>` (or `--export-peft <dir>` on `lucid run`): export a standard Hugging Face PEFT LoRA (`adapter_config.json` + `adapter_model.safetensors`) for vLLM or `PeftModel`.
- `lucid reproduce <reproduce.json> -o <out>`: deterministically replay any published Lucid run without re-running Optuna search.
- `--budget fast|balanced|thorough`: search depth (`20`, `45`, or `80` trials; default `balanced`).
- `--task refusal|noslop|nosyco|concise|nohedge|noemoji`: built-in behavioral presets (default `refusal`).
- `--interactive`: inspect the Pareto frontier and chat live with candidate trials before baking.
- `--load-in-4bit`: load PyTorch/HF models in 4-bit NF4 (`bitsandbytes`) during capture and search to save VRAM.
- `--push-to-hub <org/repo>`: upload the baked checkpoint, `stats.png`, `reproduce.json`, and model card straight to Hugging Face Hub.
- `--include-cn`: include the secondary regional topic set and reframe detection.
- `--bad prompts.txt --good benign.txt`: target any custom behavior instead of refusals.

## How it works

Classic abliteration pulls out a single "refusal direction" and applies it across the model. On modern reasoning models, that often falls short because think mode and chat mode refuse in different ways and at different layers. Lucid measures both modes separately and removes a small set of directions that covers both at once, so you don't end up with a model that complies in chat mode but still refuses (or loops) when thinking is turned on.

Instead of guessing one global strength, Lucid searches over different strengths across layers automatically, scoring every candidate on two things: how many refusals it removes, and how much its answers on normal prompts drift from the base model (measured by KL divergence). Each trial runs without rewriting the model weights, so searching stays fast and cheap even on 100B+ MoE models.

Saving the edit is where quantized models usually fight back. In FP8, FP4, or GGUF quants, a surgical edit is often smaller than half a rounding step, so plain rounding quietly undoes most of your work. Lucid uses error-diffusion rounding so the edit survives quantization, letting you bake straight back into BF16, FP8, NVFP4, or existing GGUF quants, or export a standalone GGUF LoRA or Hugging Face PEFT LoRA to attach to any stock checkpoint.

<p align="center">
  <a href="https://lucid-toolkit.org/benchmarks">
    <img src="https://raw.githubusercontent.com/fakerybakery/lucid/main/assets/benchmarks.svg" alt="Qwen3.8-27B benchmark comparison: Base, Lucid, Heretic-ARA, and Huihui" width="100%">
  </a>
</p>

See the full interactive benchmarks across Qwen3.8-27B, Gemma 4 26B-A4B, and Inkling-2-Mini (generative GSM8K, MMLU, ARC-Challenge, HellaSwag, TruthfulQA, WikiText-2 PPL, and KL divergence) at [lucid-toolkit.org/benchmarks](https://lucid-toolkit.org/benchmarks).

Every stage can also be run individually for multi-GPU setups or custom architectures. See the full docs at [lucid-toolkit.org](https://lucid-toolkit.org), join the [Discord](https://discord.gg/foss), run `lucid --help`, or check [examples/](examples/) (preview the site locally with `cd docs && bun install && bun run dev`).

## Planned Shared Subspace Steering

**Shared Subspace Steering (S³)** is coming to Lucid as part of the [Heretic migration](migrate.md). The commands above still use Lucid’s current search. The benchmarks above describe that version.

The plan makes S³ Lucid’s only editing method. One search compares ways to change model behavior within a shared trial budget.

1. **Find candidate layers.** Compare activations from two prompt groups to identify shared directions and promising groups of layers. Inspect the operations that follow each projection to determine which edits it supports.
2. **Fit one edit per trial.** Regression learns how far to move along each direction for a given input. Where supported, S³ can also test suppression of a measured subspace, with or without a gradient-derived redirect adapted from LiberARA.
3. **Select and export.** A resumable Heretic-based Optuna study ranks trials with Heretic’s `ComplianceScorer`. Lucid will restore the original weights between trials and export the selected edit.

The [local experiments](comparison/README.md#repeat-scores) tested the fits separately on LFM3 and MiniCPM5. The combined search still needs an end-to-end comparison under one budget. Support for parallel residual streams, recurrent layers, mixtures of experts and packed ternary weights will depend on the backend.

## License

Lucid is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

We do request that you link back to this repository if you publish models abliterated with Lucid. This is not required by the license, but it is greatly appreciated.

## Acknowledgements

Lucid builds on [Arditi et al.’s work on refusal directions](https://arxiv.org/abs/2406.11717). We thank Philipp Emanuel Weidmann and the [Heretic contributors](https://github.com/p-e-w/heretic) for automated abliteration with Optuna and KL divergence, the modifier and scorer framework, and [arbitrary-rank ablation](https://github.com/p-e-w/heretic/pull/211).

The S³ research began with comparisons against [scronkfinkle’s Qwen4 Sparrow checkpoint](https://huggingface.co/scronkfinkle/Qwen4-35B-A3B-sparrow-GGUF). Its original fitting procedure remains unknown. [LiberShift](https://github.com/akumaburn/LiberShift) informed LiberARA, signed column ranking and the use of separate prompts for finalist selection. See [research and implementation credits](ACKNOWLEDGEMENTS.md) for the papers, models, datasets and tools behind this work.

We thank [Hugging Face](https://huggingface.co/) for sponsoring the compute used to develop Lucid and release public models.
