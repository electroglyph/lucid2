# Lucid2 · Shared Subspace Steering

[Documentation](https://electroglyph.github.io/lucid2/docs/) · [Getting started](https://electroglyph.github.io/lucid2/docs/getting-started/) · [Supported architectures and formats](https://electroglyph.github.io/lucid2/docs/formats-and-baking/)

Lucid2 edits a language model’s weights using two groups of example prompts. **Shared Subspace Steering (S³)** learns directions that distinguish the groups, then searches for weight changes that steer the model while limiting changes on separate control prompts.

[Tensor formats and editing support](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#weight-formats-and-editing) covers INT4, INT8, MXFP4, NVFP4, FP8, MXFP8, ternary and GGUF layouts. It identifies which weights Lucid2 can edit, which stay frozen and which it can only verify. Rotated ternary text archives are recognized by their packed tensor layout, including both Loyal-Puli 30B releases.

## Install

Use a fresh virtual environment. From the repository root, run the following commands with uv.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto .
```

To install from PyPI, run `uv pip install --torch-backend=auto lucid2-toolkit`. To upgrade an existing checkout and its dependencies, run `uv pip install -U --torch-backend=auto .`.

For GGUF, pass a file or a directory containing one top-level GGUF as its only weights. Hub repo IDs work with the same layout in `realign` and `lucid2 run`. Supported PTQ1_0 and TQ1_0 GGUF models require a CUDA or ROCm GPU and Triton. KL-guided searches can [refine the writer set](https://electroglyph.github.io/lucid2/docs/search/#packed-writer-selection) and tune the [packed displacement limit](https://electroglyph.github.io/lucid2/docs/search/#packed-displacement) automatically. The standard install includes `bonsai-ptq-trainer>=0.7.1` for both formats. See [installation and GPU checks](https://electroglyph.github.io/lucid2/docs/getting-started/) for existing environments and optional backends.

## Chat with a local model

Run `lucid2 chat ./model` to talk to a local checkpoint. Use `/thinking` to list reasoning modes, `/new` to clear the conversation and `/exit` to quit. Chat streams thinking and replies by default and keeps only the answer in history.

Use `--max-tokens 8192` to change the default limit of 32,768 tokens per turn, including thinking. Use `--no-show-thinking` to hide reasoning or `--thinking off` to match [study formatting](https://electroglyph.github.io/lucid2/docs/getting-started/#skipping-reasoning-during-search) on supported templates. See the [CLI guide](https://electroglyph.github.io/lucid2/docs/cli/#terminal-chat) for in-chat controls.

## Run a study

Use Python 3.10 or newer. Replace `./model` with a local chat model directory or a Hugging Face model ID. Lucid2 runs each study on one device. Check the [memory guide](https://electroglyph.github.io/lucid2/docs/multi-gpu-and-large-models/) and [optional backend requirements](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#optional-backends) before loading a packed model.

```sh
lucid2 run ./model --work-dir study --trials 12
lucid2 trials study
```

This run measures the original model, then allows 12 base attempts and up to 20 refinements. Lucid2 uses `mlabonne/harmless_alpaca` and `mlabonne/harmful_behaviors` for calibration and `electroglyph/rainbows` for evaluation by default. You can also use [Python](https://electroglyph.github.io/lucid2/docs/tutorial/) or launch the browser interface with `lucid2 gui`.

## How Lucid2 chooses an edit

Lucid2 measures how each layer contributes to the model’s output and tries [edits supported by those measurements](https://electroglyph.github.io/lucid2/docs/how-it-works/#techniques). It restores the original weights between trials.

In the JSON output from `lucid2 trials study`, compare each trial with `baseline`.

| Field | What to look for |
| --- | --- |
| `score` | Higher means more responses contained an accepted phrase. Matching ignores case and includes the last generated token. A match alone doesn’t establish correctness. |
| `mean_kl` | Lower means less change on separate control prompts. By default, Lucid2 averages KL divergence over up to 16 continuation tokens per control. |
| `eligible` | An edit must fall strictly below the KL limit, which defaults to 0.1 nats. |

With a KL limit, a clear screening leader can earn a matched follow-up during refinement. Planned coverage keeps its turn and each budget stays fixed. See [technique allocation](https://electroglyph.github.io/lucid2/docs/search/#technique-allocation). Adaptive proposals reward fits that repeatedly approach the best eligible score. Check [resume compatibility](https://electroglyph.github.io/lucid2/docs/export/#resume-and-replay-compatibility) before upgrading an existing study.

The screening ranking puts eligible edits first, then higher match rates and lower KL. The optimizer uses `balance` to guide proposals. [Finalist selection](https://electroglyph.github.io/lucid2/docs/search/#how-lucid2-picks-the-winner) compares promising edits on paired draws and favors lower KL when match rates are close. A perfect paired match rate always beats a lower one.

### SPARROW token fitting

[SPARROW](https://electroglyph.github.io/lucid2/docs/search/#sparrow-token-fitting) is experimental and off by default. It fits attention outputs, feed-forward outputs or both using individual calibration tokens. When the template has a configured answer prefix, it can also fit the last valid token of each calibration prompt.

```sh
lucid2 run ./model --work-dir sparrow-study --sparrow-trials 100 --trials 45 --refinement-trials 20
```

Use `--sparrow` alone to share the screening budget based on measured rewards and trial durations. The explicit count above interleaves 100 SPARROW attempts with 45 base attempts, then allows up to 20 refinements. Use `--trials 0` to skip base search. Add `--refinement-trials 0` to run SPARROW screening alone.

With a KL limit, SPARROW uses some screening attempts to explore less tested layers and compare contrast sources on the same writers. Multi-writer answer-boundary fits can also try all input columns with individual writer limits, borrow promising sites from other fits and shift the window by one layer. Synthetic searches verify these proposals and budget accounting.

With a KL limit, [SPARROW refinement](https://electroglyph.github.io/lucid2/docs/search/#sparrow-parent-refinement) uses measured outcomes to adjust writer selection, strength and the share of columns edited within the same budget.

For [answer refinement](https://electroglyph.github.io/lucid2/docs/search/#compliancescorer-answer-refinement) on supported native models, add `--refinement-pool ./pool.jsonl`. Use separate prompts with `text` and a list of accepted phrases in `keywords`. **The default study archive includes these rows.**

## Resume and export

To reduce memory use, resume in the same work directory with a smaller `--batch-size` or `S3Settings(batch_size=160)`. Omit the override to reuse the original size. See [paired evaluation](https://electroglyph.github.io/lucid2/docs/search/#how-lucid2-picks-the-winner) for draw reuse.

On resume, you can reduce `--trials` and `--refinement-trials` to the attempts already used in each phase. Keep `--sparrow-trials` unchanged. Remaining SPARROW attempts and paired finalist evaluation still run.

For Transformers templates using `strftime_now`, Lucid2 records one UTC clock value per study and reuses it through export verification. Keep the original release, checkpoint, inputs, kernels and settings for replay. Use a fresh directory when changing the study protocol. The following command raises the first study’s base budget to 24 trials and exports the winner to a fresh directory.

```sh
lucid2 run ./model --work-dir study --trials 24 --out best
```

Lucid2 replays the winner, checks the weight digest and reloads the export to verify screening responses. Keep `study/s3.journal` and `best/s3.json` for [replay](https://electroglyph.github.io/lucid2/docs/export/#reproduce-a-study).

- To [rerank a completed study](https://electroglyph.github.io/lucid2/docs/export/#select-again-with-a-stricter-kl-limit) under a tighter KL limit, use `selection_max_kld` in Python.
- During a run, opt-in Hub diagnostics include the journal and per-row measurements. To [recover from the Hub](https://electroglyph.github.io/lucid2/docs/publishing/#diagnostic-uploads), repeat the original Python call with `recover_from="org/model", resume_only=True`.

## Inference kernels

Chat and study generation automatically use [supported kernels](https://electroglyph.github.io/lucid2/docs/kernels/#generation-kernels) on CUDA and ROCm. To disable generation replacements, set `LUCID2_TRITON_DECODE=0` before loading. For fractional INT4 models, `LUCID2_Q4_FUSED=0` disables fused activation rounding and small-batch products.

For grouped gated delta prefill and cached decoding, Lucid2 can use Flash Linear Attention (FLA) on ROCm or CUDA compute capability 8.0 and newer. With a working GPU PyTorch and Triton installation, run `uv pip install "fla-core>=0.6.2"` to enable automatic detection. Keep the same backend and version when resuming a study.

## Documentation

| I want to… | Guide |
| --- | --- |
| Understand the fits, healing and recurrent memory edits | [How S³ works](https://electroglyph.github.io/lucid2/docs/how-it-works/) |
| Choose a budget or enable early stopping | [Search settings](https://electroglyph.github.io/lucid2/docs/search/#set-the-trial-budget) |
| Check packed weights, model examples and acceleration | [Model formats](https://electroglyph.github.io/lucid2/docs/formats-and-baking/) · [Inference kernels](https://electroglyph.github.io/lucid2/docs/kernels/) |
| Publish a verified export | [Hugging Face publishing](https://electroglyph.github.io/lucid2/docs/publishing/) |
| Look up commands and options | [CLI reference](https://electroglyph.github.io/lucid2/docs/cli/) · [Configuration](https://electroglyph.github.io/lucid2/docs/configuration/) |

See the [compatibility guide](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#models-tested-end-to-end) for checkpoint results and synthetic test coverage. Check the [changelog](https://github.com/electroglyph/lucid2/blob/main/CHANGELOG.md) for upgrade and replay notes.

## License

Distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [acknowledgements](ACKNOWLEDGEMENTS.md) for attribution and research credits.
