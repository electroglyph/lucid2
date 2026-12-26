# Lucid2 · Shared Subspace Steering

[Documentation](https://electroglyph.github.io/lucid2/docs/) · [Getting started](https://electroglyph.github.io/lucid2/docs/getting-started/) · [Supported architectures and formats](https://electroglyph.github.io/lucid2/docs/formats-and-baking/)

Lucid2 edits a language model’s weights using two groups of example prompts. **Shared Subspace Steering (S³)** learns directions that distinguish the groups, then searches for weight changes that steer the model while limiting changes on separate control prompts.

[Tensor formats and editing support](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#weight-formats-and-editing) covers INT4, INT8, MXFP4, NVFP4, FP8, MXFP8, ternary and GGUF layouts. It identifies which weights Lucid2 can edit, which stay frozen and which it can only verify.

## Install

Use a fresh virtual environment. From the repository root, run the following commands with uv.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto .
```

For PyPI releases starting with 0.16.0, use `uv pip install --torch-backend=auto lucid2-toolkit`. PyTorch, Transformers, search and Hugging Face support install together. Version 0.16.1 added the Bonsai trainer. From 0.16.5, the install also includes TorchVision. Use `uv pip install -U --torch-backend=auto .` to upgrade an existing checkout and its dependencies. Running PTQ1_0 GGUF models requires a CUDA or ROCm GPU and Triton. See [installation and GPU checks](https://electroglyph.github.io/lucid2/docs/getting-started/) for existing environments and optional backends.

## Chat with a local model

Run `lucid2 chat ./model` to talk to a local checkpoint. Chat and study generation automatically use the same [eligible inference kernels](https://electroglyph.github.io/lucid2/docs/kernels/#generation-kernels). The default output limit is 32,768 tokens per turn including thinking. Set it at launch with `--max-tokens 8192` or during chat with `/max-tokens 8192`. Enter `/thinking` to see the available modes, `/new` to start a fresh conversation, or `/exit` to quit. Ctrl+C exits chat even during generation. Chat streams thinking and replies by default. Use `--no-show-thinking` at launch or `/show-thinking off` during chat to hide thinking. Chat keeps only the answer in history and reports load time, token counts and generation speed. The [CLI guide](https://electroglyph.github.io/lucid2/docs/cli/#terminal-chat) covers thinking effort and reply length. Use `--raw-stderr` to see all native diagnostics.

From 0.17.1, [stock principal search](https://electroglyph.github.io/lucid2/docs/search/#stock-principal-search) compares writer and residual directions early when it measures RMS normalization after a writer. Start a fresh study if the principal plan changes.

From 0.17.0, Lucid2 checks whether the template separates assistant messages addressed to the user from private reasoning. For verified recipient headers, use `lucid2 chat ./model --thinking off` to match [study formatting](https://electroglyph.github.io/lucid2/docs/getting-started/#skipping-reasoning-during-search). The default chat mode keeps the template’s own behavior. Start a fresh study if the answer header changes.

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

[Finalist selection](https://electroglyph.github.io/lucid2/docs/search/#how-lucid2-picks-the-winner) compares promising edits on paired draws and favors lower KL when match rates are close.

Version 0.17.3 corrects BF16 [decoder normalization](https://electroglyph.github.io/lucid2/docs/kernels/#decoder-fusions) on wave32 ROCm devices. With Muse-Glimmer-1.5-30B, accelerated and standard generation produced identical responses in a full default evaluation at batch size 32. Start a fresh study for the revised ROCm RMS kernels and replay earlier studies with their original release.

Version 0.16.23 improves [fractional INT4 accumulation](https://electroglyph.github.io/lucid2/docs/kernels/#fractional-q4-inference) on long projections. On ROCm, all 52 Muse-Glimmer-1.5-30B-INT4 blocks were closer to a reference using FP64 projection sums on synthetic inputs. Start a fresh study for the revised fused product. Use the original version to replay an older study.

Version 0.16.22 enables [decoder fusions](https://electroglyph.github.io/lucid2/docs/kernels/#decoder-fusions), [buffered KV cache updates](https://electroglyph.github.io/lucid2/docs/kernels/#dynamic-kv-cache) and [fractional INT4 kernels](https://electroglyph.github.io/lucid2/docs/kernels/#fractional-q4-inference) on compatible ROCm and CUDA devices. ROCm checks used Muse-Glimmer-1.5-30B-INT4 weights and synthetic tensors across all 52 decoder blocks. Floating-point differences can change generated responses. Start a fresh study when switching kernels and use the original release for older studies.

Set `LUCID2_Q4_FUSED=0` before loading to disable fused activation rounding and small-batch INT4 products. Set `LUCID2_TRITON_DECODE=0` to disable generation replacements.

Lucid2 uses fractional INT4 storage protocol 4. In 0.16.18, SPARROW can compare a multi-writer fit with a variant that replays decoded writes through verified RMS normalization. Start a fresh study for affected checkpoints. Very small edits can still round away. Check the signed `projection_gain` for each encoded writer. The loader applies supported activation and KV quantization declared by the checkpoint. CPU checks covered real packed weights and synthetic edits. GPU checks covered selected SPARROW attention fits on the original Muse-Glimmer-1.5-30B-INT4 checkpoint. The [format guide](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#fractional-int4) describes the runtime and validation limits.

### SPARROW token fitting

Version 0.17.4 corrects layer-specific residual fitting and refreshes boundary directions when the decoder or calibration layout changes. Start a fresh study for plans with answer boundary fits. Replay earlier studies with their original release.

Version 0.17.6 reports the estimated remaining movement after rounding and RMS normalization for supported SPARROW answer boundary fits. This diagnostic leaves trial selection and deployed weights unchanged.

[SPARROW](https://electroglyph.github.io/lucid2/docs/search/#sparrow-token-fitting) is experimental and off by default. It uses individual calibration tokens to fit attention outputs, feed-forward outputs or both. For templates with a configured answer prefix, it can also fit the final valid position of each calibration prompt. It competes with the base search under the same scoring rules. [Temporal fitting](https://electroglyph.github.io/lucid2/docs/search/#temporal-sparrow) supports verified BF16 projections alongside frozen packed experts.

```sh
lucid2 run ./model --work-dir sparrow-study --sparrow-trials 100 --trials 45 --refinement-trials 20
```

This interleaves 100 SPARROW attempts with 45 base attempts, then allows up to 20 refinements. Use `--trials 0` to skip base search. Add `--refinement-trials 0` to run SPARROW screening alone.

New SPARROW studies with a KL limit compare gated and ungated fits early, defer sources after repeated misses and size strength increases using measured KL. These proposals spend the existing SPARROW budget. Version 0.17.5 also tests changes to capped boundary fits using paired results. Start a fresh study for [policy 5](https://electroglyph.github.io/lucid2/docs/search/#sparrow-parent-refinement). Use the original release to finish policy 3 or 4 studies.

For [answer refinement](https://electroglyph.github.io/lucid2/docs/search/#compliancescorer-answer-refinement) on supported native models, add `--refinement-pool ./pool.jsonl`. Use separate prompts with `text` and a list of accepted phrases in `keywords`. **The default study archive includes these rows.**

## Resume and export

Keep the original checkpoint, inputs and settings. The following command raises the first study’s base budget to 24 trials and exports the winner to a fresh directory.

```sh
lucid2 run ./model --work-dir study --trials 24 --out best
```

Lucid2 replays the winner, checks the weight digest and reloads the export to verify screening responses. Keep `study/s3.journal` and `best/s3.json` for [replay](https://electroglyph.github.io/lucid2/docs/export/#reproduce-a-study).

- To [rerank a completed study](https://electroglyph.github.io/lucid2/docs/export/#select-again-with-a-stricter-kl-limit) under a tighter KL limit, use `selection_max_kld` in Python.
- During a run, opt-in Hub diagnostics include the journal and per-row measurements. To [recover from the Hub](https://electroglyph.github.io/lucid2/docs/publishing/#diagnostic-uploads), repeat the original Python call with `recover_from="org/model", resume_only=True`.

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
