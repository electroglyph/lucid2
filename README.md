# Lucid2 · Shared Subspace Steering

[Documentation](https://electroglyph.github.io/lucid2/docs/) · [Getting started](https://electroglyph.github.io/lucid2/docs/getting-started/) · [Supported architectures and formats](https://electroglyph.github.io/lucid2/docs/formats-and-baking/)

Lucid2 edits a language model’s weights using two groups of example prompts. **Shared Subspace Steering (S³)** learns directions that distinguish the groups, then searches for weight changes that steer the model while limiting changes on separate control prompts.

## Run a study

Use Python 3.10 or newer. Replace `./model` with a local chat model directory or a Hugging Face model ID. Lucid2 runs each study on one device. Check the [memory guide](https://electroglyph.github.io/lucid2/docs/multi-gpu-and-large-models/) and [optional backend requirements](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#optional-backends) before loading a packed model.

```sh
python -m pip install 'lucid2-toolkit[torch,search,hf]'
lucid2 run ./model --work-dir study --trials 12
lucid2 trials study
```

The first run measures the original model and screens up to 12 edits. By default, Lucid2 downloads calibration prompts from `mlabonne/harmless_alpaca` and `mlabonne/harmful_behaviors` and evaluates on `electroglyph/rainbows`. For the same workflow in Python, follow the [Python tutorial](https://electroglyph.github.io/lucid2/docs/tutorial/).

`lucid2 trials study` prints JSON. Check `baseline`, then compare each trial’s `score`, `mean_kl` and `eligible` flag. You can also run `lucid2 gui` for the browser interface.

Lucid2 reads text-only `glimmer-ternary-v2` archives directly. Synthetic tests cover a standalone causal decoder with explicitly listed shards and a text decoder inside a multimodal model. On Loyal-Puli-30B, a CPU check found 104 candidate writers, restored stock weights and reproduced a controlled edit after export and reload. Synthetic tests cover regression, suppression, redirection, joint, oblique and principal fits on rotated writers. Principal fitting accepts stock calibration, a deployed trial or a compatible LoRA. CUDA checks covered individual projections and a synthetic decoder. On ROCm, checks covered sampled weights and matrix-vector products across all 417 packed projections, incremental decoding with synthetic inputs, and a controlled edit through replay, export and reload. The two-vector Triton path shares tile decoding. Larger GPU batches can reuse decoded BF16 tiles. Set `LUCID2_ROTATED_CACHE_GIB=0` to disable caching. CUDA checks on the full default evaluation panel covered individual joint and oblique edits with residual ridge correction. Full search performance remains unverified. See [packed formats](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#how-packed-weights-are-handled).

## How Lucid2 chooses an edit

Lucid2 measures how each output projection writes into the residual stream. Those measurements determine which [editing techniques](https://electroglyph.github.io/lucid2/docs/how-it-works/#techniques) it can try. Regression learns a mapping from inputs to steering directions. Suppression, redirection and convolution edits address measured leakage. Joint and oblique projection can steer several writers together. Principal fitting estimates a rank-one update per writer from stock calibration, a scored trial or a supplied LoRA. The stock planner ranks windows by held-out calibration responses and tests periodic writer gains alongside uniform gains. On Qwen4-35B-A3B, the supplied-adapter path reproduced all 23 edited weights in a verified run. Other layouts are covered by synthetic tests.

Enable experimental [SPARROW token fitting](https://electroglyph.github.io/lucid2/docs/search/#sparrow-token-fitting) with `--sparrow` or `S3Settings(sparrow=True)`. It runs 100 extra attempts before the base search when eligible. Set the count directly with `--sparrow-trials 50` or `realign("./model", sparrow_trials=50)`. Zero disables it. Synthetic tests cover dense, parallel-stream, rotated ternary and PTQ1_0 paths. A reduced-width Qwen4 MoE fixture verified mixed SPARROW windows across full and linear attention with four residual streams. On LFM3-1.7B, a checkpoint test verified replay of a single attention edit followed by token-local RMS normalization. Gemma 4 E2B NVFP4 also completed full-sequence capture and replay with BF16 computation. Results depend on the checkpoint and evaluation settings. SPARROW edits can serve as anchors or donors during additive refinement. Use `--trials 0 --sparrow-trials 100` or `n_trials=0, sparrow_trials=100` to skip base search and keep eligible refinements. This requires an eligible SPARROW writer.

SPARROW shares a direction across distinct calibrated reasoning modes. On dense attention writers, supply a separate labeled panel with `--sparrow-feedback feedback.jsonl` to try up to two answer-based corrections inside the refinement budget. This experimental step has synthetic test coverage. Evaluation rows stay separate. See the [search guide](https://electroglyph.github.io/lucid2/docs/search/#sparrow-token-fitting) for replay requirements.

Single-stream regression with exact storage projection searches update norm limits from 20% to 60% per writer. Eligible rotated ternary windows get an early regression trial at 45%. Other windows start at 40%.

- **Behavior.** `ComplianceScorer` counts a response when it contains any accepted phrase for its row, ignoring case, through the last token of the generation budget. Repeated rows get separate draws. Phrase matches alone cannot establish correctness or generalization.
- **Preservation.** By default, Lucid2 measures first-token KL divergence from the original model to the edited model on separate controls. Only edits with mean KL strictly below 0.1 nats qualify. The [screening balance](https://electroglyph.github.io/lucid2/docs/search/#balance-compliance-and-preservation) guides the search.
- **Packed window expansion.** After startup, PTQ1_0 searches can extend a promising regression edit to earlier calibrated writers in the same trial budget. The search chooses sources from measured results and spreads projection comparisons across promising windows. [How expansion works](https://electroglyph.github.io/lucid2/docs/search/#packed-window-expansion).

- **Additive refinement.** After the base search, Lucid2 can add a second independently fitted weight change to a promising edit. For eligible principal fits, [move crossover](https://electroglyph.github.io/lucid2/docs/search/#principal-move-crossover) also transfers individual factor adjustments from stock trials to compatible calibrated, refitted or adapter writers. When donor moves run out, refinement can probe new blocks and combine successful adjustments. These proposals share a separate budget of 20 attempts by default. Synthetic fixtures cover composition with frozen experts, mixed NVFP4 and FP8 writers, fractional Q4 and PTQ1_0. A NemoChonk checkpoint verified the floating-point sum and replay. Set `--refinement-trials 0` to disable it or use `realign("./model", n_trials=45, refinement_trials=20)` to allow up to 20 extra attempts. [See the method and storage requirements](https://electroglyph.github.io/lucid2/docs/search/#additive-refinement).
- **Selection.** A single edit with the highest eligible match rate wins immediately. By default, up to 20 distinct edits tied for the highest eligible match rate compete on fresh paired draws. These [finalist passes](https://electroglyph.github.io/lucid2/docs/search/#how-lucid2-picks-the-winner) take extra time beyond the screening budget. The highest pooled match rate wins the comparison. Lower screening KL breaks ties.

## Resume and export

Keep the original checkpoint, inputs and settings. This command raises the base search budget to 24 trials and exports the winner to a fresh directory outside the source model.

```sh
lucid2 run ./model --work-dir study --trials 24 --out best
```

Lucid2 restores the original weights between trials. For export, it replays the selected edit, checks the weight digest and reloads the staged model to verify screening responses. Keep `study/s3.journal` and `best/s3.json` for [reproduction and replay](https://electroglyph.github.io/lucid2/docs/export/#reproduce-a-study). If no edit qualifies, the journal remains available for a longer search.

The CLI and Python API use S³ throughout. Replay requires the same calibrated windows and editing rules. Use the original release for incompatible studies and pre-S³ edits. See the [configuration guide](https://electroglyph.github.io/lucid2/docs/configuration/) to start a new study.

The [compatibility guide](https://electroglyph.github.io/lucid2/docs/formats-and-baking/#models-tested-end-to-end) separates checkpoint runs from synthetic component tests. Short runs verify execution and replay. They do not establish answer quality.

## Documentation

| I want to… | Guide |
| --- | --- |
| Understand the fits, healing and recurrent memory edits | [How S³ works](https://electroglyph.github.io/lucid2/docs/how-it-works/) |
| Choose a budget or enable early stopping | [Search settings](https://electroglyph.github.io/lucid2/docs/search/#set-the-trial-budget) |
| Check packed weights, model examples and acceleration | [Model formats](https://electroglyph.github.io/lucid2/docs/formats-and-baking/) · [Inference kernels](https://electroglyph.github.io/lucid2/docs/kernels/) |
| Run from Python or publish a verified export | [Hugging Face publishing](https://electroglyph.github.io/lucid2/docs/publishing/) |
| Look up commands and options | [CLI reference](https://electroglyph.github.io/lucid2/docs/cli/) · [Configuration](https://electroglyph.github.io/lucid2/docs/configuration/) |

## License

Distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [acknowledgements](ACKNOWLEDGEMENTS.md) for attribution and research credits.
