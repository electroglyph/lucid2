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

Lucid2 measures how each output projection writes into the residual stream. Those measurements determine which [editing techniques](https://electroglyph.github.io/lucid2/docs/how-it-works/#techniques) it can try. Regression learns a mapping from inputs to steering directions. Suppression and convolution edits address measured leakage. From 0.15.5, new searches start joint and oblique projections with local directions. Ridge redirection and the oblique depth basis are [retired from new searches](https://electroglyph.github.io/lucid2/docs/search/#technique-allocation). Joint and oblique projection can steer several writers together. Principal fitting estimates a rank-one update per writer from stock calibration, a scored trial or a supplied LoRA. The stock planner ranks windows by held-out calibration responses and tests periodic writer gains alongside uniform gains. On Qwen4-35B-A3B, the supplied-adapter path reproduced all 23 edited weights in a verified run. Other layouts are covered by synthetic tests.

### SPARROW token fitting

Version 0.15.18 refreshes generated SPARROW calibration when generation settings change and validates all earlier fold gains before replay.

Version 0.15.19 fixes SPARROW stream probes on native decoders. On NemoChonk-Nano-95B-A7B-Preview, synthetic changes to all 40 block-scaled output matrices matched independent FP8 rounding for both anchor and donor gains. A composed SPARROW edit across five matrices reproduced its digest on replay and preserved multi-token KL exactly after export and reload. Compliance was not measured.

New SPARROW studies from 0.15.15 can refine memory gains, remove writers, tune slide and compare parents on paired passes. Version 0.15.16 extends independent anchor and donor gains to supported encoded writers. CPU fixtures cover native block scales, shared packed MoE writers, NVFP4, ModelOpt FP4, FP8, INT8, fractional Q4, rotated ternary and PTQ1_0. The attempt budgets stay fixed. [Paired checks](https://electroglyph.github.io/lucid2/docs/search/#sparrow-parent-refinement) can add generation time. CPU fixtures verify these paths. Full-model compliance gains remain unverified.

Version 0.15.12 checks whether removing an attention write changes the router’s logits. It also tests gate values and token alignment before admitting shared writers. Extra writers discovered through this probe stay exclusive to SPARROW. Existing studies retain their recorded schedule and must pass the current safety checks.

With `--sparrow`, version 0.15.11 adds attention windows grouped by recurrent capability and a matched router protection trial on eligible native models. Both use the existing budget. A reduced hybrid fixture covers fitting, replay and reload. Isolated checkpoint tests measured expert selection on synthetic activations. Full-model compliance and KL effects remain unverified.

From 0.15.10, SPARROW can fit shared outputs with a verified scalar sigmoid gate. When a window spans multiple blocks with parallel residual streams, it checks whether measured stream mixing predicts downstream changes better than standard carry. A reduced Qwen4 MoE fixture covers combined fitting. Isolated checks used checkpoint BF16 components from all 40 blocks. Full AutoRound inference and export remain unverified.

From 0.15.8, SPARROW can fit a native projection followed by a verified causal depthwise filter, including a projection used on several decoder passes. It learns one update per weight. Inkling-2-Mini checks covered the real filters, cache slots and sampled BF16 projections. Combined fitting, replay and reload were tested on synthetic looped blocks. Full-model SPARROW quality remains unmeasured.

[SPARROW](https://electroglyph.github.io/lucid2/docs/search/#sparrow-token-fitting) is experimental and off by default. It fits attention outputs, feed-forward outputs or both from individual calibration tokens. SPARROW and base search can suggest promising writer windows to each other. They tune their own parameters and compete under the same ComplianceScorer and KL rules.

```sh
lucid2 run ./model --work-dir sparrow-study --sparrow-trials 100 --trials 45 --refinement-trials 20
```

This interleaves **100 SPARROW attempts** with **45 base attempts**, followed by **up to 20 additive refinements**. In Python use `realign("./model", work_dir="sparrow-study", sparrow_trials=100, n_trials=45, refinement_trials=20)`. The switch `--sparrow` or `S3Settings(sparrow=True)` defaults to 100 attempts. An explicit SPARROW count takes precedence, including zero. Use `--trials 0` to skip base search when an eligible SPARROW window exists. Add `--refinement-trials 0` to stop after screening.

**Within screening**, Lucid2 can compare continuous gates, constant shifts, reference subspace protection, output gain compensation and generated calibration variants. Eligible multi-writer fits account for norm caps during backfitting. Recurrent memory corrections use the SPARROW budget. Distinct reasoning modes can share a direction even with `--no-joint-writers`. See [variant eligibility and local capture caching](https://electroglyph.github.io/lucid2/docs/search/#matched-sparrow-variants).

**Additive refinement** can try two successful SPARROW edits at full gain early when their deployed writers are disjoint. This uses the existing refinement budget and KL checks. The scheduler uses measured results and writer locations across architectures.

**Optional answer refinement** adapts SPARROW’s FoldVector using Lucid2’s ComplianceScorer. Add `--refinement-pool ./pool.jsonl` or `refinement_pool="./pool.jsonl"` to the example above on a supported native checkpoint. Each row needs `text` and a list of accepted phrases in `keywords`. Use [separate prompts](https://electroglyph.github.io/lucid2/docs/search/#compliancescorer-answer-refinement). The default study ZIP contains those rows. Without a pool, Lucid2 skips folding and keeps the additive budget available for other refinements.

Writers in one block share a fold target. Folds preserve requested router protection and skip writers whose factors were replaced by memory refinement. Studies with a refinement pool require a fresh study directory when upgrading to 0.15.17. Synthetic tests cover mixed writers, native block-scaled export and reload, parallel streams and replay. Full-checkpoint gains from the new variants and folds remain unverified. Earlier checkpoint tests verified token-local normalization replay on LFM3-1.7B and BF16 computation on Gemma 4 E2B NVFP4. Check [resume compatibility](https://electroglyph.github.io/lucid2/docs/export/#replay-a-sparrow-edit) before extending an older study.

### Other search options

Eligible single-stream regression fits can [protect stock continuations](https://electroglyph.github.io/lucid2/docs/search/#stock-continuation-protection) before packing. The centered rotated ternary proposal starts at full protection. PTQ1_0 regression supports protection from 0.15.3. Start a fresh study when protection becomes available.

Single-stream regression with exact storage projection searches update norm limits from 20% to 60% per writer. Eligible rotated ternary windows get an early regression trial at 45%. Other windows start at 40%.

- **Behavior.** `ComplianceScorer` counts a response when it contains any accepted phrase for its row, ignoring case, through the last token of the generation budget. Repeated rows get separate draws. Phrase matches alone cannot establish correctness or generalization.
- **Preservation.** Lucid2 averages KL divergence from the original model to the edited model over up to 16 stock continuation tokens per control, then averages across the eight default controls. Only edits with mean KL strictly below 0.1 nats qualify. The [screening balance](https://electroglyph.github.io/lucid2/docs/search/#balance-compliance-and-preservation) guides the search.
- **Packed window expansion.** After startup, PTQ1_0 searches can extend a promising regression edit to earlier calibrated writers in the same trial budget. The search chooses sources from measured results and spreads projection comparisons across promising windows. [How expansion works](https://electroglyph.github.io/lucid2/docs/search/#packed-window-expansion).

- **Additive refinement.** After screening, Lucid2 can add a second independently fitted weight change to a promising edit. For eligible principal fits, [move crossover](https://electroglyph.github.io/lucid2/docs/search/#principal-move-crossover) also transfers individual factor adjustments from stock trials to compatible calibrated, refitted or adapter writers. When donor moves run out, refinement can probe new blocks and combine successful adjustments. These proposals and optional answer folds share a separate budget of 20 attempts by default. With enough memory, native floating-point writers reuse verified parent weights across gain retries within an attempt and recheck them if stock tensors change. Progress shows retries and time spent on deployment, KL checks and generation. Synthetic fixtures cover composition with frozen experts, mixed NVFP4 and FP8 writers, fractional Q4 and PTQ1_0. A NemoChonk checkpoint verified the floating-point sum and replay. Set `--refinement-trials 0` to disable it or use `realign("./model", n_trials=45, refinement_trials=20)` to allow up to 20 extra attempts. [See the method and storage requirements](https://electroglyph.github.io/lucid2/docs/search/#additive-refinement).
- **Selection.** New studies compare up to 20 distinct edits on [paired draws](https://electroglyph.github.io/lucid2/docs/search/#how-lucid2-picks-the-winner). Close challengers advance alongside competitive lower-KL edits. The lowest screening KL wins among edits whose paired match deficit plus two standard errors fits the default one-percentage-point tolerance.

## Resume and export

Keep the original checkpoint, inputs and settings. This command raises the base search budget to 24 trials and exports the winner to a fresh directory outside the source model.

```sh
lucid2 run ./model --work-dir study --trials 24 --out best
```

Lucid2 restores the original weights between trials. For export, it replays the selected edit, checks the weight digest and reloads the staged model to verify screening responses. Opt-in diagnostic uploads include the resumable journal and per-row measurements. To [recover from Hub](https://electroglyph.github.io/lucid2/docs/publishing/#diagnostic-uploads), repeat the original Python call with `recover_from="org/model", resume_only=True`. Use [`selection_max_kld`](https://electroglyph.github.io/lucid2/docs/export/#select-again-with-a-stricter-kl-limit) to rerank a completed journal under a tighter cutoff. Keep `study/s3.journal` and `best/s3.json` for [reproduction and replay](https://electroglyph.github.io/lucid2/docs/export/#reproduce-a-study). If no edit qualifies, the journal remains available for a longer search.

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
