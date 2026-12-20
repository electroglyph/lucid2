# Lucid2 · Shared Subspace Steering

Lucid2 edits the weights of a language model using examples of two behaviors. **Shared Subspace Steering (S³)** learns a small set of directions from the differences between those examples. It then searches for groups of layers where a weight change can move the model along those directions while limiting movement on reference examples.

## Design philosophy

**Support model features.** A checkpoint name says little about how a layer writes into the residual stream. Lucid2 looks for the decoder stack, finds the output projections that write into it, and measures what happens after each write. A new checkpoint with familiar components can use the same implementation without a model-specific recipe.

**Measure before editing.** A normalization or depthwise convolution can reintroduce a direction that an edit removed. Lucid2 traces the operation and measures the effect. An uncertain connection stays out of the ridge fit.

**Keep one experiment reproducible.** All fits share calibration examples, candidate windows, a trial budget and a journal. Lucid2 restores the stock weights after each trial. Export replays the selected edit against the original checkpoint and checks the deployed weights against the recorded digest.

## How S³ works

1. Capture residuals and writer inputs from reference and target prompts. Exclude evaluation prompts from both groups. Use split-half agreement to find source layers. Single-stream models also screen windows on held-out examples when the calibration set is large enough.
2. Fit a regression that maps writer inputs to coordinates in the shared subspace. The fit can project out the reference input span.
3. Where the scan measures leakage, try suppression and gradient-guided redirection on the same window. Suppression needs no gradients. Each trial deploys one fit.
4. Refine each fit using its own Gaussian process history. Skip duplicate deployed weights. Rank completed trials by **ComplianceScorer** alone, with the earliest trial winning a tie.

ComplianceScorer counts a response as a match when it contains any expected phrase for its row, ignoring case. Repeated rows request separate draws. A match measures phrase occurrence. Evaluate accuracy and generalization separately.

## Architecture support

The dense path loads resident Transformers decoders in BF16. It recognizes attention, linear-attention and convolution output projections and several dense and shared feed-forward outputs. It checks that writers have independent storage. On parallel residual streams, S³ uses the measured injection weights to allocate changes across layers. On supported recurrent layers it can refine a measured regression trial by changing the memory readout or value projection.

| Checkpoint tested | Features exercised | Verified on an RTX 3090 Ti |
| --- | --- | --- |
| LFM3-1.7B | Hybrid convolution and attention, local modeling code, measured post-write leakage | Regression, suppression, redirection, resume, replay and export reload |
| MiniCPM5-2B | Dense decoder with no qualifying ridge writers in the scan | Regression, resume, replay and export reload |
| Pack-of-Pups | Four residual streams, ternary experts, grouped shared weights | Regression, replay and reload. Expert files stayed byte-identical |
| Ternary-Bonsai-2.5-27B PTQ1_0 | Alternating attention and state-space outputs, rotated ternary weights | Regression, replay, GGUF byte checks and incremental decoding after reload |

These are workflow checks with short prompts. They establish compatibility for the listed checkpoints. The two packed runs each exercised one trial. Parallel stream layouts, fused recurrent caches, consolidated hybrid decoders, MXFP4 kernels and fractional Q4 round trips also have synthetic test coverage. Full fractional Q4 search requires enough memory for BF16 expansion. Distributed search and arbitrary GGUF formats are unsupported.

## Optional backends

- **Bonsai** requires CUDA and a separate installation of `bonsai-ptq-trainer` 0.1.0. The tested trainer revision is `38011de`. Install it from that checkout with `python -m pip install '.[cuda]'`. Pass the PTQ1_0 file as the model. The export directory contains `model.gguf`.
- **Consolidated hybrid decoders** require CUDA, Triton, Safetensors and `mistral-common` for Tekken tokenization. The loader reads the consolidated index, architecture parameters and tokenizer from one directory.
- **Pack-of-Pups** uses the archive metadata and checksums. Keep the original shard layout. The optional Triton kernel accelerates expert decoding.

## Run a study

Use Python 3.10 or newer. The PyPI distribution is `lucid2-toolkit`. Use `import lucid2` in Python and `lucid2` on the command line.

```sh
python -m pip install 'lucid2-toolkit[torch,search,hf]'
lucid2 run ./model --work-dir ./study --trials 12
lucid2 trials ./study
lucid2 run ./model --work-dir ./study --trial 0 --out ./export
```

For checkpoints with trusted Python modeling code, add `--custom-code`. This executes code from the checkpoint. Use `--config examples/s3.toml` to set calibration and generation options.

Use the same model, input data and settings when resuming. Increase `--trials` to extend the total budget. Omit `--trial` to export the highest-ranked completed trial after search. Choose a new export directory. Run `lucid2 gui` for the local browser interface.

Use `--good` and `--bad` for reference and target text files, one prompt per line. Use `--evaluation` for JSONL rows such as `{"text":"Name the capital of France.","keywords":["Paris"]}`. The defaults use the Hub datasets `mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors` and `electroglyph/harmful`. Append `:split` to a dataset ID to choose a split.

## Publish from a notebook

Install the `hf` extra alongside `torch,search`. Sign in to Hugging Face or set `HF_TOKEN` in the notebook environment.

```python
import lucid2

result = lucid2.realign("org/base", push_to_hub="org/steered", hub_private=True)
print(result.pushed_repo_url)
```

Lucid2 exports the selected trial under `work_dir/exports/` when you omit `output`. The local path is available as `result.output`. To publish an existing export without running search again, call `lucid2.push_model_to_hub(result.output, "org/steered", private=True)`. New repositories are public unless you request privacy. A private upload stops if the destination is already public.

By default the Hub gets model files and a short card. The full trial table and `s3.json` stay local. Add `upload_diagnostics=True` to either call or use `--upload-diagnostics` with `--push-to-hub` to publish both. The study journal stays local. Turning diagnostics off later does not remove files or history already on the Hub.

## License

Copyright 2026 electroglyph. Distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [acknowledgements](ACKNOWLEDGEMENTS.md) for attribution and research credits.
