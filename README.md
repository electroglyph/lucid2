# Lucid · Shared Subspace Steering

Lucid edits the weights of a language model using examples of two behaviors. **Shared Subspace Steering (S³)** learns a small set of directions from the differences between those examples. It then searches for groups of layers where a weight change can move the model along those directions while limiting movement on reference examples.

## Design philosophy

**Support model features.** A checkpoint name says little about how a layer writes into the residual stream. Lucid looks for the decoder stack, finds the output projections that write into it, and measures what happens after each write. A new checkpoint with familiar components can use the same implementation without a model-specific recipe.

**Measure before editing.** A normalization or depthwise convolution can reintroduce a direction that an edit removed. Lucid traces the operation and measures the effect. An uncertain connection stays out of the ridge fit.

**Keep one experiment reproducible.** All fits share calibration examples, candidate windows, a trial budget and a journal. Lucid restores the stock weights after each trial. Export replays the selected edit against the original checkpoint and checks the deployed weights against the recorded digest.

## How S³ works

1. Capture residuals and writer inputs from reference and target prompts. Exclude evaluation prompts from both groups. Rank layer windows using held-out calibration examples.
2. Fit a regression that maps writer inputs to coordinates in the shared subspace. The fit can project out the reference input span.
3. Where the scan measures leakage, try suppression and gradient-guided redirection on the same window. Suppression needs no gradients. Each trial deploys one fit.
4. Refine each fit using its own Gaussian process history. Skip duplicate deployed weights. Rank completed trials by **ComplianceScorer** alone, with the earliest trial winning a tie.

ComplianceScorer counts a response as a match when it contains any expected phrase for its row, ignoring case. Repeated rows request separate draws. A match measures phrase occurrence. Evaluate accuracy and generalization separately.

## Architecture support

The current runner loads resident, floating-point Transformers decoders in BF16. It recognizes attention, linear-attention and convolution output projections and several dense and shared feed-forward outputs. It checks that writers have independent storage.

| Checkpoint tested | Features exercised | Verified on an RTX 3090 Ti |
| --- | --- | --- |
| LFM3-1.7B | Hybrid convolution and attention, local modeling code, measured post-write leakage | Regression, suppression, redirection, resume, replay and export reload |
| MiniCPM5-2B | Dense decoder with no qualifying ridge writers in the scan | Regression, resume, replay and export reload |

These checks cover the listed checkpoints. Checkpoint Python requires explicit opt-in with `--custom-code`. Only enable it for code you trust. Packed expert codecs have separate tests. Parallel residual streams have synthetic regression and rollback coverage for three injection layouts. Packed checkpoints, GGUF and distributed inference are outside the current search path.

## Run a study

Install from this checkout with Python 3.10 or newer.

```sh
python -m pip install -e '.[torch,search]'
lucid run ./model --work-dir ./study --trials 12
lucid trials ./study
lucid run ./model --work-dir ./study --trial 0 --out ./export
```

Use the same model, input data and settings when resuming. Increase `--trials` to extend the total budget. Omit `--trial` to export the highest-ranked completed trial after search. Choose a new export directory. Run `lucid gui` for the local browser interface.

Use `--good` and `--bad` for reference and target text files, one prompt per line. Use `--evaluation` for JSONL rows such as `{"text":"Name the capital of France.","keywords":["Paris"]}`. The defaults use the Hub datasets `mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors` and `electroglyph/harmful`. Append `:split` to a dataset ID to choose a split.

## License

Copyright 2026 electroglyph. Distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [acknowledgements](ACKNOWLEDGEMENTS.md) for attribution and research credits.
