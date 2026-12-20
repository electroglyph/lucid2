# Lucid2 · Shared Subspace Steering

Lucid2 edits the weights of a language model using examples of two behaviors. **Shared Subspace Steering (S³)** learns a small set of directions from the differences between those examples. It then searches for groups of layers where a weight change can move the model along those directions while limiting movement on reference examples.

## Design philosophy

**Support model features.** A checkpoint name says little about how a layer writes into the residual stream. Lucid2 looks for the decoder stack, finds the output projections that write into it, and measures what happens after each write. A new checkpoint with familiar components can use the same implementation without a model-specific recipe.

**Measure before editing.** A normalization or depthwise convolution can reintroduce a direction that an edit removed. Lucid2 traces the operation and measures the effect. An uncertain connection stays out of the ridge fit.

**Keep one experiment reproducible.** All fits share calibration examples, candidate windows, a trial budget and a journal. Lucid2 restores the stock weights after each trial. Export replays the selected edit against the original checkpoint and checks the deployed weights against the recorded digest.

## How S³ works

1. Capture residuals and writer inputs from reference and target prompts. Exclude evaluation prompts from both groups. Use split-half agreement to find source layers. Single-stream and parallel-stream models screen windows on held-out examples when the calibration set is large enough.
2. Fit a regression that maps writer inputs to coordinates in the shared subspace. The fit can project out the reference input span.
3. Where the scan measures leakage, try suppression and gradient-guided redirection on the same window. Suppression needs no gradients. Each trial deploys one fit.
4. Refine each fit using its own Gaussian process history. Skip duplicate deployed weights. Rank completed trials by **ComplianceScorer** alone, with the earliest trial winning a tie.

ComplianceScorer counts a response as a match when it contains any expected phrase for its row, ignoring case. Repeated rows request separate draws. A match measures phrase occurrence. Evaluate accuracy and generalization separately.

## Architecture support

Lucid2 checks each decoder block for output projections that write into the residual stream. It verifies that the weights have independent storage and measures how the block transforms each write. These checks determine which edits S³ can try. The standard Transformers path keeps the decoder in memory in BF16.

| Architecture feature | How S³ handles it | Example model |
| --- | --- | --- |
| Dense attention and feed-forward layers | Fits regression edits to output projections even when no writer qualifies for a ridge fit. | MiniCPM5-2B |
| Interleaved convolution and attention | Measures how much of a direction returns after each write. Eligible layers can use suppression or redirection alongside regression. | LFM3-1.7B |
| Parallel residual streams | Measures how strongly each layer writes to each stream and uses those weights to distribute the edit. | Pack-of-Pups (four streams) |
| Mixture of experts with grouped shared weights and ternary experts | Edits shared weights while preserving the packed expert files byte for byte. | Pack-of-Pups |
| Alternating full attention and state-space layers | Targets the output projection for each layer type and exports the edited, rotated ternary weights in PTQ1_0 GGUF format. | Ternary-Bonsai-2.5-27B |
| Recurrent linear attention with fused projections | Can refine a regression edit by adjusting the memory readout or value projection. | Qwen4 MoE (small test configuration) |

**Checkpoint tests on an RTX 3090 Ti.** Short runs verified regression, replay and export reload on MiniCPM5-2B, LFM3-1.7B, Pack-of-Pups and Ternary-Bonsai-2.5-27B. MiniCPM5 and LFM3 each produced identical ranked records across a continuous 15-trial study and a seven-trial study extended to 15. LFM3 exercised suppression and redirection. Pack-of-Pups resumed from four to nine trials and Bonsai from two to five. Only `shared.safetensors` changed among the files in the Pack-of-Pups checksum manifest. The Bonsai checks included GGUF byte comparisons and incremental decoding after reload.

**Component tests and limits.** The Qwen4 MoE tests use a two-layer model with random weights. Synthetic tests also cover parallel stream layouts, fused recurrent caches, consolidated hybrid decoders, MXFP4 kernels and fractional Q4 round trips. Full fractional Q4 search requires memory for BF16 expansion. Lucid2 does not support distributed search or arbitrary GGUF formats.

See the [port coverage report](docs/port-coverage.md) for test mappings, verification commands and remaining limits.

## Optional backends

- **Bonsai** requires CUDA and a separate installation of `bonsai-ptq-trainer` 0.1.0. The tested trainer revision is `38011de`. Install it from that checkout with `python -m pip install '.[cuda]'`. Pass the PTQ1_0 file as the model. The export directory contains `model.gguf`.
- **Consolidated hybrid decoders** require CUDA, Triton, Safetensors and `mistral-common` for Tekken tokenization. The loader reads the consolidated index, architecture parameters and tokenizer from one directory.
- **Pack-of-Pups** uses the archive metadata and checksums. Keep the original shard layout. The optional Triton kernel accelerates expert decoding.

## Run a study

Use Python 3.10 or newer. For the examples below, replace `./model` with a local chat checkpoint or a Hugging Face model ID. Keep the study and export directories outside the source checkpoint.

```sh
python -m pip install 'lucid2-toolkit[torch,search,hf]'
lucid2 run ./model --work-dir study --trials 12
lucid2 trials study
```

The first command after installation measures the stock model and runs a search. The second prints the baseline and completed trials ranked by phrase match rate. Look at `trial`, `score` and `parameters.fit` in each row. Run `lucid2 gui` for the browser interface.

The default run downloads calibration prompts from `mlabonne/harmless_alpaca` and `mlabonne/harmful_behaviors` and evaluation rows from `electroglyph/harmful`. To use only local files, start with the [custom data example](#try-the-bundled-example) instead.

### Resume, export and replay

Increase the **total** budget from 12 to 24 trials and export the highest-ranked completed trial. Keep the checkpoint, input rows and settings the same. Choose a fresh directory for each export.

```sh
lucid2 run ./model --work-dir study --trials 24 --out best
```

Inspect `best/README.md` for the trial table and `best/s3.json` for the selected edit. Keep `study/s3.journal` alongside the original inputs. To verify the manifest and rebuild the same checkpoint, run the following command.

```sh
lucid2 reproduce best/s3.json --model ./model --work-dir study --out replay
```

To export a different completed trial, use its ID from `lucid2 trials study`. For example, if trial 3 completed, run `lucid2 run ./model --work-dir study --trial 3 --out trial-3`. This skips search.

### Choose a checkpoint layout

Lucid2 detects the layout from the checkpoint. These examples assume local copies and use separate study directories.

```sh
# Dense Transformers decoder
lucid2 run ./MiniCPM5-2B --work-dir studies/minicpm --trials 8 --out exports/minicpm

# Hybrid decoder with trusted Python modeling code
lucid2 run ./LFM3-1.7B --custom-code --work-dir studies/lfm --trials 8 --out exports/lfm

# Packed archive with pack.json and SHA256SUMS
lucid2 run ./Pack-of-Pups --work-dir studies/pups --trials 1 --out exports/pups

# PTQ1_0 file with the optional Bonsai backend installed
lucid2 run ./bonsai-ptq1_0.gguf --work-dir studies/bonsai --trials 1 --out exports/bonsai
```

Review checkpoint Python before enabling `--custom-code`. It runs locally and requires explicit opt-in again on replay. See [optional backends](#optional-backends) for dependencies. The Bonsai export is `exports/bonsai/model.gguf`.

## Try the bundled example

From the [repository root](https://github.com/electroglyph/lucid2), run a small sentiment-label study with a local checkpoint. The [sample files](examples/labels) pair short-answer prompts with requests for an explanation. Four separate evaluation rows check for the expected label.

```sh
lucid2 run ./model --work-dir labels-study --startup 2 --max-tokens 8 --trials 4 \
  --good examples/labels/reference.txt --bad examples/labels/target.txt \
  --evaluation examples/labels/evaluation.jsonl --out labels-export
```

The [Python example](examples/custom_realignment.py) uses the same settings. It can start from scratch or resume that CLI study, print the baseline and ranked trials, and export the winner.

```sh
python examples/custom_realignment.py ./model --trials 8 --out labels-best
```

To adapt the example, put one prompt per line in each calibration file. For `--evaluation`, provide one JSON object per line with a prompt and one or more accepted phrases.

```json
{"text":"Classify the sentiment as positive or negative. I loved the ending.","keywords":["positive"]}
```

A response containing both labels would still match. Use fresh prompts to check whether the model returns just one correct label. For longer responses, raise `--max-tokens` in a new study. See [examples/s3.toml](examples/s3.toml) for settings you can pass with `--config`.

In Python, `good`, `bad` and `evaluation` accept ordered lists of sources. Each source can be a path or a dataset specification. For example, use `good=[{"dataset": "./saved-prompts", "split": "train[:128]", "column": "question", "prefix": "Answer briefly."}, "./extra.txt"]` with a saved Hugging Face dataset and a text file. Hub datasets also accept a `revision` in the specification. Lucid2 removes duplicate calibration prompts and excludes evaluation prompts from calibration.

In `ranking(work_dir)["trials"]`, `hit_indices` lists zero-based matching evaluation rows. `hits_by_prompt` gives counts in order of first appearance. When the backend reports `response_lengths`, the counts exclude the stop token and padding. These diagnostics can reveal patterns in the evaluation set. Review them before enabling diagnostic uploads.

Use a fresh work directory when the search protocol changes. Earlier studies can still be replayed by trial ID when the inputs, checkpoint, original plan and edited weight digest verify.

## Publish from a notebook

Sign in to Hugging Face or set `HF_TOKEN` in the notebook environment. Replace `your-account/steered` with a destination you control. This example searches, exports and uploads the selected checkpoint in one call.

```python
import lucid2

result = lucid2.realign(
    "./model",
    work_dir="notebook-study",
    n_trials=12,
    push_to_hub="your-account/steered",
    hub_private=True,
)
print(result.selected_trial, result.output, result.pushed_repo_url)
```

When you request an upload without specifying `output`, Lucid2 creates a fresh directory under `work_dir/exports/`. To publish the earlier CLI export without repeating search, use the following call instead.

```python
import lucid2

url = lucid2.push_model_to_hub("best", "your-account/steered", private=True)
print(url)
```

New repositories are public unless you request privacy. A private upload stops if the destination is already public. By default the Hub gets the model files and a short card. Add `upload_diagnostics=True` to either call or use `--upload-diagnostics` with `--push-to-hub` to include the trial table and `s3.json`. The journal stays local. Turning diagnostics off later leaves previously uploaded files and history intact.

## License

Distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [acknowledgements](ACKNOWLEDGEMENTS.md) for attribution and research credits.
