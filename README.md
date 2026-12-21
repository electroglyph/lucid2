# Lucid2 · Shared Subspace Steering

[Techniques](#techniques) · [Architecture support](#architecture-support) · [Kernels](#kernels) · [Documentation](https://electroglyph.github.io/lucid2/docs/) · [Getting started](https://electroglyph.github.io/lucid2/docs/getting-started/)

Lucid2 edits the weights of a language model using examples of two behaviors. **Shared Subspace Steering (S³)** learns a small set of directions from the differences between those examples. It then searches for groups of layers where a weight change can move the model along those directions while limiting movement on reference examples.

## Design philosophy

**Support model features.** Lucid2 looks for the decoder stack, finds the output projections that write into it, and measures what happens after each write. A new model with familiar components can use the same implementation without a model-specific recipe.

**Measure before editing.** A normalization or depthwise convolution can reintroduce a direction that an edit removed. Lucid2 traces the operation and measures the effect. An uncertain connection stays out of the ridge fit.

**Keep one experiment reproducible.** All fits share calibration examples, candidate windows, a trial budget and a journal. Lucid2 restores the stock weights after each trial. Export replays the selected edit against the original model and checks the deployed weights against the recorded digest.

## How S³ works

1. Capture residuals and writer inputs from reference and target prompts. Exclude evaluation prompts from both groups. Use split-half agreement to find source layers. Single-stream and parallel-stream models screen windows on held-out examples when the calibration set is large enough.
2. Choose a group of layers to edit and identify its **writers**, the projections that add information to the residual stream. Measure how each write reaches the block output.
3. Choose one eligible base fit from the [techniques](#techniques) below. A trial can combine that fit with compatible protection, recurrent memory or weight encoding techniques.
4. Refine each fit using its own Gaussian process history. Skip duplicate deployed weights. Search for both higher **ComplianceScorer** phrase matches and lower KL on separate controls. Use balance to guide screening.
5. Rescore distinct eligible edits tied for the highest screening match rate on fresh paired draws when at least two advance. The highest pooled phrase match rate wins. Lower screening KL breaks ties.

ComplianceScorer counts a response as a match when it contains any expected phrase for its row, ignoring case. Repeated rows request separate draws. A match measures phrase occurrence. Evaluate accuracy and generalization separately.

## Techniques

The trial journal records the base method in `parameters.fit`. For example, an `oblique` trial with `healing=0.5` uses one covariance-aware edit and applies half of the remaining correction outside the steering directions. A `joint` trial can use the same directions and input protection, but has no healing step.

### Six base fits

| Fit | How it changes the model | When Lucid2 considers it |
| --- | --- | --- |
| `regression` | Learns a low-rank map from writer inputs to the desired movement in a shared subspace. Several layers can contribute to the same movement. | Available with suitable writer inputs even when the scan finds no leakage. |
| `suppression` | Uses ridge regression to reduce the component of a write that carries the measured direction through the block. | The scan can trace the write and measure leakage. |
| `redirection` | Adds a gradient-guided adjustment to suppression. Ranks candidate columns by power or efficiency and adjusts a selected fraction. | The writer supports the ridge fit and the required gradients are available. |
| `convolution` | Finds the dominant singular direction after depthwise mixing, suppresses or reflects it, then restores each weight row’s norm. | A compatible depthwise filter can reintroduce the direction. |
| `joint` | Projects selected writers along a common set of directions. Compares attention, feed-forward, shared and routed branches separately or together, with optional weighting by measured effect. | At least two writers pass the branch probes. A trial can select a subset. |
| `oblique` | Uses reference output covariance to find a projection that limits disturbance on reference examples. Can restore part of the remaining disturbance through an orthogonal correction. | One measured writer can suffice if its reference inputs align and usable output dimensions remain outside the steering subspace. |

### Choosing directions and distributing the edit

- **Regression targets.** The search compares centroid, translation, quantile, covariance and excess targets. It can mix shared and layer-local estimates, shrink secondary directions that predict poorly across calibration folds, and balance layer strengths using relative weight and residual changes.
- **Projection bases.** `local` extracts directions at each edited layer. `shared` reuses a source layer’s directions. `depth` uses singular value decomposition (SVD) across a window of decoder executions. `agreement` first selects contrasts that point in similar directions. The extraction window can differ from the edited layers. Compatible chat templates also allow contrasts from multiple reasoning modes.
- **Repeated and parallel writes.** For reused layers, Lucid2 captures repeated visits and can attenuate the edit according to visit count. For parallel streams, it measures how much of each write reaches each stream. Sequential regression can refit later writers against the movement still needed after earlier edits.

### Protecting reference behavior

| Technique | What it protects | Applies to |
| --- | --- | --- |
| Regression preservation | `balanced` gives reference and target groups equal total weight. `projected` projects out the reference input span. `adaptive` prioritizes reference directions most affected by the proposed edit. | Regression |
| Reference principal component analysis (PCA) | Removes the reference mean direction and optionally high-variance components from the contrasts before extracting the steering basis. | Joint and oblique |
| Input protection | Fits the edit’s effect on reference inputs with ridge regression and subtracts a fraction controlled by `input_protection` from 0 to 1. | Regression, joint and oblique |
| Healing | Fits a least-squares correction orthogonal to the steering directions. It acts only on the fraction left after input protection, so full input protection leaves nothing extra to heal. | Oblique |
| Recurrent memory refinement | Adjusts readout and value writes with separate gains. The optimizer can favor projections with less reference drift and protect the readout by projecting its update away from reference inputs. | Eligible regression, joint and oblique parents with compatible recurrent layers |

**Weight rounding matters.** Lucid2 scores the edit the checkpoint can actually store. Depending on the format, it can adjust codes, fit group scales, compensate for rounding error or redistribute strength across writers. Frozen packed experts stay unchanged. See [packed weights](#how-packed-weights-are-handled) for the choices available to each backend.

### Search and verification

The scheduler balances exploration across fits and windows with refinement of promising edits. A Gaussian process learns from each fit’s own history. The screening balance measures distance from full phrase matches and zero divergence. It can expand continuous search ranges as eligible results improve, reuse dense fit factors for nearby proposals and check stronger edits against the KL ceiling before generating responses. See [KL measurement](#balance-compliance-and-preservation), [trial budgets](#set-the-trial-budget) and [winner selection](#how-lucid2-picks-the-winner) for how screening, paired draws and tie breaks work.

The separate [writer response experiment](src/lucid2/search/writer_experiment.py) compares ways to assign strengths to individual writers, including finite differences, residual corrections and recurrent write measurements. It reports matched comparisons without exporting a model. Its experimental methods are separate from the six production fits.

See [research and implementation credits](ACKNOWLEDGEMENTS.md#methods-and-software) for the contributions of Heretic and LiberShift, OpenUncensored’s work on joint projection and execution windows, AikoKiss’s oblique projection and restoration pipeline, and nokeepai’s convolution technique.

## Architecture support

Lucid2 discovers the text decoder, checks each block for projections that write into the residual stream and measures how the block transforms each write. S³ edits only eligible weights with independent storage. A model can use several features below in the same run. The [kernel tables](#kernels) list the narrower requirements for acceleration.

### Decoder and residual features

| Feature | What Lucid2 supports | Example |
| --- | --- | --- |
| Dense attention and feed-forward networks | Fits attention output and MLP down projections. Regression remains available when no writer qualifies for ridge fitting. | MiniCPM5-2B |
| Sliding-window and full attention | Discovers output projections per block while the model handles local windows, grouped key/value heads and full-context layers. | Inkling-2-Mini |
| Hybrid convolution and attention | Measures each branch separately. Tests suppression, redirection and convolution-aware edits when depthwise filters reintroduce a direction. | LFM3-1.7B, Inkling-2-Mini |
| Looped decoders and shared layers | Captures repeated visits in execution order, fits across visits and edits each physical weight once. | Inkling-2-Mini |
| Alternating full attention and state-space layers | Targets the appropriate output projection for each layer and supports incremental decoding in the PTQ1_0 backend. | Ternary-Bonsai-2.5-27B |
| Recurrent linear attention | Recognizes separate value and gate projections, fused QKV with grouped gated delta updates, and native recurrent value writers. Eligible fits can refine memory readout or value projections. | Qwen4, NemoChonk |
| Sparse and compressed attention | Supports compatible top-k key selection and attention masks in Transformers. The consolidated decoder also handles indexed sparse attention alongside recurrent layers. | NemoChonk uses the consolidated path |
| Parallel residual streams | Measures injection through long, short and routed hyper-connections. Uses the measured stream weights when distributing edits. | Pack-of-Pups, consolidated hybrid decoders |
| Shared and routed experts | Detects shared MLPs, optional shared gates and independent routed outputs. Joint fits can combine these writes with attention and dense MLP outputs. | Pack-of-Pups, NemoChonk |
| Text decoders inside multimodal models | Finds nested language stacks and edits text projections while retaining untouched vision tensors on supported exports. | Muse Glimmer, Gemma 4 |
| Sharded n-gram embeddings | Streams the table through a temporary memory-mapped file under the user cache directory. Reserve disk space for the full table. | Checkpoints with indexed n-gram shards |

### Weight formats and editing

| Checkpoint layout | Execution and export |
| --- | --- |
| Floating-point Transformers weights | The standard path uses BF16 working weights. Lucid2 supports built-in architectures and explicitly enabled custom model code. |
| Fractional INT4 Safetensors | Keeps eligible linears packed in groups of 256 with FP16 scales and offsets. Scores requantized edits and patches the original shards. |
| NVFP4 Safetensors | Handles 16-value E2M1 blocks with E4M3 scales, including supported compressed-tensors and ModelOpt layouts. Preserves the original quantization grid. |
| Mixed NVFP4 and MXFP8 expert banks | Keeps stacked experts frozen and packed. Edits mapped floating-point writers and retains auxiliary prediction weights. |
| Companion FP8 and INT8 tensors | The NVFP4 loader recognizes channel-scaled FP8 and symmetric packed INT8 with per-row scales. This support is specific to compatible mixed checkpoints. |
| Consolidated MXFP4 experts | Runs packed routed experts and patches BF16 projections and their affected block scales. |
| Ternary expert archives | Reads base-3 expert shards, requantizes changed shared groups and preserves frozen expert files byte for byte. |
| PTQ1_0 GGUF | Scores edits to rotated ternary values, scales or both. Other GGUF encodings require separate support. |

See [packed weight handling](#how-packed-weights-are-handled) for export details and [optional backends](#optional-backends) for installation requirements. The [component tests](#lucid2-component-tests) describe what has been verified.

### Chat templates and cached decoding

When the main tokenizer lacks a chat template, Lucid2 checks for a bundled `tokenizer-compat` directory with a template.

Lucid2 uses cached generation where supported. For direct answers, it recognizes chat-template reasoning controls and native Tekken thinking tokens. See [skipping reasoning during search](#skipping-reasoning-during-search) for how the answer boundary is applied.

For offline runs, cache the checkpoint and all evaluation and calibration inputs first. With `HF_HUB_OFFLINE=1`, Lucid2 disables optional Hub kernels on Transformers loaders that support this switch. New studies record the model’s reported Hub kernel setting and require it to match on resume and replay. Older studies lack this check.

### NVFP4 safetensors

Lucid2 recognizes NVFP4 from the checkpoint metadata and tensors. It can run on a GPU without native FP4 instructions. Search rounds each edit to the original weight grid before scoring. Export patches the original shards, preserves the quantization configuration and scales, then reloads the result. The Hub upload uses those same packed files.

Inkling-2-Mini passed local text generation, cached decoding, edit replay and reload checks with mixed NVFP4 and MXFP8 experts. Lucid2 detects repeated layers and tries a [convolution-aware projection](docs/src/docs/formats-and-baking.mdx#repeated-layers-and-mixed-expert-precision) informed by [nokeepai’s method](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/docs/METHOD.md). The test used synthetic prompts and checked that every unedited tensor stayed byte-identical.

Gemma-4-E2B-it-NVFP4 passed local export and reload checks in BF16 and packed modes. ModelOpt layouts and native matrix dispatch have synthetic test coverage. See [NVFP4 execution modes](docs/src/docs/formats-and-baking.mdx#nvfp4-safetensors) for configuration and limits.

### How packed weights are handled

- **Ternary GGUF.** Bonsai stores weights as −1, 0 or +1 with a scale per group of 128. S³ rotates the edit into the model’s weight layout, tries changes to the ternary values, scales or both, and scores the packed model. The tested file is `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`. Other GGUF formats need separate support.
- **Ternary experts.** Pack-of-Pups packs five ternary values per byte. Lucid2 reads the experts for inference and edits the shared projections. It requantizes changed groups of 8-bit shared weights and copies the frozen expert files unchanged.
- **MXFP4 routed experts.** The consolidated decoder reads two 4-bit values per byte with one scale per 32 weights. Triton runs the selected experts directly from packed weights. Export updates edited BF16 projections and their affected block scales while preserving packed expert data.

With at least three calibration examples per group, the PTQ1_0 search can also try iterative scale fitting, attention redirection, cluster corrections, downstream error compensation and adaptive strength allocation. See [adaptive PTQ1_0 edits](docs/src/docs/formats-and-baking.mdx#adaptive-ptq1_0-edits). Use a fresh study for the expanded search space.

### Published full-model studies

These studies used earlier versions of the search. The links point to the published weights or study records. Trial counts come from the saved study summaries.

| Model | Completed trials | Published artifacts |
| --- | ---: | --- |
| [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored) | 600 | Merged model in the original fractional INT4 layout and study records |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/electroglyph/NemoChonk-Nano-95B-A7B-Preview-uncensored-experimental-v8/tree/main) | 544 | Study records for the hybrid decoder with MXFP4 experts |
| [Qwen4-35B-A3B](https://huggingface.co/electroglyph/Qwen4-35B-A3B-uncensored5) | 1,900 | Model weights and study records |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/electroglyph/MiniCPM5-15B-A2.5B-experimental-Raven-v9) | 500 | Model weights and study records |
| [Ternary-Bonsai-2.5-27B](https://huggingface.co/electroglyph/Ternary-Bonsai-2.5-27B-Raven-ARA-PreserveV24/tree/main) | 425 | Packed ternary study records |

Earlier searches also covered Spark-X2.6-4B and Trinity Nano Preview.

### Lucid2 component tests

- **Fractional INT4** uses indexed Safetensors with `quant_method=fractional_q4`, groups of 256 weights and FP16 scales and offsets. Lucid2 keeps standard linear projections packed, decodes blocks for computation and writes edits back to the packed buffers before scoring. Custom embeddings can still use BF16. Export preserves the original shards, quantization metadata and untouched vision weights. Start a new study when switching from the older dense loader.
- **Muse Glimmer** passed a local text inference, edit, restore, replay and reload smoke test with matching generation. A separate synthetic text-only model checks the same loader without a vision encoder.
- **NemoChonk** tests use a five-layer hybrid decoder for cache and export checks. CUDA tests compare MXFP4 routing and projection with unpacked weights. A separate run on the full 95B-A7B Preview checkpoint verified a protected recurrent readout edit after native export and reload. All bytes outside the edited projections and their scale tensors matched the source.
- **Qwen4** tests cover protected memory readouts, fused recurrent projections, caches and weight restoration in two-layer text and multimodal fixtures. A separate run on the full 35B-A3B checkpoint verified that value edits kept the query and key rows byte-identical in all 30 fused recurrent layers.
- **FP8, NVFP4 and MXFP8** tests cover applying edits and converting weights back to their storage formats.

See the [port coverage report](docs/port-coverage.md) for test mappings, verification commands and remaining limits.

Use the [optimizer benchmark](tests/optimizer.md) to compare screening strategies against known optima and uniform sampling.

Lucid2 currently runs a study on one device.

## Kernels

Lucid2 selects kernels from the loaded modules, tensor shapes, data types and device capabilities. For eligible module replacements, it compares a test forward pass with the original implementation. A single model can use accelerated and standard operations in different layers.

### Generation kernels

These Triton kernels target compatible CUDA and ROCm installations. Unsupported layouts use the original operation. Set `LUCID2_TRITON_DECODE=0` **before loading** to disable the [generation dispatcher](src/lucid2/modifiers/shared_subspace_steering/fast_decode.py).

| Kernel | Supported operation and layout |
| --- | --- |
| [Cached depthwise convolution](src/lucid2/modifiers/shared_subspace_steering/conv_step.py) | Advances the cache by one token for 2–8 taps. Supports FP16/BF16 with optional bias and SiLU, plus independent FP32 updates without bias or activation. |
| [Grouped gated delta](src/lucid2/modifiers/shared_subspace_steering/gated_delta.py) | Prefill with chunk size 64 and single-token decoding. Supports FP16/BF16 inputs, FP32 state, 32/64/128-wide keys and value widths divisible by 16. |
| [Cached delta update](src/lucid2/modifiers/shared_subspace_steering/delta_kernel.py) | Alternate single-token path for matching 128-wide key and value heads. Fuses state decay, write and readout products. |
| [RMS normalization](src/lucid2/modifiers/shared_subspace_steering/row_norm.py) | Weighted or unweighted last-axis normalization, including non-power-of-two widths from 16 to 8192. |
| [Grouped RMS normalization](src/lucid2/modifiers/shared_subspace_steering/group_norm.py) | Normalizes groups with a learned offset from unit scale. Supports power-of-two group sizes from 256 to 8192. |
| [Gated RMS normalization](src/lucid2/modifiers/shared_subspace_steering/gated_norm.py) | Applies a learned scale and sigmoid or SiLU gate to FP16/BF16 rows with power-of-two widths from 32 to 512. |
| [Per-head L2 clipping](src/lucid2/modifiers/shared_subspace_steering/head_clip.py) | Clips vectors to a fixed threshold, optionally after learned per-head scaling. Supports power-of-two widths from 16 to 512. |
| [Softcapped SwiGLU](src/lucid2/modifiers/shared_subspace_steering/capped_gate.py) | Fuses separate gate and up softcaps with sigmoid gating. Accepts separate matrices or strided halves of a fused projection. |
| [Residual stream mixing](src/lucid2/modifiers/shared_subspace_steering/stream_mix.py) | Applies sigmoid gates and averages 2, 4 or 8 streams with hidden widths divisible by 256. |
| [Sparse key selection](src/lucid2/modifiers/shared_subspace_steering/sparse_selection.py) | Expands selected compressed groups into physical key indices under the layer’s token budget. |
| [Sparse mask construction](src/lucid2/modifiers/shared_subspace_steering/sparse_mask.py) | Builds boolean SDPA masks from top-k indices while retaining the configured attention backend. |
| [Grouped BF16 experts](src/lucid2/modifiers/shared_subspace_steering/grouped_experts.py) | Runs bias-free stacked gate/up and down projections with up to 16 routes per token. Hidden and intermediate widths must be divisible by 256 and 64 respectively. |

### Backend and packed-weight kernels

These operations belong to the checkpoint backend and run independently of `LUCID2_TRITON_DECODE`. The backend determines which hardware and fallback paths are available.

| Kernel | Supported operation and layout |
| --- | --- |
| [Packed expert projections](src/lucid2/modifiers/shared_subspace_steering/bank_kernel.py) | Decodes NVFP4 nibble pairs or MXFP8 E4M3 bytes in tiles, reuses block scales and projects routed inputs. Supports interleaved gate/up weights and transposed projections for input gradients. |
| [Weighted expert reduction](src/lucid2/modifiers/shared_subspace_steering/bank_kernel.py) | Combines BF16 expert outputs with FP32 routing weights in stable expert order for 1–16 routes per token during inference. |
| [Native NVFP4 matrix multiplication](src/lucid2/modifiers/shared_subspace_steering/nvfp4_linear.py) | Probes PyTorch block-scaled FP4 execution for eligible BF16 inputs and calibrated activation scales. Set `LUCID2_NVFP4` to `auto`, `native`, `packed` or `bf16`. |
| [Fractional Q4 unpacking](src/lucid2/modifiers/shared_subspace_steering/q4_kernel.py) | Decodes 256-weight groups with a single BF16 rounding. CUDA uses Triton when available. ROCm uses PyTorch. |
| [Ternary archive decoding](src/lucid2/modifiers/shared_subspace_steering/packed_decode.py) | Fuses base-3 unpacking, grouped scaling and sign flips before FP32 rotation. |
| [Routed ternary experts](src/lucid2/modifiers/shared_subspace_steering/packed_experts.py) | Fuses ternary decoding, Hadamard rotation and grouped BF16 projection, then combines routes in expert order. Set `LUCID2_TRITON_EXPERTS=0` to disable this path. |
| [PTQ1_0 unpacking and rotation](src/lucid2/modifiers/shared_subspace_steering/ptq_kernels.py) | Decodes 128-value ternary blocks into BF16 tiles and applies signed block rotations for the CUDA GGUF backend. |
| [Recurrent gated delta projection](src/lucid2/modifiers/shared_subspace_steering/recurrent.py) | Updates cached state through multiple key/value writes per step and reads it with the current query in the consolidated CUDA decoder. |
| [Routed MXFP4 projections](src/lucid2/modifiers/shared_subspace_steering/mxfp4.py) | Groups selected experts and projects directly from packed 4-bit values with one scale per 32 weights in the consolidated CUDA decoder. |

**Hardware coverage.** CUDA checks include synthetic fixtures and local generation on Inkling-2-Mini and Pack-of-Pups. AMD checks include offline compilation for CDNA and RDNA targets. AMD runtime correctness and performance remain unverified. Native FP4 dispatch has fixture coverage only.

**Resume and replay.** Floating-point reductions can change logits and generated tokens. Keep the same software and kernel settings when continuing a study. Studies using the previous delta kernel require the previous Lucid2 version for replay.

## Optional backends

- **Bonsai** requires CUDA and a separate installation of `bonsai-ptq-trainer` 0.1.0. The tested trainer revision is `38011de`. Install it from that checkout with `python -m pip install '.[cuda]'`. Pass the PTQ1_0 file as the model. The export directory contains `model.gguf`.
- **Consolidated hybrid decoders** require CUDA, Triton, Safetensors and `mistral-common` for Tekken tokenization. The loader reads the consolidated index, architecture parameters and tokenizer from one directory.
- **Pack-of-Pups** uses the archive metadata and checksums. Keep the original shard layout. On compatible CUDA devices, Lucid2 automatically uses Triton for grouped BF16 expert inference. It fuses ternary decoding, Hadamard rotation and projection, then combines routes in expert order. Floating-point rounding can change generated tokens. Set `LUCID2_TRITON_EXPERTS=0` before loading to use the previous expert path or resume an older study. Lucid2 records the accelerated layers in the study identity.

## Run a study

Use Python 3.10 or newer. For the examples below, replace `./model` with a local chat model or a Hugging Face model ID. Keep the study and export directories outside the source model directory.

```sh
python -m pip install 'lucid2-toolkit[torch,search,hf]'
lucid2 run ./model --work-dir study --trials 12
lucid2 trials study
```

The first command after installation measures the stock model and runs a search. The second prints the baseline, the paired selection result and completed trials with the final round first. Look at `trial`, `score`, `mean_kl`, `balance` and `parameters.fit` in each row. Run `lucid2 gui` for the browser interface.

The default run downloads calibration prompts from `mlabonne/harmless_alpaca` and `mlabonne/harmful_behaviors` and evaluation rows from `electroglyph/rainbows`. To use only local files, start with the [custom data example](#try-the-bundled-example) instead.

### AMD GPUs on Linux

For a supported GPU with a working ROCm driver, install a compatible PyTorch wheel **before** installing Lucid2. This example uses Python 3.12 and ROCm 7.2 in a fresh virtual environment from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2
python -m pip install -e '.[torch,search,hf]'
python -c 'import torch; assert torch.version.hip and torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

PyTorch exposes ROCm devices through `torch.cuda`. Use the same local commands above. The GUI reports ROCm when PyTorch can access the GPU. Keep this environment separate from installs that replace PyTorch with a CUDA build.

### Skipping reasoning during search

Lucid2 requests direct answers and closes recognized reasoning blocks before calibration, KL measurement and generation. Native Tekken tokenizers with both thinking controls use an empty structured assistant prefix. For other chat templates Lucid2 checks the assistant prompt and, when needed, probes for known opening tokens in stock replies. This changes the input to the model. It cannot guarantee that every reply omits reasoning.

Use a **fresh study directory** if the answer prefix changed. Replay and export verification reuse the recorded prefix. When serving an exported model, use the same chat formatting and answer prefix recorded in `s3.json` under `generation.answer_prefix`.

### Balance compliance and preservation

Every new study maximizes the share of evaluation rows with an expected phrase and minimizes KL from stock to edited on separate controls. Lucid2 uses a small bundled English control set by default, excluding prompts already used for calibration or evaluation. Supply controls that reflect the languages and tasks you want to preserve. Use a text file with one prompt per line, JSONL with a `text` field, or a dataset. Repeated controls retain their order and weight.

```sh
lucid2 run ./model --work-dir monitored-study --trials 24 --max-kld 0.05
lucid2 trials monitored-study
```

By default, only trials with mean first-token KL strictly below 0.1 nats qualify for selection and export. Set a positive finite limit with `--max-kld` in the CLI or HF Jobs, `max_kld` in Python, or **Max mean KL** in the GUI. The journal retains every trial. Check `eligible` in the ranking. If none qualify, the run reports an error and you can resume with more trials.

Read `score` as the raw phrase-match fraction. The fields `kl_by_prompt` and `mean_kl` measure changes to the full next-token distribution in nats. Lower KL means less change at the measured positions. Evaluate complete answers and accuracy separately.

For position-aware screening, try `lucid2 run ./stock --work-dir ./adaptive --kl-mode adaptive --kl-tokens 32`. Adaptive screening checks a stock continuation when first-token KL is near or above the limit. The default `first` mode retains first-token screening. Stock continuations are greedy by default. See [KLD measurement](docs/src/docs/getting-started.mdx#kld-measurement) for weighted scoring, noise estimates and rechecks.

The optimizer models both objectives and searches for improvements to their trade-off. During screening, Lucid2 gives both axes equal weight. For each trial with mean KL `k`, it computes `loss = k / (k + m)`, where `m` is the median positive KL across completed trials. Zero KL has zero loss. The ranking field `balance` is `1 - hypot(1 - score, loss) / sqrt(2)`. Higher is better, with the earlier trial winning exact ties. The scale updates after each completed trial, so compare raw scores and KL across studies. The winner can change on resume.

Resume with the same limit and ordered controls. Use a fresh directory for studies from earlier optimizer versions. Old journals remain readable and replayable. Replay needs the original calibration and evaluation data but does not need the controls. The Python API accepts `realign(..., kl_prompts="controls.txt")`. The GUI accepts the same input. For HF Jobs, pass a dataset accessible to the job with `--kl-prompts`.

### How Lucid2 picks the winner

Only distinct edits tied for the highest screening phrase match rate below the KL ceiling advance. The default cap is 10. If three eligible edits score 8/8, only those three advance. Lower mean KL and then earlier trial number determine which ties fit under the cap. A sole leader wins immediately.

Each finalist is replayed and checked against its recorded digest. Lucid2 fills the configured batch size across passes for the same edit, then scores each full pass separately. With eight rows, ten passes and batch size 32, each edit needs three generation batches of 32, 32 and 16 rows. The journal records logical pass offsets and batch size. Resume can regenerate an overlapping batch to preserve random draws.

Finalists start with ten paired passes. Every contender sees the same ordered evaluation rows and generation seeds. Repeated prompts remain separate draws. Only fresh draws count toward the final score. These passes cost additional generation time outside the search trial budget. They measure repeatability on the same prompts. Use separate prompts to evaluate generalization.

If a challenger in the top quarter (at least two candidates considered) is within one hit or two paired standard errors of the leader, the leader and close challengers advance. Their cumulative pass count doubles to 20 and then 40. The highest pooled phrase match rate in the last round wins, with lower screening KL breaking ties.

| Python argument | CLI and HF Jobs | Default |
| --- | --- | ---: |
| `finalist_count` | `--finalist-count` | 10 |
| `final_passes` | `--final-passes` | 10 |
| `max_final_passes` | `--max-final-passes` | 40 |

For example, `realign("./model", n_trials=50, finalist_count=6, final_passes=3, max_final_passes=12)` runs 50 screening trials before the paired comparison. Setting the cap to zero or one skips paired passes and selects the screening leader. The GUI exposes the same settings.

`ranking(work_dir)["selection"]` records the winner, seeds and rounds. The selected artifact keeps screening `score` separate from `final.score`. Each completed pass is saved in the local journal. Resume with the same settings or omit the three overrides to reuse them. Extending the trial budget rebuilds the shortlist and reuses matching passes. Explicit trial replay skips selection and still enforces the KL ceiling.

### Explore residual writers

Lucid2 probes each branch by suppressing its output and measuring the change at the block exit. It restores the original exit before probing downstream blocks. The `joint` fit compares attention, feed-forward, shared and routed output projections where available. It also tries combined edits. The optimizer explores layer windows, local and shared bases, rank, strength, branch weighting and protection of reference activations. See [joint projection and diagnostics](docs/src/docs/getting-started.mdx#joint-projection-and-diagnostics).

Lucid2 0.8 searches extraction windows in execution order independently of the edited layers. Repeated writers can receive a smaller edit per pass. The journal tracks extraction methods under `ranking(work_dir)["convergence"]["by_joint_basis"]` when joint trials complete.

For an equal-budget comparison, start a separate study with `--no-joint-writers`. Keep the checkpoint, prompts, generation settings and seed fixed. Use a new work directory for this version’s search space.

### Held-out evaluation

After selection, Lucid2 compares the stock model with the winning edit using the same generation seed. It uses a small bundled general capability panel by default. Supply your own JSONL or Hub dataset through `--holdout` or `realign("./model", holdout="heldout.jsonl")` with a `text` string and `keywords` list per row. The panel must be disjoint from calibration, screening and KL controls. Keep it unchanged when resuming. Results appear in `ranking(work_dir)["holdout"]` and the model card. These phrase matches never guide selection.

### Set the trial budget

Set only the total for a new adaptive search. For example, use `lucid2 run ./model --trials 500` or `realign("./model", n_trials=500)`. Lucid2 interleaves editing methods across screened windows. It seeks a pair of distinct deployments per method where available so it can compare outcomes. It then uses the recorded balance scores to decide when to refine.

- **Leader**. Switch when the best score reaches the average that one additional perfect probe would produce. Rejected attempts count as effort with no gain in this estimate.
- **Stalled**. Switch when the number of probes since the first occurrence of the best score reaches the number it took to find it.
- **Exhausted**. Switch when the plan has no distinct probes left.

These are scheduling heuristics. They leave the recorded scores unchanged. Refinement can still explore new windows. Inspect `phase` and `phase_reason` in `lucid2 trials`. A short budget may end during startup.

For a controlled comparison, request planned starting probes with `--startup 20` or `n_startup_trials=20`. They count toward the total. Zero skips planned probes. Both flags work with HF Jobs. In the GUI, leave **Planned startup trials** blank for automatic scheduling. When resuming, leave the override unset to reuse the recorded count. Use a fresh study directory to change it.

### Monitor progress and opt in to early stopping

Long generation batches report row progress every 15 seconds. Trial summaries show elapsed time, search ETA, process RAM and, when available, GPU allocations, reservations and peak allocated memory. `lucid2 trials study` reports completed trials by fit, distinct fit and window locations visited, duplicate proposal rate and trials since the best eligible screening match rate improved. A lower KL at the same match rate also counts as improvement.

Early stopping is off by default. For example, use `--early-stop-patience 30 --min-improvement 0.005` or `realign("./model", early_stop_patience=30, min_improvement=0.005)`. Once startup ends and an eligible result exists, Lucid2 compares the latest 30 completed refinement trials with the previous best. A gain above half a percentage point or a lower KL at equal compliance keeps the search going. The default minimum gain is zero. Stopping still runs winner selection. Resume without patience to use the remaining budget.

### Rebuild an exported edit

Add `--lora` to a run or replay with `--out ./export` to also write a local PEFT adapter in `./export/lora` for compatible linear edits. Use `--push-to-hub org/model --upload-lora` to export and publish the adapter in the merged repository’s `lora/` folder. Python callers can pass `upload_lora=True` to `realign` or `push_model_to_hub`. Upload is off by default, including when diagnostics are enabled. The adapter requires the original base model. Keep the full export or compact archive for exact weights.

Compatible exports include `lucid2-edit.zip`. Keep the exact original checkpoint. Run `lucid2 apply-edit ./stock ./export/lucid2-edit.zip --out ./rebuilt` to reconstruct the edited weights without running a search. The archive uses low-rank factors for mapped BF16 weights and compressed binary differences for rounding corrections and packed storage. Lucid2 verifies the source and rebuilt shard hashes. The compact archive is included in model uploads only with `--upload-diagnostics`.

### Reproduce a study

Every successful search or resume saves a checksummed `study-DIGEST.zip` in the work directory. Python returns its path as `result.archive_path`. Replaying a trial leaves the archive unchanged. Use `--no-archive` or `realign(..., archive=False)` to skip it.

The ZIP contains the system prompt, input rows, journal, selected edit and digest, settings, results, package versions and Lucid2 sources. Keep the original model weights separately. For Hub models, Lucid2 records the source repository and resolved revision when available.

Replace the ZIP path with the one printed at the end of your run.

```sh
lucid2 restore-study ./lucid2_work/study-DIGEST.zip --work-dir restored
lucid2 reproduce restored/s3.json --work-dir restored --model ./model -o rebuilt
```

To persist the ZIP on Hugging Face, set `--archive-repo org/studies` or `archive_repo="org/studies"`. New archive datasets are public by default. Use `--private` or `hub_private=True` to require private destinations for the model and archive. Existing repositories keep their visibility. Use this option for HF Jobs if you need the ZIP after the worker exits. Restore with `lucid2 restore-study study-DIGEST.zip --repo org/studies --work-dir restored`.

Replay runs the installed Lucid2 package. Check `restored/run.json` for the original versions. Keep `--custom-code` off unless you trust and need the model code. To retry an archive upload, use `lucid2 upload ./study-DIGEST.zip org/studies --archive`.

### Retry a failed upload

Run `lucid2 upload ./best org/model --private` to publish an existing export using your Hugging Face login or `HF_TOKEN`. The CLI accepts a directory or GGUF file and skips search, model loading and export. Omit `--private` for a public destination. Add `--upload-diagnostics` to include the replay manifest. A failed automatic model upload prints the retry command with the retained export path.

Lucid2 compares staged weights with the original checkpoint format before publishing. Keep the local `s3.json` for this check even when diagnostics are disabled. For an older export without a recorded format, run `lucid2 upload ./best org/model --source ./original` or pass `source_model="./original"` to `push_model_to_hub`. Use a fresh destination if old weight files would remain alongside the export.

### Parallel-stream search

Optional planned startup visits distinct sources before expanding their writer windows. It starts at strength 1 and protects an earlier prompt position when calibration supports it. Refinement considers returns, uncertainty and rejected edits when choosing a source and window. It omits inactive parameters and limits rank to the measured contrast basis. A regression leader can make one strength adjustment toward its larger shortfall. If that adjustment fails to take the lead, the same leader cannot request it again.

Regression, joint and oblique fits can use `input_protection` from 0 to 1 to subtract a fraction of the ridge estimate of the edit on reference inputs. Oblique healing additionally corrects the remaining off-axis drift. Packed attention redirection uses a separate update without this control.

During refinement, the scheduler can test full input protection on a leading eligible joint or oblique edit. If KL falls and the protected edit has some matches but misses others, the scheduler can raise strength by the square root of the ratio of the KL limit to measured KL. Further increases require higher match counts and KL below the limit. Each proposal uses a regular trial.

For consecutive edits to the same dense linear writers, Lucid2 keeps one set of reusable fit factors in memory. It restores stock weights between attempts. When the scheduler increases only strength from an eligible parent, it can measure KL on the deployed weights before generation. If KL reaches the limit, it tries an intermediate strength. The journal records these measurements in `strength_probes`. Only the accepted candidate generates responses for that trial. Each draw uses a fresh generation cache.

The optimizer expands the initial ranges for positive scales such as strength and ridge regularization when an eligible leader approaches either edge. It can adjust local mixing continuously between zero and one. When a recurrent edit improves the joint objective, the scheduler can refine its read gain, write gain or balance exponent individually.

When a high-scoring edit exceeds the KL limit, the scheduler can try a weaker edit. If that still exceeds the limit, it can add input protection at the weaker strength. If weakening loses matches within the limit or produces duplicate weights, it can protect the original edit instead. These attempts count toward the trial budget. Start a fresh study for this search protocol.

The `oblique` fit can use a single measured writer. It uses reference covariance to choose a projection and fits a correction orthogonal to the steering directions. The optimizer learns its regularization and restoration strength separately from the `joint` fit. Both fits share the search budget. Disabling joint writer probes disables both fits.

Synthetic tests cover mixed decoder blocks, parallel streams and recurrent refinement. The PTQ1_0 test uses a simulated codec to check input rotation and replay. Real checkpoint performance for these combinations remains unverified.

For eligible recurrent layers, the search can refine an eligible regression, joint or oblique edit by changing how the model reads and writes memory. A trial with `protect_read=true` projects each readout update away from the input directions observed on reference prompts. It includes repeated visits to the same writer. Value updates have a separate gain. Protection happens before weight rounding, so the deployed edit still needs a KL measurement.

The journal records the parent trial, both gains and the number of protected directions per readout. An unavailable readout is skipped. If none qualify, the search moves to another proposal. Start a fresh study to use the new proposals. Earlier trials remain available for explicit replay.

### Resume, export and replay

Increase the **total** budget from 12 to 24 trials and export the winner of paired selection. Keep the model, input rows and settings the same. Choose a fresh directory for each export.

```sh
lucid2 run ./model --work-dir study --trials 24 --out best
```

Every export checks the in-memory edit digest, releases the source model and reloads the staged files through the same backend. Lucid2 repeats generation on the full screening panel with the original seed, comparing decoded response digests and matched row indices. A mismatch prevents publication and removes the temporary export. Deterministic generation matters here. Older journals without response digests require one extra in-memory replay. This check adds one model load and generation pass to export time.

Inspect `best/README.md` for the trial table and `best/s3.json` for the selected edit. Keep `study/s3.journal` alongside the original inputs. To verify the manifest and rebuild the same model, run the following command.

```sh
lucid2 reproduce best/s3.json --model ./model --work-dir study --out replay
```

To export a different eligible trial, use its ID from `lucid2 trials study`. For example, if trial 3 is eligible, run `lucid2 run ./model --work-dir study --trial 3 --out trial-3`. This skips search.

### Run different model formats

Lucid2 detects the model format from its files. These examples assume local copies and use separate study directories.

```sh
# Dense Transformers decoder
lucid2 run ./MiniCPM5-2B --work-dir studies/minicpm --trials 8 --out exports/minicpm

# Hybrid decoder with trusted Python modeling code
lucid2 run ./LFM3-1.7B --custom-code --work-dir studies/lfm --trials 8 --out exports/lfm

# Packed archive with pack.json and SHA256SUMS
lucid2 run ./Pack-of-Pups --work-dir studies/pups --trials 1 --out exports/pups

# PTQ1_0 file with the optional Bonsai backend installed
lucid2 run ./Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --work-dir studies/bonsai --trials 1 --out exports/bonsai
```

Review the Python code bundled with the model before enabling `--custom-code`. It runs locally and requires explicit opt-in again on replay. See [optional backends](#optional-backends) for dependencies. The Bonsai export is `exports/bonsai/model.gguf`.

## Try the bundled example

From the [repository root](https://github.com/electroglyph/lucid2), run a small sentiment-label study with a local model. The [sample files](examples/labels) pair short-answer prompts with requests for an explanation. Four separate evaluation rows check for the expected label.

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

Use a fresh work directory when the search protocol changes. Earlier studies can still be replayed by trial ID when the inputs, model, original plan and edited weight digest verify.

## Publish from a notebook

Sign in to Hugging Face or set `HF_TOKEN` in the notebook environment. Replace `your-account/steered` with a destination you control. This example searches, exports and uploads the selected model in one call.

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

New repositories are public unless you request privacy. A private upload stops if the destination is already public. The model card includes the method and trial scores. Add `upload_diagnostics=True` to either call or use `--upload-diagnostics` with `--push-to-hub` to include `s3.json` with the final model.

With `--upload-diagnostics`, Lucid2 updates `diagnostics/progress.json` every 10 completed trials and after a partial interval at the end of screening. The final model includes `audit.json` with the screening history and export checks. You can also enable diagnostics during a local run and publish the resulting export later. Standalone uploads cannot reconstruct missing measurements.

- Compare `audit_runs` across starts and resumes for software versions, kernel configuration, seed, batch size and calibration hashes. Compare response digests only with the same scoring inputs and generation settings.
- Each recorded trial includes elapsed times, host and device memory, allocator fragmentation where available, cache counts and tensor sizes, generation length summaries and stock restoration checks. `strength_parent` identifies the earlier edit behind a refinement. Interrupted trials appear in the next snapshot when the journal contains them.
- `export.reload.match` compares SHA-256 hashes of the replayed and reloaded edited tensors. A null result means coverage was incomplete. The generation check is separate. Check `stock.mismatches` for failed restorations and `stock.checked` for how many tensors were compared.

Diagnostics add synchronization, hashing and memory transfers. Cache sizes count logical tensor bytes and may count shared storage more than once. The audit and progress reports exclude raw prompts, generated text, per-row results and the journal. The separate `s3.json` replay manifest can contain per-row measurements. A failed progress upload leaves the search running.

Set `diagnostics_interval=5` or `--diagnostics-interval 5` to change the cadence. Use `0` for final diagnostics only. Resumed searches count previously completed trials. The journal stays local. Turning diagnostics off later leaves previously uploaded files and history intact.

## License

Distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [acknowledgements](ACKNOWLEDGEMENTS.md) for attribution and research credits.
