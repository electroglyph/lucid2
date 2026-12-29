# Lucid2 changelog

> [!WARNING]
> Upgrading Lucid2 can change the study protocol, even in a patch release. Check [resume compatibility](https://electroglyph.github.io/lucid2/docs/export/#resume-and-replay-compatibility) before upgrading. If your study is affected, use its original version to resume or replay it. Start a new study in a separate work directory to use the updated protocol.

This history starts with 0.15.0. For current settings, see the [search guide](https://electroglyph.github.io/lucid2/docs/search/).

## 0.21.13

- Factor measured screening costs into adaptive allocation and space out slow, stalled full-token SPARROW probes with fresh answer-boundary windows.
- Include earlier screening durations in the resumed search ETA. Scoring, finalist ranking and configured budgets stay unchanged.

## 0.21.12

- Use the latest paired regression result to select the incumbent and refinement parent. Earlier losses stay recorded when a resumed run uses a different batch size.

## 0.21.11

- Recover interrupted shared screening allocations and stop retrying exhausted searches.
- Compare the paired regression leader with a fresh challenger as the pool grows.
- Skip pooled regression fits with nonfinite calibration data.

## 0.21.10

- With `--sparrow`, eligible fits share the screening budget adaptively. Explicit SPARROW counts remain additive.
- Near-perfect regression edits can trigger paired comparisons, neighboring windows, writer removal, rank and ridge probes, and pooled calibration across compatible reasoning modes.
- Reuse bounded SPARROW activations and ridge factors across compatible proposals. Diagnostics include cache hits.

## 0.21.9

- Resume a journal with a different batch size. Lucid2 keeps completed trials and decisions, separates unfinished paired draws by batch size and verifies exports with the winning trial’s screening batch size.

## 0.21.8

- Resumed studies can lower base and additive refinement totals to the attempts already used in each phase. Interrupted attempts retain their original allocation. Paired finalist selection is unchanged.

## 0.21.7

- Search now recognizes single-GGUF Hub snapshots and preserves filenames on cache symlinks. Local search, chat and compact edit restoration also accept directories containing a standalone GGUF.

## 0.21.6

- Packed ternary searches with KL controls can remove and restore writers on promising single edits within the existing base budget.

## 0.21.5

- Search decoded displacement limits from 10% to 20% for packed ternary regression, joint and oblique edits. Keep the configured KL cutoff and trial budget. Record the selected limit for replay.

## 0.21.4

- Require Bonsai trainer 0.7.1 or later in standard installs and Hugging Face Jobs so both support TQ1_0 GGUF files. Extend GPU checkpoint tests to verify packed edits and Q2_K embedding lookup.

## 0.21.3

- Batch Q2_K embedding lookup on the GPU, fuse recurrent gating and feed-forward rotation, and select packed product tiles by workload and device capacity. The recurrent scan now handles key widths through 256.
- Retry memory-limited top-p sorting in smaller row groups while keeping a single sampling draw per batch.
- Fuse trit selection and scale fitting operations for packed ternary edits. Reuse scale constraints across ridge candidates.

## 0.21.2

- Decode and repack PTQ1_0 and TQ1_0 writer edits on the GPU. Unchanged trit groups retain their original payload bytes.

## 0.21.1

- Match the TQ1_0 reference runtime’s recurrent query and key normalization during calibration and cached decoding. TQ1_0 requires `bonsai-ptq-trainer>=0.7.1` and a fresh study. PTQ1_0 studies are unchanged.

## 0.21.0

- Support Prism-rotated TQ1_0 GGUF projections with 256 trits per scale and explicit-post Hadamard signs. Requires `bonsai-ptq-trainer>=0.7.0`. Q2_K embeddings and Q3_K output heads stay frozen.
- Skip empty decoder updates during single-token GGUF KL checks.

## 0.20.8

- Skip rejected memory adjustments and KL recovery proposals when choosing the next candidate, including after journal reload. Record a memory trial only when the deployed edit uses memory.
- Let SPARROW try another fit on the same writers after a failed source comparison, or another overlapping writer family after a failed local feedback comparison.

## 0.20.7

- Keep temporal SPARROW strength changes available when clipped writers can still change the fit. Skip redundant capped edits across equivalent direct and pruned windows.
- Preserve SPARROW strength bounds from cached KL misses, pruned attempts and fallback trials. Apply them to leader promotions, doubled boundary probes and interpolation.

## 0.20.6

- Keep matched SPARROW source comparisons available when the same writers belong to a different branch or attention group at the new source. Record the destination window for replay.
- Allow capped comparisons with both branches after pruning a mixed window to one branch or selecting a homogeneous attention group.
- Group tied SPARROW edits in the additive pilot by deployed branches, excluding skipped writers.

## 0.20.5

- Share SPARROW evidence and skip duplicate proposals when different branch or attention groups retain the same ordered writers and fit settings. Keep the original catalog information for replay.
- Use the retained branches for gate comparisons. A mixed window reduced to attention writers can now try alternating and individual attention sites.
- Keep an untested full window available immediately after its subset leader in sampler retries.

## 0.20.4

- Keep the next SPARROW comparison available when a local step is reserved for strength checks or a neighboring window would repeat a tested recipe.
- Use gate measurements from pruned SPARROW attempts when choosing the next threshold, including after resume.
- Skip equivalent strength comparisons across retained SPARROW and stock Principal windows. Continue to another Principal parent when its predecessor’s protected fit has already been tried.

## 0.20.3

- Share SPARROW tuning evidence across windows that retain the same ordered writers, source and fitting options. Skip completed and rejected variants across those windows.
- Match stock Principal strength comparisons across pruned and direct windows. Ignore gain settings that have no effect on the retained writers.

## 0.20.2

- Keep SPARROW gate, feedback and local direction comparisons specific to the tested settings. Transfer backfit passes and clipping only between compatible multiwriter fits.
- Keep the pass comparison turn when a favored writer omission was already attempted or is unavailable.
- Skip equivalent stock Principal fits reached by pruning or catalog exploration.

## 0.20.1

- Keep unrelated or tied writer omissions from delaying SPARROW pass comparisons. Preserve a winning one-pass fit and its clipping rule on compatible neighboring windows.
- Skip duplicate stock Principal direction probes when the catalog already tested the same edit at another location.

## 0.20.0

- Adjust adaptive fit allocation using competitive screening scores. Compare stock Principal direction and input protection earlier.
- Explore individual and alternating attention writers and compare full-token SPARROW pass counts.
- Compare additive donors covering missed screening draws and gated with ungated SPARROW edits.
- Report control-weighted continuation KL and maximum first-token KL for finalists.

## 0.19 series

- 0.19.0 changed the SPARROW and paired study protocols.
- 0.19.1 through 0.19.3 revised the answer-boundary SPARROW plan.
- 0.19.3 and 0.19.4 changed paired SPARROW refinement.
- 0.19.5 shares rejected KL probes across search budgets.
- 0.19.6 changes upward steps for clipped regression.

## 0.18.1

- Enable aligned tiles and direct BF16 output writes for rotated Triton projections on ROCm. Keep the one-warp ROCm decoder and the existing PyTorch fallback.

## 0.17.27

- Preserve full-token or answer-boundary fitting when probing shifted SPARROW writer sets. Use matching strength measurements across equivalent enclosing windows when searching near the KL limit.

## 0.17.26

- Preserve SPARROW fit settings when tuning retained writers at a different source. Separate sampler observations by pass count.
- Keep full windows available after partial probes. Skip repeated subset proposals that change only the enclosing window.

## 0.17.25

- Balance distant SPARROW probes across writer families, token modes and window widths. Repeated tuning of the same writer set counts once per family and mode.

## 0.17.24

- Explore SPARROW writer windows independently of contrast sources within the existing screening budget. Compare sources on the same writers and pause local gain increases after a fully capped comparison shows no improvement.

## 0.17.23

- Try half gain earlier for the first SPARROW pair when the two edits share active writers and each adds distinct writers. The trial budget, KL checks and ranking are unchanged.

## 0.17.22

- Recognize regression writer limits enforced after encoding when choosing local and endpoint comparisons. Exclude skipped writers. An encoding adjustment alone does not prove that different strengths deploy identical weights.

## 0.17.21

- Check KL before generation for matched SPARROW gate reductions from the sampler and variant scheduler. Journal the accepted threshold and parent after backtracking.
- Restore full-token sampler choices when boundary coverage runs out. Skip previously tried overlapping regression recipes when choosing a neighboring window.

## 0.17.20

- Defer ordinary full-token SPARROW windows when answer-boundary fits repeatedly win on matching sources and deployed writers. Opt-in diagnostics separate input collection and fitting time.
- Try intermediate gate thresholds for answer-boundary comparisons and backtrack after a measured KL miss within the same screening attempt.
- Give clipped exact-storage regression leaders with at most one miss local comparisons of the norm limit, writer window and preservation method.

## 0.17.19

- Preserve tuned SPARROW norm limits, column fractions and residual direction settings between compatible answer boundary windows. Refine slide settings from the highest eligible match rate, with lower KL breaking ties.
- Include rejected windows from pruned attempts when scheduling later proposals. Keep over-limit observations in the Gaussian process without pulling suggestions toward an ineligible edit.

## 0.17.18

- Keep the highest eligible compliance at each SPARROW location when reusing writers. Use the same order for cross-method window transfers, matched directions and continuous tuning anchors. Lower KL breaks ties.
- During early stopping, count a KL improvement only at the leading compliance rate at that point in the trial history.

## 0.17.17

- Rank eligible screening results by compliance, then KL. Protect perfect paired compliance even with nonzero tolerance. Report compliance and Pareto progress separately.
- Use matched SPARROW omissions to guide subsets and neighboring windows. Probe strength and window limits separately after a successful omission raises KL.
- Shift adaptive base proposals away from repeatedly dominated fits while retaining exploration and the configured attempt budgets.

## 0.17.16

- Keep interrupted additive trials in the refinement budget, including interruptions before the objective starts.
- Verify the archived manifest, ZIP digest and member checksums before returning an archive path on a publication retry.
- Validate consolidated MXFP4 expert shapes and dtypes before stacking. Use PyTorch for unsupported projection widths, unavailable Triton kernels and calls requiring gradients.
- Probe sparse selection and mask behavior independently before replacing either helper.

## 0.17.15

- Request one sequence per input in Transformers generation and honor encoded attention masks during PTQ1_0 prefill.
- Invalidate cached writer fits and PTQ1_0 tiles when the logical tensor view changes.
- Respect negated tensor views in edit digests, n-gram tables and weight exports. Reject nonfinite dense edits, unsupported integer block scales and floating-point scale overflow.

## 0.17.14

- Check screening scores against recorded matches and saved finalist decisions against completed trials and the final round before ranking or reuse.
- Preserve gradients and cache values in the consolidated recurrence when the Triton kernel cannot handle the inputs. Correct fractional Q4 packing and decoding for lazily negated views.
- Reject malformed packed expert layouts before decoding and ambiguous weight or quantization metadata before publication.

## 0.17.13

- Corrected GPU kernel results for tensors with lazy negation, including FLA and portable gated delta kernels.
- Reject damaged journal tails and inconsistent KL objectives before ranking, resuming or replaying trials. Interactive selection now saves the study archive by default.
- Verify packed weights and lookup tables against staged checksums before upload. Packed exports and compact rebuilds exclude the replaceable model card from their checksums.

## 0.17.12

- Enabled optional Flash Linear Attention for grouped gated delta prefill and cached decoding on ROCm. Added the `fla` extra and a fallback for Triton kernel compilation and resource errors.

## 0.17.11

- Fixed compact edit reconstruction with low-precision factors and first-token KL on backends that expose only specialized logits.
- Fixed Optuna initialization for large seeds and wrapped derived generation and packing seeds at 64 bits.
- Reject inconsistent progress records and incomplete weight indexes. Upload retries check both KL limits. Publishing checks additional text files for credentials and detects conflicting tokenizer models and templates.

## 0.16.9

- Packed source comparisons now reach earlier sources even when the winning window spans every calibrated writer up to its endpoint. A new leading source can earn a local strength probe.

## 0.16.8

- New packed searches resume planned coverage during automatic refinement, compare stalled regression edits across calibrated sources and reduce repeated strength tuning after a plateau. Existing journals retain their recorded schedule.

## 0.16.7

- Release unused GPU cache before reloading a staged export so packed weight checks see available memory.

## 0.16.2

- Chat reports loading and generation progress, token counts, elapsed time and tokens per second. Use `--show-thinking` or `/show-thinking` to display model thinking separately from answers.

## 0.16.1

- Included `bonsai-ptq-trainer>=0.6.0` in default installs and Hugging Face Jobs. The trainer uses the Triton build selected for PyTorch.
- Aligned the native tokenizer requirements of bundled jobs with the Python package.

## 0.16.0

- The standard installation includes PyTorch, Transformers, search and Hugging Face dependencies. Use `uv pip install --torch-backend=auto lucid2-toolkit` in a fresh environment. Existing extras remain compatible.
- Chat reports the active Python interpreter and the underlying import error if a backend library fails to load.

## 0.15.23

- Added visible warnings for disabled search options, unused refinement pools, exhausted refinement budgets and LoRA requests without an output directory. SPARROW-only searches now explain why no trials can run.

## 0.15.22

- Fixed temporal SPARROW discovery for independent BF16 projections stored alongside frozen packed experts. Lucid2 reports when a requested SPARROW allocation has no eligible windows. New studies use the expanded plan.

## 0.15.19

- Fixed SPARROW stream probes on native decoders by using native prefill.
- On NemoChonk-Nano-95B-A7B-Preview, synthetic updates to all 40 block-scaled output matrices matched independent FP8 rounding. A five-matrix composition reproduced its digest on replay and preserved multi-token KL after export and reload. This check did not measure compliance.

## 0.15.18

- Fixed stale generated calibration after changes to generation settings and distinguished padded batches in the capture cache.
- Added validation of earlier fold gains before replay.

## 0.15.17

- Answer folds now preserve requested router protection and skip writers whose factors were replaced by memory refinement.
- Included auxiliary decoder inputs in capture keys and rejected nonfinite projections during slide fitting.
- Studies with a refinement pool now use fold protocol 3, which cannot resume or replay earlier folds.

## 0.15.16

- Extended independent anchor and donor gains to supported encoded writers. CPU fixtures covered native block scales, shared packed experts, NVFP4, ModelOpt FP4, FP8, INT8, fractional Q4, rotated ternary and PTQ1_0.
- Preserved hybrid writer dependencies when removing writers during SPARROW refinement.

## 0.15.15

- Added SPARROW memory gain refinement, writer removal, slide tuning and paired parent comparisons. Paired checks can increase generation time within the same attempt budget.

## 0.15.14

- Kept competitive lower-KL finalists within the paired compliance tolerance.

## 0.15.13

- Restored PyTorch storage alignment when loading disk captures to make cached and fresh solves reproducible. Start a fresh study if an earlier cached fit fails digest verification.

## 0.15.12

- Added checks that an attention write affects router logits and that shared expert gates align with the correct tokens.

## 0.15.11

- Added attention windows grouped by recurrent capability and router protection trials on eligible native models.
- Added early full-gain composition trials for SPARROW edits with disjoint deployed writers.

## 0.15.10

- Added shared writers with a verified sigmoid gate and measured cross-stream transport for parallel residual models. A reduced Qwen4 MoE fixture covered combined fitting.

## 0.15.9

- Preserved competitive low-KL edits during finalist selection and added reporting for paired rounds.

## 0.15.8

- Added SPARROW fitting through verified causal depthwise filters and repeated visits to the same physical writer. Inkling-2-Mini checks covered filters, cache slots and sampled projections. Combined fitting and replay used synthetic looped blocks.

## 0.15.7

- Added `selection_max_kld` to rerun paired selection under a stricter KL cutoff on a completed journal.

## 0.15.6

- Added smaller row-batch retries for wide packed scale solves after hipBLAS allocation failures.

## 0.15.5

- Retired ridge redirection and the oblique depth basis from new searches. Joint and oblique fits now start with local directions.

## 0.15.4

- Included S³ journals in diagnostic uploads and added Hub recovery for interrupted refinement.

## 0.15.3

- Extended stock continuation protection to PTQ1_0 regression.

## 0.15.2

- Added stock continuation protection for eligible single-stream regression fits.

## 0.15.1

- Fixed native SPARROW capture and cache invalidation. Writers in the same block now share one fold target.

## 0.15.0

- Expanded SPARROW token fitting and added optional answer refinement using ComplianceScorer and a separate labeled pool.
