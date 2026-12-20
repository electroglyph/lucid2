# Shared Subspace Steering port coverage

The reference is the Heretic2 `ternary` tree at `3c24d48c93d53421c47931a23aa6823cc68cdb53`. Lucid2 retains one Shared Subspace Steering study and one ComplianceScorer objective. The audit covers all 31 upstream test modules. The table maps behavior across the two trees. Several upstream tests exercised multiple algorithms in one function, so counting matching test names would overstate or understate coverage.

## Test map

Names below omit `tests/test_` and `.py`. **Adapted** means the tests exercise the corresponding Lucid2 behavior under the current API. **Partial** identifies suites with both retained and omitted work.

| Upstream | Lucid2 tests | Disposition |
| --- | --- | --- |
| `chat_template`, `lfm3_cache` | `s3_prompts`, `s3_calibration` | Adapted. Detect rejected and silently ignored system roles, fold later turns, close existing reasoning openers, preserve decode caches and align renderers. |
| `compliance_scorer` | `compliance`, `study` | Adapted. Match phrases by row, keep repeated draws, reject malformed input and report hits. |
| `dataset_specification` | `s3_runner` | Partial. Ordered sources, custom columns, prefixes, revisions, local slices and disjoint calibration. No implicit dataset publication or visibility policy. |
| `config`, `plugin` | `s3_runner`, `auto` | Replaced by strict S³ settings, one registered modifier, CLI and Python entry points. |
| `keyword_rate`, `ara_lowrank_equivalence`, `ternary_liber` | Retired | No second scorer, stand-alone ARA or separate ternary Liber solver. |
| `liber_conv` | `s3_calibration`, `s3_fits` | Adapted. Trace post-operations, probe leakage and compare cached ridge with a direct calculation. |
| `liber_analysis`, `liber_equivalence`, `liber_joint`, `liber_lifecycle` | `s3_calibration`, `s3_fits`, `s3_runner`, `study` | Partial. Preserve signs, ordering, tiny columns, suppression, independent gradient constraints, replay and rollback. Omit sliced matching, additive combinations and separate export policies. |
| `muse_glimmer` | `s3_q4` | Adapted. Expand fractional groups, preserve offsets, reuse untouched data and check sharded export. |
| `packed_moe` | `packed_moe`, `s3_runner`, `hub_publish` | Adapted. Test arbitrary ternary subranges, changed groups, GPU decode, single rounding, expert storage release and checksum coverage. |
| `residual_streams` | `s3_calibration`, `s3_native` | Replaced collapse-based behavior with independent stream capture and measured write allocation. |
| `raven` | `s3_fits`, `s3_calibration`, `s3_sampler`, `s3_runner`, `s3_prompts` | Partial. Cover split-half sources, shared and local axes, rank collapse, independent locations, endpoint shortlisting, held-out stream predictions, guarded and scaled fits, rollback and replay. Stand-alone ARA arms, paired diagnostic fits and boost profiles are outside the live planner. |
| `raven_architectures`, `raven_properties` | `s3_layout`, `s3_prompts`, `s3_calibration`, `s3_q4`, `s3_native` | Adapted. Check renamed and mixed layers, injection metadata, decoder loading, rendered offsets, archive isolation, PLE data and native tokenization. Transformers handles output-head scaling on its own forward path. |
| `raven_geometry`, `raven_projection` | `s3_measurements`, `s3_calibration`, `s3_fits` | Partial. Check decoded shifts, interference, tied axes, transport, protected spans and full-rank rejection. Omit ARA-specific masks and gain controllers. |
| `raven_sampler`, `raven_controls` | `s3_sampler`, `study`, `s3_runner` | Partial. Fit-specific histories, deterministic proposal replay, matched startup, promotion by compliance, unavailable fits and duplicate budgets. The GP searches strength directly. No legacy queue, second objective or recovery policy. |
| `raven_evaluation`, `raven_measurement` | `compliance`, `study`, `s3_runner` | Partial. Score every evaluation draw, retain lengths and hit indices, resume by identity and verify deployed digests. No paired census, independent finalist loop or automatic journal upload. |
| `raven_memory` | `s3_memory`, `s3_native`, `s3_sampler` | Partial. Check recurrent transport, fused caches, projection budgets, tiled capture, parent choice and exhaustion. Omit separate adapters and drift-driven scheduling. |
| `raven_native`, `raven_packed`, `ternary` | `s3_block_projection`, `s3_packed_projection`, `s3_ptq`, `s3_prompts` | Partial. Test code and scale fits, exchange budgets, rounding, held-out selection, writer intervals, openers and replay. Combined code and scale projection is a storage operation. It does not combine multiple steering fits. The journal replaces the original warm archive and scheduler. |
| `raven_nemochonk` | `s3_native` | Partial. Hybrid cache, tiled prefill, FP32 logits, MXFP4, recurrent updates and native export. Excludes PEFT and ARA-only routed or FFN combinations. |

## Numerical checks against the source

The audit compared 108 ridge updates directly with Heretic2 across FP32 and BF16 weights, three span sizes, three sign conventions, two column rankings and three strength settings including suppression. All outputs matched exactly. A further 135 comparisons matched for shared targets, dual ridge coefficients, distributional transport, stream bases and allocation. With identical token inputs, the reference gradients, protective basis and acceptance gradients matched at batch sizes 1, 4 and 9. Lucid2 closes an existing reasoning opener and leaves templates without one unchanged. These checks cover the individual calculations. The combined planner uses a different trial sequence.

## Reproduce the checks

Run the offline suite from the repository root. The release workflow installs CPU PyTorch and the model dependencies. Two kernel checks need CUDA and the packed geometry check needs the optional Bonsai trainer.

```sh
python -m pip install -e '.[all,torch,dev]'
OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -m pytest -q -rs
(cd comparison && python check_fold.py)
```

The historical `tests/run_tests.py` snapshots include retired algorithms. The replacement integration check uses the bundled label data and a local model. Give each invocation a new scratch directory with room for an export. Review the Python code bundled with the model before allowing custom code.

```sh
python tests/check_checkpoint.py ./models/MiniCPM5-2B ./scratch/mini
python tests/check_checkpoint.py ./models/LFM3-1.7B ./scratch/lfm --custom-code
python tests/check_checkpoint.py ./models/Pack-of-Pups ./scratch/pack --startup 2 --trials 9
python tests/check_checkpoint.py ./models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf ./scratch/bonsai --startup 2 --trials 5
```

The check compares a split run with an uninterrupted run, verifies unique digests, replays a ranked trial and runs a fresh trial on the export. For the packed MoE fixture it also verifies that only the shared weight file changes in the checksum manifest.

## Evidence and limits

The two dense studies matched uninterrupted runs across 15 trials each. The four-stream archive resumed from four to nine trials and the GGUF from two to five. Both packed exports loaded for a fresh trial. Hub staging preserved every file named in the packed archive manifest with diagnostics disabled. Uploads use mocks.

These checks use eight calibration examples per group, four evaluation draws, eight generated tokens and seed 888. They establish compatibility. They cannot establish quality, convergence or equivalence to historical model hashes. A quality comparison needs matched total budgets, repeated seeds and fresh evaluation prompts.

The [published full-model studies](../README.md#published-full-model-studies) include Muse Glimmer, NemoChonk and Qwen4. The current Lucid2 regression suite uses fixtures for these architectures. The Tekken boundary test substitutes a codec with known byte pieces. Real distributed jobs and Hub publication were not exercised.
