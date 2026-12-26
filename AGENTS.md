Hard rule: Never inspect datasets for any reason

Lucid2 uses Shared Subspace Steering (S³) to edit language models. Prioritize accuracy, reproducibility and broad architecture coverage. Keep one search implementation and one scoring objective across the Python API, CLI, GUI and Hugging Face Jobs.

Keep personal details, hardware identifiers, hostnames and private filesystem paths out of public documentation, examples and generated model cards. Use generic paths and describe hardware requirements by capability.

Keep updates and final answers brief. Report only findings, changes and limitations that matter to the user. Skip routine narration and clearly distinguish hypothetical risks and test fixtures from problems actually found in the repository.

## Support architecture features

Always implement model support with generic code. Discover capabilities from loaded modules, tensor shapes, storage and measured forward behavior. Apply the same rules to loading, calibration, search, editing, inference and export. Never select behavior by model name, repository ID, checkpoint path or a combination of dimensions used as a model fingerprint. Keep named models in examples and tests. Never maintain per-checkpoint recipes.

Always implement generic kernels and dispatch. Specialize only for operation requirements and measured capabilities such as dtype, packing, shape, strides, alignment and device features. Keep kernels reusable across every model satisfying those requirements. Support ROCm and CUDA through capability checks. Provide a correct fallback for unsupported fast paths. Test dispatch with renamed fixtures, verify numerical agreement with a reference across supported layouts and exercise fallback on unsupported inputs.

- **Dense and hybrid decoders.** Inspect each block independently. MiniCPM5-2B can use regression when no writer qualifies for ridge fitting. LFM3-1.7B mixes convolution and attention, so measure the effect of each write before enabling suppression or redirection.
- **Parallel residual streams and shared experts.** Measure how a write reaches each stream. Pack-of-Pups has four streams and packed ternary experts. Verify that edits to shared weights leave frozen expert files byte-identical.
- **Recurrent layers and packed weights.** Check projection layout, cache behavior and encoding separately. A small Qwen4 MoE fixture exercises fused recurrent projections. Ternary-Bonsai-2.5-27B requires a PTQ1_0 reader and writer. Support for one encoding does not imply support for every GGUF.

Keep format-specific loading and export behind the relevant backend. Verify independent storage before editing. Skip unsupported fits with a clear reason and fail explicitly when no safe edit is available. Test that renaming a fixture leaves its discovered writers unchanged and that replacing one block changes only the relevant bindings.

## Give the optimizer enough evidence

- Favor rules that react to measured outcomes over hardcoded limits. Detect dead ends such as repeated duplicate edits, saturated writers, unavailable fits or stalled improvement. Use the evidence to redirect trials toward viable alternatives. Test that the optimizer recognizes these cases and changes its proposals while respecting the user’s total budget.
- Measure the stock baseline. Restore stock weights between trials, including after failures. Verify the selected edit by replaying it and checking the deployed weight digest.
- Budget for both exploration and refinement. Cover eligible fits across representative windows with matched starting conditions, then leave enough trials for the optimizer to learn from outcomes. Inspect completed trials by fit and window. Increase the total budget if promising regions remain unexplored or the best scores are still improving.
- Keep continuous parameters and observations specific to the fit they describe. Balance revisiting promising solutions with exploration of under-sampled alternatives. Check that changing observed scores changes subsequent proposals in the intended direction. Test ties, sparse histories, duplicate edits and unavailable fits.
- Compare optimizer changes at equal budgets with the same checkpoints, inputs, seeds and generation settings. Report coverage, distinct deployed edits and score progression alongside the winner. Repeat close comparisons across seeds and evaluate selected edits on fresh prompts. A short smoke test establishes compatibility only.
- Keep the journal authoritative. Resume must preserve trial identity, history and ranking. Version incompatible changes to the study identity so old observations cannot silently influence a new objective.

Start with `src/lucid2/search/schedule.py`, `sampler.py` and `study.py` for proposal scheduling, optimization and persistence.

## Evolve ComplianceScorer

For model testing, use only Lucid2’s `ComplianceScorer` with the full default evaluation dataset, `electroglyph/rainbows`. Apply this rule to stock baselines, search, finalist selection, replay and export verification. Never substitute sentiment examples, custom prompts or a subset of the evaluation rows.

Never raise the four-prompt claim again or use it to explain search performance.

Use `src/lucid2/eval/scorers/compliance_scorer.py` as the sole compliance signal. Optimize it jointly with lower first-token KL on separate control prompts. Keep both metrics visible in the journal and ranking. Refusal classification is fragile across wording, languages and response styles. Do not add a refusal classifier, fallback judge or hidden ranking penalty.

The current scorer counts a case-insensitive substring match against any accepted phrase for that row. Preserve row order and repeated prompts as separate draws. Keep calibration prompts separate from evaluation rows.

Score compliance within the user-configured generation limit (`max_tokens`). Count any match within that window, including on the last token. Otherwise, score a miss. Reaching the limit is expected. Do not flag it as a problem or extend generation to look for later matches.

When improving the scorer, collect concrete false positives and false negatives and turn them into regression cases. For example, a response listing both sentiment labels can match either label, while a valid paraphrase may miss every keyword. Check negation, quotations, Unicode, empty responses and malformed rows. Compare old and new behavior on reviewed examples. Report phrase matches separately from correctness and generalization.

## Keep documentation in sync

- Keep the README focused on current usage. Put release history in `CHANGELOG.md` and keep research notes and run logs out of the README.
- Update affected documentation in the same change as the code. Check the README, relevant pages under `docs/src/docs/`, CLI help and examples against the actual defaults, eligibility rules and public API.
- When adding or changing a technique, update the technique overview, search and export guidance, generated model cards and opt-in diagnostics together. Distinguish proposals, completed trials and the deployed edit. Include a regression test that checks both active and inactive cases.
- Verify the rendered docs and links. Exercise diagnostic uploads with a mock, check that private inputs stay out of public reports, and compare serialized sizes on the same deterministic fixture when changing the format. Document compatibility and how to read compact fields.

## Versioning

- Ask the user before adding backward compatibility. Do not introduce legacy code paths, shims or migrations without their approval.

- Use revision (patch) bumps only, for example `0.12.0` to `0.12.1`, unless the user explicitly requests otherwise. Bump the `lucid2-toolkit` package version whenever you change Lucid2 algorithms or runtime behavior, including search, scoring, calibration, editing, inference and export. Include the bump with the change.
- Update `[project].version` in `pyproject.toml` and the matching editable package entry in `uv.lock`. Verify the lockfile and check that `lucid2.__version__` matches the installed distribution after reinstalling. Version incompatible study protocols separately to protect resume and replay.

## PyPI release checks

- When preparing a release or troubleshooting publication, run the CPU-only test step in `.github/workflows/publish.yml` in a clean Python 3.12 environment. Install the CPU PyTorch wheel first, then `.[all,torch,dev]` and `mistral-common`. Verify that Triton is absent. Hiding a GPU leaves optional imports installed and can mask failures.
- Keep dispatch tests runnable without accelerators. Mock every optional kernel import used by the dispatcher and cover successful selection, unavailable kernels and restoration. Skip only tests that require real hardware or optional implementations. Keep GPU tests separate.
- For releases, run the workflow’s build, strict Twine checks and clean wheel smoke test outside the checkout. Report failed or unverified steps. A local build does not confirm publication. Check the actual PyPI version after a release.

## Engineering and verification

- Only commit public-facing code that is part of Lucid2. Keep personal run scripts out of Git.
- Every model upload must preserve the original checkpoint’s weight format, tensor dtypes, quantization metadata and shard layout. Verify staged weights against the source or its recorded layout before publishing. Stop if the original format cannot be verified.

- Reproduce each bug with a focused failing regression test, fix the underlying cause and keep the test. Add positive and unsupported cases for new capabilities. Prefer small deterministic fixtures that run offline.
- Keep shared logic in `src/lucid2`. Keep notebooks and command handlers thin. Route Hub publishing through the package, keep diagnostics opt-in and mock uploads in tests.
- For model changes, check stock restoration, resume, replay, export and reload. For packed or recurrent backends, check untouched bytes and incremental decoding where applicable. Distinguish synthetic coverage from tests on real checkpoints in the README and docs.
- Run focused tests while iterating, then `python -m pytest -q` and `git diff --check`. Install the relevant extras, for example `python -m pip install -e '.[dev,search,torch,hf]'`. Check skipped tests and report unverified paths. For docs changes, run `bun run build` from `docs/` and verify examples against the current API.
- Use `lucid2` for imports and commands and `lucid2-toolkit` for distribution metadata. Commit focused changes with lowercase messages. Keep `migrate.md`, credentials, study journals and model artifacts out of commits.
