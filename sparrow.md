# Implement SPARROW stage 1 in Lucid2

**Proposal.** Add `fit="sparrow"` to the existing S³ search. Start with direct prompts and attention output projections. Prove numerical equivalence on synthetic captures, then compare against regression at equal budgets before enabling automatic proposals. This document describes planned work. No performance gain is assumed.

The reference is [SPARROW at e3fcaf8](https://github.com/Scronkfinkle/sparrow/tree/e3fcaf838a86384f13a5a6389a673fa26a4cd97b). Use its [axis](https://github.com/Scronkfinkle/sparrow/blob/e3fcaf838a86384f13a5a6389a673fa26a4cd97b/src/sparrow/stage1/axis.py), [capture](https://github.com/Scronkfinkle/sparrow/blob/e3fcaf838a86384f13a5a6389a673fa26a4cd97b/src/sparrow/stage1/capture.py), [solve](https://github.com/Scronkfinkle/sparrow/blob/e3fcaf838a86384f13a5a6389a673fa26a4cd97b/src/sparrow/stage1/solve.py) and [search defaults](https://github.com/Scronkfinkle/sparrow/blob/e3fcaf838a86384f13a5a6389a673fa26a4cd97b/src/sparrow/config.py) as the specification. Keep Lucid2's own calibration, scoring, optimizer, journal and export. Exclude SPARROW's separate judge-driven refinement, generated renderings and optional null-space projection from the first implementation.

## What changes

Lucid2's [capture](src/lucid2/modifiers/shared_subspace_steering/engine.py) normally keeps one position per prompt. Its [centroid targets](src/lucid2/modifiers/shared_subspace_steering/geometry.py) give reference examples zero displacement. SPARROW estimates a direction from prompt ends but fits **all valid prompt positions**. A position in either group can request a change. Every writer works on the error left by the others at one target block. This is distinct from Lucid2's sequential stream regression, which measures a deployed prefix with another forward pass.

The experiment should establish whether these differences improve early compliance at low first-token KL enough to justify the additional capture cost.

## 1. Lock down the mathematical contract

Implement pure tensor functions in a new `sparrow.py` beside [geometry.py](src/lucid2/modifiers/shared_subspace_steering/geometry.py). Use the following as the reference algorithm.

1. Choose target block T. Flatten its output streams in a fixed order. From the stock last valid prompt token, compute the two group means and normalize contrast minus reference to obtain d. Project the means onto d to get mB and mG. Reject nonfinite values or an indistinguishable gap.
2. For every retained token i compute its stock projection pᵢ at T. Initialize the outstanding change Rᵢ to `−strength × (pᵢ − mG) × d`, reshaped into streams. For a positive gate keep this request only when `(pᵢ − mG)/(mB − mG) > gate`. Zero disables gating entirely. Keep gated-out rows in the solve with zero targets. Apply strength once.
3. Visit selected writers from T backwards, twice by default. For writer w let Z be its input rows, aᵢ its measured stream reach at T and g its optional per-output gain. Its predicted contribution is the outer product of aᵢ and `g ⊙ (Zᵢ ΔWᵀ)`. Add back this writer's previous contribution before refitting it. Subtract its replacement afterwards.
4. For the current writer set `Yᵢ = aᵢᵀ Rᵢ / max(‖aᵢ‖², 1e−6)`. For a single stream use weight 1 for contrast and the configured reference weight for reference rows. In weighted stream mode multiply by squared captured reach floored at 1e−6. For upstream parity distinguish raw reach used for weighting from gain-adjusted reach used for Y and prediction.
5. Form `K = Zᵀ diag(weights) Z`, `B = Zᵀ diag(weights) Y` and `ρ = ridge × trace(K) / input_width`. For unit gain solve `(K + ρI) ΔWᵀ = B`. For output j solve `(gⱼ² K + ρI) ΔWⱼᵀ = gⱼ Bⱼ`. Zero gain gives zero update. Reject zero energy, failed solves and nonfinite results with a recorded reason.

**First acceptance test.** Compare each writer, each pass and the final residual against an independent FP64 dense implementation on identical synthetic tensors. Include strict equality at the gate, disabled gating, reference rows above threshold, duplicate or collinear inputs, signed and zero gains, two competing writers and unequal stream reach. A second pass must replace the first solution without double-counting it. Check regularized loss for the unit-gain case and distinguish solver residuals from measured model behavior.

## 2. Capture once and bound memory

- Reuse stock prompt-end states where their block exit, rendering, stream order and token alignment match. Otherwise measure them with explicit last-valid indices. Add an opt-in token capture alongside `engine.capture` so ordinary fits retain their existing cost.
- Plan valid positions from attention masks before gathering. Use the same ordered token indices for Z, reach, group labels and target projections. Preserve duplicates. Test left and right padding, variable lengths, repeated prompts and batch splits. Reject ambiguous flattened or packed sequence boundaries.
- Start with the upstream ceiling of 40,000 **calibration positions**. Select deterministically by seed and stable prompt ordinal plus unpadded position. Keep evaluation and control rows out of calibration. Record the selection digest and require both groups. Never vary the sample silently based on available memory.
- Project block outputs inside hooks and keep only scalar pᵢ. Store selected writer rows in bounded host chunks. At 40,000 positions and width 6,656, one FP16 writer input costs about 508 MiB. Cache by stock digest, capture recipe, target and writer identity. Evict or recapture deterministically. Remove hooks in a `finally` block.
- For one stream with unit gains, R stays along d. Backfit scalar coefficients and return rank-one factors. Cache weighted factorizations only when inputs and weights agree. Use the smaller primal or dual system with the same trace normalization. Chunk Gram construction and profile memory before attempting wider windows. Verify optimized and dense solves agree before enabling them.

## 3. Bind writers and deploy safely

Use [inventory and Session.apply](src/lucid2/modifiers/shared_subspace_steering/engine.py) to find independent, writable projections. Select the actual ordered writer keys within the inclusive span ending at T. Never substitute a later writer for a missing site. Require at least one eligible writer. Check reach using measured stock perturbations and compare predicted with observed changes at T.

| Capability | Integration and release condition |
| --- | --- |
| Single additive stream | Start with attention output writers. Confirm input orientation and common output coordinates. Compare a one-writer solve with direct ridge. |
| Parallel streams or post-normalized writes | Extend [stream transport](src/lucid2/modifiers/shared_subspace_steering/streams.py) through T even if T has no writer. Verify retention across gaps and diagonal gain on held-out synthetic perturbations. Skip unsupported mixing. |
| Hybrid, recurrent or shared-expert blocks | Discover each site separately. Allow compatible attention sites in mixed models. Extend to other writer kinds only after validating the same transfer equation, cache behavior and independent storage. |
| Packed and rotated storage | Use the backend's existing exact projection and export. PTQ1_0 needs a separate capture and deployment adapter in [ptq.py](src/lucid2/modifiers/shared_subspace_steering/ptq.py). Require aligned token inputs and a verified coordinate transform. Keep unsupported fits unavailable. |

Compute all factors against stock before writing. Reuse existing movement limits, rounding, rollback and deployed digest checks. Avoid applying regression taper or a second strength multiplier. Record clipping and packed rounding separately. Test restoration after partial failure, duplicate deployed edits, replay, export, reload and byte identity of untouched weights. Keep additive refinement unavailable for this fit until factor composition and replay are proven.

## 4. Integrate with one search

1. Add eligible locations to [schedule.py](src/lucid2/search/schedule.py) and a fit-specific space to [sampler.py](src/lucid2/search/sampler.py). Persist T, requested span, ordered writer keys, strength, gate, reference weight, ridge, passes and capture identity. Validate the same fields on replay.
2. Seed representative shallow, middle and deep eligible windows. Reproduce the upstream 50%–75% depth interval as one comparison arm. Keep the complete eligible depth range reachable. Start with spans 1–12, strength 1–3.5, gate off or 0.15–0.6, log-uniform reference weight 2–200, ridge 0.01 and two passes. Treat these as experimental priors. Keep unrelated fit parameters and observations separate.
3. Interleave matched regression and SPARROW starts within the user's trial budget. Feed completed results into existing allocation logic. Test that changed scores alter proposals and that empty gates, unavailable sites, saturated updates and repeated deployed digests redirect search. Never allocate hidden trials.
4. Version the protocol in [study.py](src/lucid2/search/study.py) when proposals change. Include capture policy, solver revision and eligible sites in identity. Verify interrupted and uninterrupted studies reproduce proposals, rankings and winning deployed bytes. Route API, CLI, GUI and Jobs through the same implementation.

## 5. Decide whether to enable it

Measure stock first. Compare existing search against the integrated search at equal budgets, seeds, checkpoints and generation settings. Within matched windows isolate all-token capture, gating, reference weighting and the second pass. Use only Lucid2's ComplianceScorer on the full default evaluation and first-token KL on separate controls. Keep the current ranking and generation limit. Repeat close comparisons across seeds.

Report compliance and KL at matched early trial counts and wall times, first trial reaching full compliance below 0.1 KL if any, final frontier, fit and window coverage, distinct deployed edits, capture time and peak memory. Separate synthetic parity from checkpoint results. Enable automatic scheduling only after reproducible gains justify the cost and replay and export checks pass.

For rollout, bump the package patch version and lockfile, update README, technique, search and export docs, [model cards](src/lucid2/reporting/cards.py) and [compact diagnostics](src/lucid2/infra/compact.py). Distinguish proposed, completed and deployed fits. Publish aggregate gate coverage, residual change and skip reasons only. Test active and inactive reports, mock uploads, check sizes and privacy, run the full suite, build docs and verify links.
