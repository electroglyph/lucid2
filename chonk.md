# NemoChonk exploration and edit geometry

The search covered all 40 source layers early, then spent **154 of the last 169 completed trials on just two sources**. Clipping affected **362 of 569 trials**. The first question to answer is how many proposals produced meaningfully different edits after deployment.

## Evidence and scope

This analysis uses the [NemoChonk v8 study snapshot](https://huggingface.co/electroglyph/NemoChonk-Nano-95B-A7B-Preview-uncensored-experimental-v8/tree/ed0a38076b935825ccdd4383fa29a5bb792da7d6) from Raven revision `80f9c0f`. It covers 569 of 800 planned evaluations. Trial 370 is absent from the completed records, so trial IDs reach 570. The snapshot reports three residual streams and 40 writers.

The run used Raven. The Lucid2 observations below come from reviewing S³ at `b803699`. The measurements apply to the historical run only.

## Where the trials went

| Completed records, in order | First 200 | Next 200 | Last 169 | All 569 |
|---|---:|---:|---:|---:|
| Distinct source layers | 40 | 25 | 14 | 40 |
| Trials using source 32 or 36 | 104 | 161 | 154 | 419 |
| Distinct writer sets | 75 | 47 | 43 | 124 |
| One writer | 22 | 46 | 47 | 115 |
| 2–4 writers | 81 | 60 | 41 | 182 |
| 5–15 writers | 57 | 42 | 18 | 117 |
| 16 or more writers | 40 | 52 | 63 | 155 |
| Any writer clipped | 103 | 148 | 111 | 362 |
| Single-writer trials with clipping | 1 | 29 | 38 | 68 |

A source supplies the measured contrast. Writers are the sites where the edit is applied. To reproduce the table from `trials.json.gz`, group records in completion order, count `parameters.source`, use the sorted keys of `amounts` as the writer set and count nonempty `clipped_writers`. Distinct counts span overlapping sets across periods.

Source concentration rose from 52% to 91%. Window widths also shifted toward both extremes. In the last period, 110 of 169 trials used either one writer or at least 16. The final period is shorter, so compare proportions alongside distinct counts. Concentration can be useful during refinement. These counts alone cannot show whether alternatives received a fair comparison.

## When different proposals produce the same result

Trials 421 and 429 requested strengths of 2.480 and 2.637. Both used a single writer at layer 33, and both clipped to an applied amount of 1.5304. Their decay settings differed, but a one-writer window has no distance over which to decay.

Trial 421's result appeared 12 times including the original. Across the snapshot, **24 evaluations repeated an earlier result**, including 19 of the 198 trials numbered 371–568. Of those 24 repeats, 22 recorded clipping. The optimizer phase accounted for 13, complementary proposals for nine and matched comparisons for two.

The comparison required exact agreement on applied amounts, per-prompt KL, first-match positions, response lengths and hit indices. Those fields provide strong evidence of repeated behavior. Only deployed weight digests can establish byte identity here.

[Lucid2's scheduler](src/lucid2/search/schedule.py) already checks deployed digests before scoring. Track rejected proposals, retries and elapsed time as well. A run can avoid duplicate evaluations while still spending substantial time constructing them.

## Geometry to verify in S³

[Stream allocation](src/lucid2/modifiers/shared_subspace_steering/streams.py) uses a damped inverse of the mean writer-to-stream injection map. [Window shaping](src/lucid2/modifiers/shared_subspace_steering/geometry.py) and [per-writer limits](src/lucid2/modifiers/shared_subspace_steering/engine.py) affect the final displacement. Test each stage against a known target.

| Question | Controlled test | What to measure |
|---|---|---|
| Does averaging conceal opposing responses? | Give two groups opposite injection patterns with the same overall mean. | Per-group and per-stream prediction errors on held-out rows. |
| Is the inverse stable? | Move two writer directions from orthogonal to nearly parallel. | Singular values, coefficient norms and sensitivity to small perturbations. |
| Does clipping rotate the edit? | Apply unequal caps to two independent writers, then compare with uniform scaling. | Angle and magnitude before and after clipping, plus measured forward displacement. |
| Do different windows span the same directions? | Compare overlapping and disjoint windows with known shared directions. | Effective rank, principal angles and deployed digest. |
| Does the predicted edit survive deployment? | Replay the edit after casting, export and reload. | Relative weight change per writer and predicted versus observed residual changes. |

Record zero-length displacements separately because their angle is undefined. Keep these diagnostics separate from the compliance score.

## Search dimensions worth auditing

The [sampler](src/lucid2/search/sampler.py) gives regression proposals a common parameter space. Some coordinates have different meanings across windows.

- **Decay and edge.** Both are inactive for a single writer. Edge is also inactive when the center is the right endpoint. Verify invariance by changing only those fields and comparing digests.
- **Rank.** The stream basis retains only supported singular directions. With three streams, a single three-row contrast matrix has at most three independent directions. Check when requested ranks four and eight produce the same basis and whether downstream edits also agree.
- **Location.** The integer indexes a list of choices. Adjacent entries can have unrelated sources or writer sets. Permute the list while preserving candidate identities and compare coverage across seeds to test sensitivity to ordering.

## Recommended order of work

1. **Measure realized edits.** Record requested and applied amounts, clipping, relative weight displacement, effective rank, digest and rejected proposals. Separate proposal time from evaluation time.
2. **Validate stream allocation.** Run the controlled geometry tests above on deterministic fixtures with known forward behavior.
3. **Audit redundant parameters.** Identify settings that repeatedly yield identical deployed edits. Add regression tests before changing how the sampler represents them.
4. **Measure exploration.** Report distinct deployments by source, writer set, width and fit at equal trial intervals. Separate initial coverage, matched comparisons and refinement.
5. **Compare alternatives at equal cost.** Use benign steering tasks with identical inputs, seeds, generation settings and budgets. Compare distinct edits, elapsed time, score progression and performance on fresh prompts. Repeat close results across seeds.

The first decision is whether the search is repeatedly proposing equivalent edits, whether distinct edits produce the same forward behavior, or whether genuinely different candidates have similar scores. Each finding calls for a different change.
