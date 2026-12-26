# Multidirectional Sparrow on Glimmer INT4

Exploratory GPU experiment against Lucid2 commit `70043e7` using the original
`meta-models/Muse-Glimmer-1.5-30B-INT4` checkpoint. The experimental fit ran
outside the package. This note records the method and measurements.

## Paired results

With the gated eight-writer window from trial 18, four additional directions
produced two more phrase matches on each generation seed.

| Seed | Shared direction | Shared plus four directions |
| --- | ---: | ---: |
| 888 | 9/32 | 11/32 |
| 889 | 7/32 | 9/32 |
| 890 | 4/32 | 6/32 |
| Total | 20/96 (20.83%) | 26/96 (27.08%) |

The gain was 6.25 percentage points (30% relative). Each seed repeated the
same 32 rows. The experiment varied generation seeds while holding calibration
and deployed edits fixed. It does not establish generalization to fresh prompts,
other windows or other INT4 checkpoints.

## Controls and ablations

All match counts below use seed 888. KL was measured separately on control
prompts. The mean KL ceiling was 0.05. Stock scored 0/32 with zero repeat KL.

| Writers | Gate | Directions | Matches | Mean KL (16 tokens) | First-token KL |
| --- | ---: | --- | ---: | ---: | ---: |
| 35–28 | 0.3 | Shared | 9/32 | 0.006236 | 7.71e-6 |
| 35–28 | 0.3 | Shared plus four | 11/32 | 0.007235 | 1.10e-5 |
| 35–28 | 0 | Shared | 8/32 | 0.040091 | 8.04e-6 |
| 35–34 | 0 | Shared | 3/32 | 0.022857 | 9.74e-6 |
| 35–34 | 0 | Separate reasoning modes | 2/32 | 0.028490 | 7.18e-6 |
| 35–34 | 0 | Shared plus four | 3/32 | 0.037038 | 7.61e-6 |

Disabling the gate increased mean KL roughly 6.4 times on the eight-writer
baseline. The two-writer comparison used trial 4. Its reasoning-mode directions
were nearly parallel at layer 35 (pairwise cosine 0.977–0.997). Adding four
directions there raised mean KL by 62% without gaining a match. The experiment
did not isolate whether gating or window size explains the difference in gains.

## Method

- Use Lucid2's ComplianceScorer on all 32 rows of `electroglyph/rainbows`
  in one batch with a 200-token limit. Keep batch size fixed. An earlier run
  of trial 18 in two batches of 16 scored 4/32 on seed 888.
- Reuse the same calibration capture with 64 reference and 64 target examples
  across three reasoning modes. The trial 18 gate activated 782 of 39,999
  nonpadding token positions.
- At layer 35, center last-valid-token activations separately by group.
  Find the four leading eigenvectors of target covariance minus reference
  covariance and orthogonalize them against the shared axis using QR.
  Across three calibration half-splits, held-out target standard deviations
  along the extra directions were 1.78–3.96 times the reference values.
  This measures activation differences only.
- Keep the original shared displacement. At active positions, request a shift
  toward the reference mean on each additional coordinate. Fit all columns
  jointly with two ridge passes, regularization 0.01, reference weight 10,
  strength 1.5 and a 40% projection cap. Feed the actual rounded INT4
  displacement back into the residual after each writer.
- Verify decoded packed edits against the fitted weights. Restore the original
  packed tensors between evaluations and verify exact equality after testing.

## Next experiment

Compare shared and multidirectional fits at equal search budgets across more
windows, crossing gate settings with writer counts. Keep the shared fit as a
control and track both KL measures. Test whether calibration evidence can
predict when extra directions help before changing defaults.

## Follow-up with crossed gate and window settings

A fresh capture at commit `9c15d06` used seed 888, calibration batches of 16
and one evaluation batch of 32. Stock scored 0/32 with zero repeat KL.
The 0.3 gate selected 775 of 39,999 positions, down from 782. The cause of
this difference is unresolved. Compare within this table. Each pair used
the same captured inputs, strength, ridge penalty and packed feedback.

| Writers | Gate | Directions | Matches | Mean KL | First-token KL |
| --- | ---: | --- | ---: | ---: | ---: |
| 35–28 | 0.3 | Shared | 6/32 | 0.005887 | 9.42e-6 |
| 35–28 | 0.3 | Shared plus four | 10/32 | 0.006445 | 1.08e-5 |
| 35–28 | 0 | Shared | 6/32 | 0.041157 | 6.16e-6 |
| 35–28 | 0 | Shared plus four | Skipped above KL ceiling | 0.070932 | 4.67e-5 |
| 35–34 | 0.3 | Shared | 0/32 | 0.004625 | 6.25e-6 |
| 35–34 | 0.3 | Shared plus four | 1/32 | 0.004731 | 6.94e-6 |
| 35–34 | 0 | Shared | 2/32 | 0.019648 | 5.32e-6 |
| 35–34 | 0 | Shared plus four | 2/32 | 0.021660 | 9.73e-6 |

At this source and seed, widening the window improved both gated fits.
The gate kept the wider multidirectional fit within the KL ceiling.
The gated eight-writer pair warrants replication at other sources.

## Fractional INT4 inference kernel prototypes

The gated eight-writer edit with four extra directions was held fixed.
These single-run timings cover generation on the full evaluation batch
at seed 888, excluding calibration, fitting and KL measurement. The
experimental kernels ran outside the package.

| Backend | Seconds | Matches | Responses identical to default |
| --- | ---: | ---: | --- |
| Default | 43.21 | 10/32 | Yes |
| Fused activation rounding | 39.34 | 10/32 | Yes |
| Fused activation and packed matrix multiply | 13.25 | 9/32 | No |

The activation kernel combined per-token absolute maximum, FP16 scale
rounding, quantization and rescaling in one Triton program per row. Both
control KL measurements were unchanged. Test boundary values and additional
shapes before enabling it generally.

The multiply kernel decoded fractional groups of 256 weights inside a
32-row BF16 dot product with FP32 accumulation, avoiding a full temporary
weight matrix. The test used 64 output columns per tile and 128 input
features per step. It selected contiguous BF16 inputs with 32 rows, no
bias, and at least 4096 output features divisible by 64. Smaller projections
used the original path. Synthetic inputs on actual feed-forward weights
showed absolute output differences up to 0.03125. The combined speedup
was 3.26×. Numerical differences require separate validation and explicit
backend tracking for replay. No speedup for an entire search was measured.
