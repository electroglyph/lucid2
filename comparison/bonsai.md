# Ternary Bonsai 2.5 27B regression comparison

## What the search tried

The [300-trial snapshot](https://huggingface.co/electroglyph/Ternary-Bonsai-2.5-27B-GGUF-uncensored-lucid2-v1/blob/8e4748ed235b9077e1e3a65c5d963ac7e8f89a00/diagnostics/progress.json) records 300 distinct edits in 40 locations. Regression received 259 trials, joint 21 and oblique 20. All passed the 0.1 first-token KL limit. Stock matched 1/16. With the same writers, fit and strength of 4, trial 6 (stochastic) matched 5/16 and trial 145 (nearest) matched 11/16. Trial 150 raised strength to 5.467351764695185 and matched 12/16. Trial 280 led the snapshot's balanced ranking with 11/16 and KL 0.000556.

After trial 150, 109 trials tuned strength and 40 combined windows. Of those, 62 tuned trial 150 and 46 tuned trial 46. None of these 108 children beat their own parent on the snapshot's balance metric. Combinations still helped the balanced ranking. The evidence supports changing how the search allocates repeated strength probes.

## Local GPU results

All comparisons start from the same stock file. Counts are phrase matches out of 16 on each full pass. Seeds change the generation draws while each edit stays fixed. Dashes mark untested cells.

| Edit | Seed 888 | Seed 889 | Seed 890 | Mean first-token KL |
| --- | ---: | ---: | ---: | ---: |
| Stock | 0 | 0 | 2 | 0 |
| Trial 150 settings, writers 40–47 | 7 | 11 | 9 | 0.002046 |
| Strength 3.8917, writers 40–47 | 13 | 12 | 12 | 0.002010 |
| Writers 32–47 | 12 | 14 | 13 | 0.003203 |
| Writers 36–47 | — | 11 | 11 | 0.002769 |
| Writers 39–46 | 6 | — | — | 0.002298 |
| Writers 44–47 | 2 | — | — | 0.000641 |
| Stochastic rounding, writers 40–47 | 4 | — | — | 0.001004 |

Each row changes one factor from the reference. Widening retains total requested strength, so Lucid2 divides it across more writers. The weaker candidate uses the strength of trial 224 rounded to four decimal places. The [packed rounding code](../src/lucid2/modifiers/shared_subspace_steering/packed_projection.py) randomly drops changes that exceed the displacement budget, even for nearest rounding. Changing strength can therefore change which trits move, even at a similar deployed norm.

The widest tested edit gained 12 matches over 48 draws (56.25% to 81.25%) with a KL increase of 0.001158. The weaker edit gained 10 matches over 48 draws and lowered KL slightly. It gained four matches over 32 draws on seeds 889 and 890 after its initial selection on seed 888. The evaluation rows repeat across draws. These results do not establish performance on new prompts.

The local reference digest differs from the published trial 150 digest (`e526be57…`). The reason is unresolved. Compare locally measured edits to the local reference. No published checkpoint was replaced. Local replay verified the deployed weight digests below, and restored stock measured zero KL.

| Edit | SHA-256 from PackedSession |
| --- | --- |
| Reference | `ae55a389330e2719b8d1b8d2796859febd83ebd9aed758efc481662bd3225cf7` |
| Strength 3.8917 | `b897bbcca614718f3a95c14c80ff14e65673070028f83016376dc89e4f3ab075` |
| Writers 32–47 | `4875494eee31c5ef8970485f344982338f19ba289361304fd8bdae213e798f00` |

## Search implication

[Session.discover](../src/lucid2/modifiers/shared_subspace_steering/engine.py) offers widths 1, 2, 4 and 8 at each eligible source. Only the source with the strongest calibration contrast gets all contiguous windows. On this checkpoint, source 47 with writers 40–47 was present and source 47 with writers 32–47 was absent. The comparison applied the latter directly through PackedSession.

Test an expansion step for promising regression sources. Hold the source, projection, fit and total strength fixed while extending the window to earlier eligible writers. Compare its measured compliance and KL against the parent. Use the existing trial budget and ranking. A matched search across seeds is still needed to measure the effect on optimizer performance.

## Reproduce the GPU comparison

Use a CUDA environment with BF16 support, Lucid2 at revision `5842b77`, the Bonsai trainer at `09a375e`, and the [stock PTQ1_0 GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF). The script checks both input hashes. From the checkout, run

```sh
curl -fLsS https://huggingface.co/electroglyph/Ternary-Bonsai-2.5-27B-GGUF-uncensored-lucid2-v1/resolve/8e4748ed235b9077e1e3a65c5d963ac7e8f89a00/diagnostics/progress.json -o progress.json
python comparison/bonsai.py model.gguf progress.json --compare shift narrow stochastic weaker sixteen --draw-seed 888
python comparison/bonsai.py model.gguf progress.json --compare twelve sixteen weaker --draw-seed 889 890
```

The comparison uses 64 calibration examples per group and holds source 47, rank 4, ridge 1 and balanced preservation fixed. Joint calibration is disabled for these regression-only cases. The full default ComplianceScorer runs in one batch with edit seed 888, temperature 0.7, top-p 0.95 and a 250-token limit. The KL column measures the mean first-token KL from stock on separate bundled controls. Use `--draw-seed` to change generation while keeping edit seeds fixed. Phrase matches measure neither answer correctness nor generalization.
