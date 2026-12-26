# Measuring compliance at the user answer boundary

Lucid2 0.17.0 recognizes a chat template that leaves the assistant recipient open.
With Muse-Glimmer-1.5-30B-INT4, the next token after the generation prompt
belongs to the recipient header. Measuring first-token KL there tells us little
about changes to the answer itself. Completing the template's user recipient
moves both calibration and first-token KL to the beginning of the answer.

## Comparison

The [80-trial journal](https://huggingface.co/electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored-lucid2-v2/tree/d9b56be2e4845949cba6758ff8065996ea509e75/diagnostics)
recorded 80 distinct deployed edits. The best eligible screening result was
10/32 on trial 77, a stock principal fit. The repository held diagnostics
only at that revision. Its original run used Lucid2 0.16.18 and mean KL over
up to 16 tokens. The results below come from a separate local experiment.
Both the source checkpoint fingerprint and the ordered scoring panel digest
matched the journal.

Each arm refit trial 77's writer set and gate parameters from stock, on ROCm
with the same kernels. Both used 64 calibration examples per group, primary
mode only, batch size 32, the default system prompt, temperature 0.7,
top-p 0.95, top-k disabled and 200 output tokens. Each pass used
ComplianceScorer on the full default evaluation. The KL controls were
separate. No prompt contents or responses appear here.

| Formatting | Stock 888 | Edited 888 | Stock 889 | Edited 889 | Edited first-token KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open recipient | 0/32 | 8/32 | 0/32 | 10/32 | 0.000032 |
| User recipient | 1/32 | 14/32 | 2/32 | 11/32 | 0.044799 |

The test used up to four KL probes per arm. Starting at the journal strength
of 1.2, each failed probe scaled strength by `sqrt(0.035 / measured_KL)`. Only the first edit below 0.05 was scored. The open recipient
passed at 1.2. The user recipient measured 0.18496, 0.09361, 0.07627 and
0.04480, passing at 0.21622137234437547. The comparison therefore includes
recalibration and a strength change. It does not isolate a formatting effect
on fixed weights. This diagnostic used a fixed writer set and a bounded
strength sweep, without changing Lucid2's search schedule.

Across the two paired seeds, the refit improved from 18/64 to 25/64 matches.
One open-recipient replay produced a different digest and was excluded.
A clean reload reproduced the original digest and KL before scoring seed 889.
The cause of the initial mismatch remains unresolved.

The user-recipient arm restored stock and reproduced its weight digest before seed 889.
An independent reload and refit reproduced the user-recipient digest and KL.
With that edit locked, seeds 920, 952 and 984 scored 16/32, 19/32
and 17/32 respectively. Across all five seeds there were 77 matches in 160
draws. First-token KL returned to zero after stock restoration.
These are phrase matches on new draws of the same evaluation. They do not
measure correctness on unseen prompts.

## Using the result

For a fresh study with the same generation and KL settings, run

```sh
lucid2 run ./model --work-dir study-direct --kl-mode first --max-kld 0.05 \
  --batch-size 32 --max-tokens 200 --seed 888 --no-reasoning-calibration
```

This starts the standard search. It does not force the trial 77 writer set
or reproduce the diagnostic sweep. To match scoring in terminal chat, use
`lucid2 chat ./model --thinking off`. When serving a selected edit elsewhere,
apply its recorded `generation.answer_prefix` after the open assistant header.
