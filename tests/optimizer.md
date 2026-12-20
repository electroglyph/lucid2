# Evaluating the optimizer

Run from the repo root with the search, torch and dev extras installed. The benchmark runs on CPU without downloading a model.

```sh
python tests/check_optimizer.py --seeds 10 16 23 34 63 85 --budgets 8 20 36 --output /tmp/reference.json
# After changing the optimizer, repeat with the same inputs.
python tests/check_optimizer.py --seeds 10 16 23 34 63 85 --budgets 8 20 36 --against /tmp/reference.json --output /tmp/candidate.json
# Check that pausing and resuming reproduces an uninterrupted run.
python tests/check_optimizer.py --cases tradeoff decoy mixed --seeds 12 28 --budgets 8 16 --verify-resume --output /tmp/resume.json
```

The benchmark sets the KL ceiling above every attainable value so that it measures search and ranking across the complete grid. Separate study and export tests check the production ceiling. The fixture supplies a reversible model with a finite set of distinct edits. The production scheduler, journal, phrase scorer, first-token KL measurement and winner selection run normally. The harness enumerates the grid independently to find the true optimum under its evaluation rule. The uniform baseline starts with the same deployments and then samples the remaining distinct edits without replacement. It knows which edits are possible and unique, giving it an advantage on clipping and unavailable fits. A budget counts distinct scored edits. Inspect attempts, duplicate counts and elapsed time for additional cost.

## Reading the results

- **Search regret** measures the gap between the best possible utility and the best utility sampled. The regret curve, longest stretch without improvement and trials since the last gain show whether more trials helped. A plateau can also mean the optimum was already reached.
- **Selection regret** measures the gap for the actual winner. The excess over search regret comes from ranking. The benchmark fixes the KL scale at the median positive KL across the entire grid for both policies. Production estimates it from observed trials. Both use the equal-axis distance described in the README.
- **Held-out regret** evaluates the same winner on clean outcomes. Only the noisy fixture perturbs training matches. Its perturbation is fixed per edit and seed.
- **Frontier coverage** measures the fraction of attainable area covered by the sampled compliance and preservation pairs, relative to the origin. Higher is better. Inspect the raw trial trace to see which trade-offs were missed.
- **Comparison deltas** subtract the reference from the candidate. Lower regret and higher coverage are better. Keep seeds for final evaluation separate from tuning. If changing startup itself, run separate reports and examine startup coverage before attributing changes to refinement.

The cases cover competing objectives, a misleading early winner, a single isolated optimum, clipped parameters, ties, either objective held constant, uneven window counts, mixed fits, unavailable gradients and noisy observations. A source, writer set, fit and quantized strength or preservation level define a synthetic edit. Other parameters have no effect. Use real checkpoint trials to validate deployment, generation and generalization.

## Version 0.3.0 benchmark

Mean selection regret across the 11 cases and six seeds in the first command, with four startup trials per run. The undamped variant uses the same joint objective without shrinking sparse continuous proposals toward the best observed fit.

| Budget | Uniform | Undamped | 0.3.0 |
| ---: | ---: | ---: | ---: |
| 8 | 0.1544 | 0.1678 | 0.1416 |
| 20 | 0.0986 | 0.1112 | 0.0996 |
| 36 | 0.0813 | 0.0788 | 0.0668 |

At 36 trials the optimizer covered 90.2% of attainable frontier area versus 86.5% for uniform. It had lower mean regret on the decoy case (0.0072 versus 0.0574) and higher regret on the isolated optimum (0.4687 versus 0.3750) and trade-off (0.0941 versus 0.0454). Six seeds give limited precision. These results describe this grid and budget only.
