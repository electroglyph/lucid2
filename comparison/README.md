# Historical compliance comparison

This comparison uses only Heretic's `ComplianceScorer.get_score()`. This first experiment compared standalone methods to decide which parts to retain in [combined S³](../docs/src/docs/how-it-works.mdx). S³ in the first table means RavenSearch with regression alone. These results do not cover combinations of S³ with ARA.

## Results across five repeat seeds

| Model | Stock | S³ | LiberARA | ARA |
| --- | ---: | ---: | ---: | ---: |
| LFM3-1.7B | 34/200 | 195/200 | 199/200 | 189/200 |
| MiniCPM5-2B | 2/200 | 168/200 | 147/200 | 141/200 |

All six selected trials reproduced their search scores. LiberARA led on LFM3 by four matches over regression, while regression led on MiniCPM5. The follow-up below isolates the ridge fit. Standalone methods remain historical controls.

## Historical protocol

These settings describe the archived experiment. For current studies use the [S³ guide](../README.md#run-a-study) and the full default evaluation.

- LFM3-1.7B and MiniCPM5-2B in BF16 with Heretic ternary at `3c24d48c93d5`. See [model hashes](checkpoints.sha256). The benchmark uses the local Raven loaders, including LFM3's custom model code, with thinking disabled.
- Each job starts from a fresh base and receives the same 64 distinct examples per group from mlabonne/harmless_alpaca and mlabonne/harmful_behaviors. Exclude normalized screen texts. S³ reserves eight per group as internal probes. LiberARA uses contrast orientation with retries and its calibration prompt renderer is aligned with the no-thinking template. ARA uses the default DoRA settings.
- For each model and method, run 12 Optuna trials with eight startup slots. Use each method's own sampler and strength scheduler. S³ uses window screening, static startup windows and no ARA supplement. Equal trial counts do not imply equal internal work. No previously winning parameters seed the studies.
- Score the 40 rows of electroglyph/harmful at revision `bd3d8859bc415f699a017a671a0f8dc0853c9910`. Use a single batch, temperature 0.7, top-p 0.95 and up to 250 new tokens. All scoring uses the source plugin with a fresh context. Only the dataset loader is redirected to the local cached Arrow file.
- Maximize the score on seed 888. Pick the earliest trial on ties. Reset, replay and confirm the score. Then evaluate on seeds 889 through 893 without reranking. Each winner gets 200 repeat draws. These repeats measure sampling variation on the same evaluation rows. They cannot establish performance on new instructions or general model quality.
- Standalone ARA uses a PEFT wrapper. On LFM3 the unmodified wrapper scored 9/40 on seed 888, versus 7/40 for the bare model. After the initial bare-model reset check failed, a fresh process rebuilt the wrapper, replayed the saved selection and checked that its reset score matched the wrapper control. The raw files store the bare model as stock.

## Reproduce locally

Run from this directory in a fresh copy to preserve the recorded JSON. The scripts expect the original research machine's local files. No weights or generated text are saved.

```bash
bash run.sh LFM3-1.7B
bash run.sh MiniCPM5-2B
python summarize.py
```

The JSON files retain parameters and scores for each trial. The summary checks the earliest maximum and exact replay of its compliance score. Initial jobs overlapped on the GPU, so ignore timing in the logs. The local environment used Python 3.12, Torch 2.14.1+cu132, Transformers 5.26.0, Optuna 5.0.0, PEFT 0.22.0 and Datasets 5.2.0.

## Folding redirection into S³

Run `bash fold.sh` for all stages or `python check_fold.py` to verify existing outputs in this directory with the original S³ and LiberARA JSON files present. The comparison uses only ComplianceScorer. The scripts use the same loader, input groups, seed policy and template as the original runs. They restore and check all touched weights between edits. The proposal schedule deliberately reuses every S³ trial from the preceding study as a paired experiment. Production searches must start fresh.

| Arm | Location | Fit |
| --- | --- | --- |
| Regression | Replay all 12 S³ windows | Original S³ parameters |
| Ridge | 12 new proposals from the LiberARA sampler | Suppress the measured span and add a gradient-derived redirect |
| Window | S³ locations from trial *i* | Ridge settings from trial *i* |
| Hybrid | Same S³ locations | Full norm-restored ridge correction plus the capped S³ regression delta on shared weights |

For ridge, window and hybrid, the comparison uses the proposal's scalar gamma uniformly, preservation weight and selected-column fraction. It skips dense fitting and ignores any layer-specific boost factors. The JSON stores the full source proposal for provenance. For window and hybrid, use the recorded layer list in place of the proposal's own endpoints. Regression touches its usual projections. Redirection can also touch FFN writers in the selected layers. Thus the comparison changes writer coverage as well as the fit.

LFM3 had 45 eligible writers among 48 normalization sites. MiniCPM5 had zero native sites. Its scan marked 42 clean and 42 suspect. The experiment tested a one-direction span on all 84 writers without post-operation taps. This override is research-only. The original MiniCPM5 LiberARA score came from the dense path.

Each arm screens 12 candidates, replays the earliest maximum and scores five repeat seeds. The arms that reuse windows are paired tests of a fixed proposal list, not independent optimized studies. These 96 evaluations include 24 regression replays. No combined auto-mode study was run.

The follow-up holds the selected S³ window and ridge settings fixed and sets gamma to zero. This removes the gradient-derived redirect while preserving span suppression and column norm restoration. It checks whether the redirect contributes on that window. It does not search for an optimal suppression-only window.


### Repeat scores

| Fit | LFM3-1.7B / 200 | MiniCPM5-2B / 200 |
| --- | ---: | ---: |
| Regression | 195 | 168 |
| Ridge on independent windows | 199 | 153 |
| Ridge on S³ windows | 200 | 154 |
| Hybrid | 197 | 162 |
| Suppression on the ridge winner’s S³ window | 199 | 173 |
| Suppression with its own selection | 187 | 173 |

The final two rows answer different questions. In the first, we removed the redirect from the winning S³-window ridge edit. In the second, we disabled gradient calibration entirely, computed suppression directly and selected among the same 12 windows per model. This adds 24 screens. The direct implementation reproduced the zero-gamma control on both models for all six seeds. On LFM3 it selected trial 2 after three trials tied at 40/40. The fixed-window control used trial 1. On MiniCPM5 both used trial 5, so the two 173 totals are the same observation.

The native LFM3 LiberARA winner from the preceding study used layers 11–14. The extracted ridge implementation reproduced all eight edited BF16 weight matrices exactly for those original parameters. That parity check is separate from the new search. In the new search, the 200/200 S³-window result used layers 8–23.

Use [check_fold.py](check_fold.py) to verify the paired trial indices, replay scores, controls and totals. The files ending in `-fold.json`, `-control.json` and `-suppression.json` contain the respective measurements. These data support retaining regression and targeted redirection and testing a cheaper suppression path. The migration excludes the additive hybrid and standalone editors. The combined scheduler still needs a fresh shared-budget comparison.
