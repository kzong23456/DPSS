# DPSS

**Does Pose Selection Saturate? The Role of Experimental Information in Protein–Ligand Cofolding**

How much of the performance of a pose selector comes from agreement with experimental contacts? This repository refits the selectors on the same candidate sets and held-out systems. It also separates ranking errors from queries where no recorded pose meets the success criteria.

## Run the analysis

Use Python 3.11–3.13 in a clean environment. The reference run used Python 3.13 and the versions pinned below. No GPU, credentials, dataset downloads or pretrained weights are needed for this analysis.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python reproduce.py
```

For the complete analysis, including the budget sweep, paired intervals, separate PDB-entry holdouts and five repeated partitions, run

```sh
python reproduce.py --full --out results
python verify_results.py results
```

Run without Python's optimization flag so that the numerical checks remain active. Outputs are written beneath the chosen directory. Use a fresh directory for each run. The default command fits both cohorts and produces the diagnostic tables. The full command additionally refits the controls for all candidate budgets and repeated splits. It runs serially with one numerical thread.

## Reference results

A query succeeds if the selected pose passes the 26 chemical checks and has ligand RMSD at most 2 Å. The oracle records whether **any** pose in the same pool meets both conditions. A pose can be close to the experimental ligand yet fail the chemical screen.

| Main pool, 1,196 queries | Joint successes | Joint rate | Of 845 solvable queries |
|---|---:|---:|---:|
| Official order | 582 | 48.66% | 68.88% |
| Screened official order | 732 | 61.20% | 86.63% |
| Screened confidence | 830 | 69.40% | 98.22% |
| Screened RMSD regression | 834 | 69.73% | 98.70% |
| Linear, 33 inputs | 837 | 69.98% | 99.05% |
| Linear, 32 inputs | 750 | 62.71% | 88.76% |
| Linear, 26 inputs | 744 | 62.21% | 88.05% |
| Oracle | 845 | 70.65% | 100.00% |

The 33-input fit includes lDDT-PLI, which measures agreement with experimental contact distances. The 32-input fit removes that score. It retains six interface predicted template modeling (ipTM) summaries whose chain pairs were matched with lDDT-PLI. The 26-input fit removes those summaries as well. It misses 101 solvable queries. The other 351 failures have no qualifying pose. The archive itself uses reference-assisted ligand-chain assignment. Interpret the results as a retrospective comparison.

Across 702 external cases the training-set baseline, screened baseline, screened confidence model and screened linear model recover 129, 233, 202 and 235 successes respectively. There are 266 solvable cases. Each dataset is held out in turn and the external models are trained anew on the other two.

## What the package reproduces

The starting point is a **frozen candidate pool**. The package recomputes eligibility from individual check outcomes, fits the models, selects poses and recomputes metrics. Only aggregate results are stored in [reference](reference) for comparison. The training and selection functions never read those tables.

| Question | Generated files in the output directory |
|---|---|
| Which pose was selected? | `primary_choices.csv`, `external_choices.csv`, `primary.csv`, `external.csv` |
| What changed when contact information was removed? | `paired_primary.csv`, `strata.csv`, `entry_controls.csv` |
| How much did screening contribute? | `screen_transitions.csv`, `screen_by_method.csv`, `paired_external.csv` |
| How do choice and coverage vary with depth? | `depth.csv`, `depth_*.csv` |
| At equal budgets, which generators contribute? | `configurations.csv`, `matched_budget.csv`, `membership.csv` |
| How sensitive are the results? | `stability.csv`, `stability_summary.csv`, `thresholds.csv` |
| Which queries illustrate the mechanisms? | `examples.csv`, `diagnostics.json` |

See [data and protocols](PROTOCOL.md) for definitions and the split rules. The repository excludes full structure archives, generator inference, raw PoseBusters execution and molecular rendering. The optional [chemistry utilities](chemistry.py) provide the independent conformer, atom-mapping and specified-chirality routines for users with their own assigned structures. They are separate from the tabular replay.

## Benchmark sources

The compact tables contain derived measurements. Refer to the original projects for structures, generator software and their respective terms of use.

- [Runs N’ Poses · Evaluating generalization in protein–ligand cofolding methods](https://doi.org/10.1038/s41594-026-01797-5)
- [PoseBench · Assessing the potential of deep learning for protein–ligand docking](https://doi.org/10.1038/s42256-025-01160-1)
- [PoseBusters · Physical validity of predicted poses](https://doi.org/10.1039/D3SC04185A)
