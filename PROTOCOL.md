# Data and evaluation protocol

## Input tables

All compressed tables are UTF-8 CSV with a header. The files are read directly with pandas. The sorted order of the original pose keys is preserved in the primary integer pose IDs to resolve ties. IDs are scoped to each pool. The PDB column identifies a public structure entry. It is kept as a string. Missing numeric values stay missing until training.

| File | Rows | Unit |
|---|---:|---|
| `data/primary.csv.gz` | 14,166 | One recorded pose from one generator for a ligand query |
| `data/external.csv.gz` | 4,212 | One attempt by one of six engines, including missing predictions |
| `data/partitions.csv.gz` | 1,196 | One query with its system, entry and held-out folds |
| `data/centroids.csv.gz` | 3,654 | Receptor-aligned ligand centroid in Å for each pose of the 174 complete queries |

The column order of the model inputs and the mapping of each check index to its PoseBusters field are in [features.json](data/features.json). SHA-256 digests in [checksums.txt](data/checksums.txt) cover all inputs. No executable model serialization is needed.

### Primary pool

A query is a ligand instance within a benchmark system. The benchmark has 2,600 systems. The original sampling step retained up to 300 query groups per generator and training-similarity stratum. The resulting archive contained 119,198 predictions spanning 1,196 queries and 1,113 systems. The supplied subset keeps the first three available poses for each of seven generator settings. Unavailable poses are omitted. Every query still contributes to each budget. The row counts at ranks up to 1, 2 and 3 are 4,727, 9,450 and 14,166.

- `system_fold` holds out complete systems in five folds. `depth_1` through `depth_3` record the corresponding assignments for the depth sweep.
- `entry_fold` keeps systems from the same PDB entry together. The 1,108 entries include systems that share a structure.
- `single_fold` uses 523 queries where each prediction had one identifiable ligand chain distinct from all protein chains. The split is grouped by PDB entry. `complete_fold` covers queries with three poses from every generator. A value of −1 excludes a query from that control only.
- `split_*` stores five shuffled system partitions. The stability run also repeats the five model seeds on the fixed system folds. Test outcomes play no role in split selection.

### Screening and input availability

The upstream archive used ligand RMSD to assign predicted ligand chains with a contact-based fallback. The independent chemical reference was then generated from isomeric SMILES. `previous` records the earlier bound-reference decision. The 26 `check_*` flags describe the independent-reference run. A value of one denotes a passed check. A zero can denote failure or an unavailable check. Require successful completion, a reliable mapping and all 26 flags. Missing, unmappable or unevaluable predictions fail. The archived aggregate is verified against the reconstructed decision. `seconds` is an archived duration used only in the per-method summary.

The optional structural routines in `chemistry.py` use RDKit and NetworkX. For the tested versions, run `python -m pip install rdkit==2025.9.1 networkx==3.4.2`. Call `independent_reference(smiles)` for the primary protocol, or pass `external=True` for the external seed and two-dimensional fallback. The routine uses canonical isomeric SMILES, ETKDGv3 and up to 200 UFF steps. Use `map_coordinates_by_graph` on element lists and heavy-atom coordinates, or `map_explicit_prediction_graph` with an explicit ligand graph. The specified-chirality routine checks the centers defined by the input graph in its mapped atom order. The molecular archives and format-specific loaders are outside the replay. The stored flags already include the specified-chirality check.

### Ranking

The primary order is the largest unscaled generator score across candidates. Screened rules restrict the eligible set to passing poses. If none pass, the full pool remains eligible and joint success is zero. Ties prefer the smallest pose ID. Eligible training poses have the binary target RMSD ≤ 2 Å. All fits are out of fold.

The shared 26 inputs cover rank (2), predicted geometry (16), ligand properties (2) and chemical checks (6). These 26 inputs and the 26 screening checks refer to different sets. Contact and confidence features add seven inputs. Available blocks have an extra indicator. Missing-value indicators, median imputation and scaling are fitted on training rows. Class-balanced logistic regression uses L2 regularization with C=1 and L-BFGS. Sample indices are features. Generator identity, training similarity and evaluation labels are excluded. Alternative ipTM summaries and chain disagreements are diagnostics only.

The confidence control trains a boosted classifier on seven inputs. Every fifth eligible training system in sorted order is held back for isotonic calibration. The regression control fits boosted trees to RMSD clipped to [0, 20] Å. Both controls use up to 180 iterations, 31 leaves, learning rate 0.04 and L2 regularization 0.10. At fold f the classifier and regressor use run seed + 101f + 1 and + 3, respectively.

For equal budgets the logistic models are refitted on the complete-query cohort. Scores are screened on the full 21-pose pool and then held fixed as subsets change. A subset with all scores masked is resolved by generator score. Breadth selects the first pose of each of k distinct generators. Depth takes the first k from one generator. The geometric control minimizes median centroid distance including self, with ties resolved by generator score. The summary gives equal weight to each configuration and uses sample standard deviation.

### External comparisons

Astex Diverse, DockGen and the PoseBusters Benchmark contribute 85, 189 and 428 cases. Each outer fit holds out one dataset. The baseline chooses an engine by its structural success rate on the other two datasets. Ties use the alphabetically first engine. The two fitted rules use either two confidence variables or up to 15 inputs and predict joint success using all training records. They use the same screen at selection. External alignments and some features depend on reference information.

### Metrics

The oracle evaluates each endpoint separately. `near` counts RMSD ≤ 2 Å, `passed` counts chemical validity, and `joint` requires both for the same pose. The strict primary endpoint requires a pass, RMSD < 2 Å and lDDT-PLI > 0.8. Capture divides joint successes by the number of solvable queries. Paired intervals use 20,000 bootstrap draws of systems (seed 20261220) or external cases (seed 20261202), with choices fixed. Rates are fractions and columns ending in `_pp` are percentage points.

Training-similarity weights are 0.35 for ligand, 0.25 for pocket, 0.20 for protein and 0.20 for shape. Low, intermediate and high strata use cutoffs 0.35 and 0.65, inclusive on the lower stratum at each cut. Novel ligands have zero similar training components and overlap these strata. External overlap summaries use precomputed maximum ligand Tanimoto and protein triplet TF–IDF cosine similarities. Missing ligand similarity for one case remains missing. The diagnostic thresholds of 1 to 5 Å are applied without refitting.
