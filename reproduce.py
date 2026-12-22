"""Run the frozen-pool comparisons on CPU. Outputs use fractions unless marked pp."""
import argparse
import hashlib
import os
from itertools import combinations
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ranking import DATA, SEED, choose, external, load, primary_scores, read
from diagnostics import diagnostics


def verify_inputs():
    for row in (DATA / "checksums.txt").read_text(encoding="ascii").splitlines():
        digest, name = row.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")


def report(d, picks, cohort):
    endpoints = [c for c in ["near", "passed", "joint", "strict"] if c in d]
    oracle = d.groupby("query")[endpoints].max()
    rows = []
    for rule, chosen in {**picks, "oracle": oracle}.items():
        z = chosen.loc[oracle.index, endpoints]
        assert not (z & ~oracle).any().any()
        hits = z.joint.sum()
        rows.append(dict(cohort=cohort, rule=rule, queries=len(z), hits=hits,
                         capture=hits / oracle.joint.sum(),
                         missed=oracle.joint.sum() - hits, absent=(~oracle.joint).sum(),
                         **z.mean().to_dict()))
    return pd.DataFrame(rows)


def paired(picks, comparisons, primary):
    rows = []
    for a, b in comparisons:
        x, y = picks[a].sort_index(), picks[b].sort_index()
        assert x.index.equals(y.index)
        change = y.joint.astype(int) - x.joint.astype(int)
        unit = x.system if primary else x.index
        clusters = change.groupby(unit, sort=True).agg(["sum", "size"]).to_numpy()
        rng = np.random.default_rng(20261220 if primary else SEED)
        boot = []
        for _ in range(80):
            draws = rng.integers(0, len(clusters), size=(250, len(clusters)))
            totals = clusters[draws].sum(axis=1)
            boot.extend(totals[:, 0] / totals[:, 1])
        lo, hi = np.quantile(boot, [.025, .975])
        switched = x.pose.ne(y.pose)
        rows.append(dict(before=a, after=b, switches=switched.sum(),
                         unchanged_outcome=(switched & change.eq(0)).sum(),
                         gains=change.gt(0).sum(), losses=change.lt(0).sum(),
                         delta_pp=100 * change.mean(), low_pp=100 * lo, high_pp=100 * hi))
    return pd.DataFrame(rows)


def screens(d, name):
    old, new = d.previous.eq(1), d.passed
    groups = d.groupby("method")
    summary = groups.agg(records=("pose", "size"), passed=("passed", "mean"),
                         mean_seconds=("seconds", "mean"))
    summary = summary.join(pd.crosstab(d.method, d.status)).reset_index()
    summary["cohort"] = name
    change = dict(cohort=name, records=len(d), old=old.sum(), new=new.sum(),
                  gains=(~old & new).sum(), losses=(old & ~new).sum())
    return summary, change


def matched_budget(d, out):
    # Train on the complete-query subset. Keep scores fixed as configurations vary.
    d = d[d.complete_fold >= 0].copy().reset_index(drop=True)
    assert d.groupby(["query", "method"])["rank"].agg(set).eq({1, 2, 3}).all()
    assert d.groupby("query").size().eq(21).all() and len(d) == 3654
    scores = primary_scores(d, "complete_fold", (33, 26), False)
    for name in ["linear33", "linear26"]:
        d[name] = scores[name]
    d = d.merge(read("centroids"), on="pose", validate="one_to_one", sort=False)
    methods = sorted(d.method.unique())
    rows = []
    for k in [1, 2, 3]:
        for axis, n in [("depth", 1), ("breadth", k)]:
            for combo in combinations(methods, n):
                z = d[d.method.isin(combo) & d["rank"].le(k // n)].copy()
                z = z.sort_values("query", kind="stable")
                xyz = z[["centroid_x", "centroid_y", "centroid_z"]].to_numpy().reshape(-1, k, 3)
                dist = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
                z["medoid"] = -np.median(dist, axis=2).ravel()
                for key in ["ranking_score", "medoid", "linear33", "linear26"]:
                    order = [key] if key == "ranking_score" else [key, "ranking_score"]
                    top = z.sort_values(order, ascending=False, kind="stable").drop_duplicates("query")
                    rows.append(dict(axis=axis, budget=k, configuration="+".join(combo),
                                     rule=key, joint=top.joint.mean()))
    table = pd.DataFrame(rows)
    table.to_csv(out / "configurations.csv", index=False)
    stats = table.groupby(["rule", "budget", "axis"]).joint.agg(["size", "mean", "std", "min", "max"])
    stats.to_csv(out / "matched_budget.csv")
    for rule, k, target in [("linear33", 2, 8.92), ("linear33", 3, 13.23),
                            ("linear26", 2, 7.03), ("linear26", 3, 9.44)]:
        diff = stats.loc[(rule, k, "breadth"), "mean"] - stats.loc[(rule, k, "depth"), "mean"]
        assert round(100 * diff, 2) == target, (rule, k, diff)


def select(d, **kwargs):
    return {name: choose(d, v) for name, v in primary_scores(d, **kwargs).items()}


def save_choices(picks, path):
    pd.concat(picks, names=["rule", "query"]).to_csv(path)


def stability(d, out):
    rows = []
    for shuffled in [False, True]:
        for seed in range(SEED, SEED + 5):
            print("Stability", "shuffled" if shuffled else "fixed", seed, flush=True)
            fold = f"split_{seed}" if shuffled else "system_fold"
            picks = select(d, fold=fold, sizes=(33,), seed=seed)
            for name, z in picks.items():
                rows.append(dict(shuffled=shuffled, seed=seed, rule=name, joint=z.joint.mean()))
            save_choices(picks, out / f"seed_{seed}_{fold}.csv")
    table = pd.DataFrame(rows)
    table.to_csv(out / "stability.csv", index=False)
    stats = table.groupby(["shuffled", "rule"]).joint.agg(["mean", "std"])
    stats.to_csv(out / "stability_summary.csv")
    assert round(100 * stats.loc[(True, "linear33"), "mean"], 3) == 70.151


def run(out, full):
    verify_inputs()
    out.mkdir(exist_ok=True, parents=True)
    x, y = load("primary"), load("external")
    assert [len(x), len(y), x.passed.sum(), y.passed.sum()] == [14166, 4212, 9686, 1293]
    assert len(x["query"].unique()) == 1196 and y["query"].nunique() == 702
    audits = [screens(x, "primary"), screens(x[x["rank"] == 1], "first"), screens(y, "external")]
    pd.concat([a for a, _ in audits]).to_csv(out / "screen_by_method.csv", index=False)
    pd.DataFrame([b for _, b in audits]).to_csv(out / "screen_transitions.csv", index=False)
    picks = select(x)
    save_choices(picks, out / "primary_choices.csv")
    summary = report(x, picks, "primary")
    print(summary.to_string(index=False), flush=True)
    expected = dict(official=582, screened=732, linear33=837, linear32=750,
                    linear26=744, confidence=830, regression=834, oracle=845)
    assert summary.set_index("rule").hits.to_dict() == expected
    summary.to_csv(out / "primary.csv", index=False)
    ext = external(y)
    save_choices(ext, out / "external_choices.csv")
    summary_ext = report(y, ext, "external")
    print(summary_ext.to_string(index=False), flush=True)
    assert list(summary_ext.hits) == [129, 233, 202, 235, 266]
    pd.concat([summary_ext] + [report(g, ext, n) for n, g in y.groupby("dataset")]).to_csv(
        out / "external.csv", index=False)
    strata = [report(g, picks, n) for n, g in x.groupby("similarity")]
    novel = x.similar_ccds.eq(0)
    strata += [report(x[novel], picks, "novel"), report(x[novel & x.similarity.eq("low")], picks, "low_novel")]
    pd.concat(strata).to_csv(out / "strata.csv", index=False)
    diagnostics(x, y, picks, ext, out)
    if not full:
        return
    pairs = [("official", "screened"), ("screened", "linear26"), ("official", "linear26"),
             ("linear33", "linear32"), ("linear32", "linear26"), ("linear33", "linear26")]
    paired(picks, pairs, True).to_csv(out / "paired_primary.csv", index=False)
    paired(ext, [("baseline", "screened"), ("baseline", "linear"), ("screened", "linear")],
           False).to_csv(out / "paired_external.csv", index=False)
    tables = []
    for k in [1, 2, 3]:
        d = x[x["rank"] <= k]
        top = picks if k == 3 else select(d, fold=f"depth_{k}", sizes=(33,))
        save_choices(top, out / f"depth_{k}.csv")
        tables.append(report(d, top, f"depth_{k}"))
    pd.concat(tables).to_csv(out / "depth.csv", index=False)
    tables = []
    for fold, expected in [("entry_fold", [839, 753, 747]), ("single_fold", [348, 305, 306])]:
        d = x[x[fold] >= 0]
        top = select(d, fold=fold, trees=False)
        save_choices(top, out / f"{fold}.csv")
        assert [top[f"linear{n}"].joint.sum() for n in (33, 32, 26)] == expected
        tables.append(report(d, top, fold))
    pd.concat(tables).to_csv(out / "entry_controls.csv", index=False)
    matched_budget(x, out)
    stability(x, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include resampling, budgets and repeated fits")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.full)
    print("Verified reference counts.")
