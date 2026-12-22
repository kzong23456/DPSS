"""Pose ranking with explicit training, eligibility and evaluation inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data"
SPEC = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
SEED = 20261202


def read(name):
    return pd.read_csv(DATA / f"{name}.csv.gz", float_precision="round_trip")


def load(name):
    d = read(name)
    tests = [f"check_{i+1}" for i in range(len(SPEC["checks"]))]
    passed = d.status.eq("ok") & d.mapped.eq(1) & d[tests].eq(1).all(axis=1)
    if not passed.eq(d.pb_valid_all).all() or not d.pose.is_unique:
        raise ValueError("Inconsistent chemical checks or repeated pose IDs")
    d["passed"] = passed
    d["near"] = d.rmsd.le(2)
    d["joint"] = passed & d.near
    if name == "primary":
        d["strict"] = passed & d.rmsd.lt(2) & d.lddt_pli.gt(.8)
        d = d.merge(read("partitions"), on=["query", "system", "pdb"],
                    validate="many_to_one", how="left", sort=False)
        assert d.system_fold.notna().all()
    return d


def design(d, n):
    """Raw columns in fixed order followed by one flag per active block."""
    blocks = SPEC["primary"].copy()
    if n == 7:
        blocks = {"confidence": blocks["confidence"]}
    elif n in (26, 32, 33):
        blocks["confidence"] = blocks["confidence"][:n - 26]
    else:
        raise ValueError(n)
    cols = sum(blocks.values(), [])
    assert len(cols) == n
    x = d[cols].copy()
    for block, names in blocks.items():
        if names:
            x["available_" + block] = x[names].notna().any(axis=1).astype(float)
    return x


def linear(x, y, test, iterations=2000):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=iterations, class_weight="balanced", solver="lbfgs"),
    )
    model.fit(x, y.astype(int))
    return model.predict_proba(test)[:, 1]


def screen(d, scores):
    """A query with no passing pose keeps its original ordering."""
    any_pass = d.groupby("query").passed.transform("any")
    return np.where(any_pass & ~d.passed, -np.inf, scores)


def choose(d, scores, tie="pose"):
    chosen = (d.assign(score=scores)
              .sort_values(["query", "score", tie], ascending=[True, False, True], kind="stable")
              .drop_duplicates("query").set_index("query"))
    cols = ["pose", "method", "rmsd", "passed", "near", "joint", "score"]
    return chosen[cols + [k for k in ["strict", "dataset", "system", "pdb"] if k in d]]


def controls(train, test, seed):
    # Reserve every fifth sorted training system for isotonic calibration.
    ids = sorted(train.system.unique())[::5]
    fit = train[~train.system.isin(ids)]
    cal = train[train.system.isin(ids)]
    if min(fit.near.nunique(), cal.near.nunique()) < 2:
        fit, cal = train, train.iloc[:0]
    params = dict(max_iter=180, learning_rate=.04, max_leaf_nodes=31, l2_regularization=.10)
    clf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                        HistGradientBoostingClassifier(random_state=seed + 1, **params))
    y = fit.near.astype(int).to_numpy()
    weights = np.where(y == 1, .5 / y.mean(), .5 / (1 - y.mean()))
    clf.fit(design(fit, 7), y, histgradientboostingclassifier__sample_weight=weights)
    prob = clf.predict_proba(design(test, 7))[:, 1]
    if len(cal):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(clf.predict_proba(design(cal, 7))[:, 1], cal.near.astype(int))
        prob = iso.predict(prob)
    reg = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                        HistGradientBoostingRegressor(random_state=seed + 3, **params))
    valid = train.dropna(subset=["rmsd"])
    reg.fit(design(valid, 33), valid.rmsd.clip(0, 20))
    return prob, -reg.predict(design(test, 33))


def primary_scores(d, fold="system_fold", sizes=(33, 32, 26), trees=True, seed=SEED):
    d = d.reset_index(drop=True)
    group = "pdb" if fold in ("entry_fold", "single_fold") else "system"
    assert set(d[fold]) == set(range(5)) and d.groupby(group)[fold].nunique().max() == 1
    scores = {"official": d.ranking_score.fillna(-np.inf).to_numpy()}
    scores["screened"] = screen(d, scores["official"])
    names = [f"linear{n}" for n in sizes] + (["confidence", "regression"] if trees else [])
    raw = {name: np.full(len(d), np.nan) for name in names}
    for f in range(5):
        train = d[d[fold].ne(f) & d.passed]
        test = d[d[fold].eq(f)]
        for n in sizes:
            raw[f"linear{n}"][test.index] = linear(design(train, n), train.near, design(test, n))
        if trees:
            prob, reg = controls(train, test, seed + f * 101)
            raw["confidence"][test.index] = prob
            raw["regression"][test.index] = reg
    for name, values in raw.items():
        assert np.isfinite(values).all()
        scores[name] = screen(d, values)
    return scores


def external(d):
    predictions = []
    for held_out in sorted(d.dataset.unique()):
        train, test = d[d.dataset != held_out], d[d.dataset == held_out]
        assert set(train["query"]).isdisjoint(test["query"])
        prior = train.groupby("method").near.mean()
        raw = test.method.map(prior).fillna(train.near.mean()).to_numpy()
        scores = {"baseline": raw, "screened": screen(test, raw)}
        for name, columns in [("confidence", SPEC["external"][2:4]), ("linear", SPEC["external"])]:
            active = [c for c in columns if train[c].notna().any()]
            pred = linear(train[active], train.joint, test[active], 3000)
            scores[name] = screen(test, pred)
        predictions.append({k: choose(test, s, "method") for k, s in scores.items()})
    return {k: pd.concat([p[k] for p in predictions]).sort_index() for k in predictions[0]}
