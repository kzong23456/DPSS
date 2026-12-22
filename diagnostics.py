"""Post-selection diagnostics. All views below keep the fitted predictions fixed."""
import json

import numpy as np
import pandas as pd

from ranking import SPEC


def diagnostics(x, y, picks, external, out):
    cases = y.drop_duplicates("query")
    overlap = dict(
        cases=len(cases),
        parsed=int(cases.max_main_ligand_tanimoto.notna().sum()),
        pdb=int(cases.main_pdb_id_overlap.sum()),
        complex=int(cases.exact_complex_overlap.sum()),
        ligand_08=int(cases.max_main_ligand_tanimoto.ge(.8).sum()),
        chain_08=int(cases.max_main_protein_3mer_cosine.ge(.8).sum()),
    )
    assert list(overlap.values()) == [702, 701, 29, 22, 100, 178]
    info = {"overlap": overlap}
    different = x.chain_disagreement.eq(1)
    info["chain_matching"] = {
        "poses": int(different.sum()),
        "queries": int(x.loc[different, "query"].nunique()),
        "different_iptm_values": [
            int((~np.isclose(x[c], x[f"alternative_iptm_{i+1}"], equal_nan=True)).sum())
            for i, c in enumerate(SPEC["primary"]["confidence"][:6])
        ],
    }
    thresholds = []
    for name, data, rules in [("primary", x, picks), ("external", y, external)]:
        for cutoff in range(1, 6):
            oracle = (data.passed & data.rmsd.le(cutoff)).groupby(data["query"]).max()
            for rule, z in rules.items():
                success = z.passed & z.rmsd.le(cutoff)
                thresholds.append(dict(pool=name, cutoff=cutoff, rule=rule, hits=success.sum(),
                                       joint=success.mean(), oracle=oracle.mean()))
    pd.DataFrame(thresholds).to_csv(out / "thresholds.csv", index=False)
    full = x[x.complete_fold >= 0]
    membership = full.groupby(["query", "method"]).joint.max().unstack().astype(int)
    membership.value_counts().rename("queries").reset_index().to_csv(out / "membership.csv", index=False)
    solvable = x.groupby("query").joint.max()
    old = (x.near & x.previous.eq(1)).groupby(x["query"]).max()
    info["oracle"] = dict(previous=int(old.sum()), independent=int(solvable.sum()),
                          gained=int((~old & solvable).sum()), lost=int((old & ~solvable).sum()))
    q = x.groupby("query").agg(pdb=("pdb", "first"), similarity=("similarity", "first"),
                               best=("rmsd", "min"))
    a, b = picks["official"], picks["linear33"]
    rescue = (a.rmsd - b.rmsd).abs()[~a.joint & b.joint].sort_values()
    absent = q.loc[~solvable & q.similarity.eq("low"), "best"]
    chosen = [rescue.index[len(rescue) // 2], (absent - absent.median()).abs().idxmin()]
    assert q.loc[chosen, "pdb"].tolist() == ["7fhb", "7di7"]
    info["examples"] = dict(rescued=len(rescue), low_absent=len(absent))
    x[x["query"].isin(chosen)].assign(official=x.pose.isin(a.pose), linear33=x.pose.isin(b.pose))[
        ["query", "pdb", "pose", "method", "rank", "rmsd", "passed", "joint", "official", "linear33"]
    ].to_csv(out / "examples.csv", index=False)
    (out / "diagnostics.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
