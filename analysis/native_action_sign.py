"""Sensitivity on the common signed menu with exclusively numeric training evidence."""

from pathlib import Path
import json, sys, hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from paths import DATA, TRACING, WORK, record_inputs
from connectome import Connectome, FEATURES
from ranking import PairRanker
from resolution import GRID, NUCLEI

OUT = WORK / "signed-sensitivity"


def fit(data):
    w = 1.0 / (
        data.paper.nunique()
        * data.groupby("paper").lesion.transform("nunique")
        * data.groupby(["paper", "lesion"]).candidate.transform("size")
    )
    assert np.isclose(w.sum(), 1.0)
    x = (2 * data.q - 1).to_numpy()
    y = data.activation_minus_mock_pp.to_numpy()
    xbar, ybar = np.average(x, weights=w), np.average(y, weights=w)
    slope = max(0.0, np.sum(w * (x - xbar) * (y - ybar)) / (1 + np.sum(w * (x - xbar) ** 2)))
    return float(ybar - slope * xbar), float(slope)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = Connectome()
    source = TRACING / "sun-full-model.json"
    m = PairRanker.restore(json.loads(source.read_text())["model"])
    records = []
    descriptor_rows = []
    for loc in GRID:
        options = [(s, s, ["ipsi", "contra"]) for s in NUCLEI] + [
            ("local_ipsi", loc, ["ipsi"]),
            ("local_contra", loc, ["contra"]),
        ]
        rr = []
        for name, reg, sides in options:
            values = [g.describe(reg, loc, t) for t in sides]
            if any(x is None or not np.isfinite(list(x.values())).all() for x in values):
                continue
            ds = {f: np.mean([v[f] for v in values]) for f in FEATURES}
            rr.append(
                dict(
                    lesion=loc,
                    candidate=name,
                    **ds,
                    learned=m.score([[ds[k] for k in FEATURES]])[0],
                    size_direct=g.node_volume(reg)
                    * np.mean([np.expm1(v["direct"]) for v in values]),
                )
            )
        rows = pd.DataFrame(rr)
        assert len(rows) == 10
        descriptor_rows.extend(rows.to_dict("records"))
        for method, field in [
            ("native learned", "learned"),
            ("direct", "direct"),
            ("nearest", "negative_distance"),
            ("size × direct", "size_direct"),
        ]:
            q = (rankdata(rows[field], method="average") - 1) / (len(rows) - 1)
            for (_, r), quant in zip(rows.iterrows(), q):
                records.append(
                    dict(
                        lesion=loc,
                        candidate=r.candidate,
                        method=method,
                        raw_score=r[field],
                        q=quant,
                        direct=r.direct,
                        nearest=r.negative_distance,
                    )
                )
    dst = pd.DataFrame(records)
    pd.DataFrame(descriptor_rows).to_csv(
        OUT / "common-menu-graph-features.csv", index=False, float_format="%.15g"
    )
    book = DATA / "drexler-source-data.xlsx"
    t = pd.read_excel(book, sheet_name="Figure 2", header=None)
    controls = []
    for loc, line in [("TH", 3), ("PG", 10)]:
        for j, src in [(1, "PPN"), (2, "LDT")]:
            active = t.iloc[line - 1 + j, 1:6].astype(float)
            mock = t.iloc[line - 1, 1:6].astype(float)
            controls.append(
                dict(
                    lesion=loc,
                    candidate=src,
                    paper="Drexler native",
                    activation_minus_mock_pp=active.mean() - mock.mean(),
                    n_active=5,
                    n_shared_control=5,
                )
            )
    ct = pd.DataFrame(controls)
    ct.to_csv(OUT / "eligible-controls.csv", index=False)
    cs = ct.merge(dst, on=["lesion", "candidate"], how="left", validate="one_to_many")
    cals = []
    for me, sub in dst.groupby("method"):
        s = cs[cs.method == me]
        assert len(s) == 2 and set(s.candidate) == {"PPN"}
        a, b = fit(s)
        cals.append(
            dict(method=me, intercept=a, slope=b, mapped_site_location_endpoint_count=len(s))
        )
        dst.loc[sub.index, "sign_score_pp"] = a + b * (2 * sub.q - 1)
    dst["action"] = np.select(
        [dst.sign_score_pp > 0, dst.sign_score_pp < 0],
        ["inhibit", "activate"],
        default="unresolved",
    )
    dst["magnitude"] = dst.sign_score_pp.abs()
    dst = dst.sort_values(
        ["lesion", "method", "magnitude", "q", "direct", "nearest", "candidate"],
        ascending=[True, True, False, False, False, False, True],
        kind="stable",
    )
    dst["rank"] = dst.groupby(["lesion", "method"]).cumcount() + 1
    dst.to_csv(OUT / "numeric-only-nominations.csv", index=False, float_format="%.12g")
    pd.DataFrame(cals).to_csv(OUT / "numeric-only-calibration.csv", index=False)
    record_inputs(
        OUT / "replay.json",
        [source, book, Path(__file__), OUT / "numeric-only-nominations.csv"],
        "Native action-sign sensitivity on the fourteen common lesion menus",
    )


if __name__ == "__main__":
    main()
