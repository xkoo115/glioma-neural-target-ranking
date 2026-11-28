"""Outcome-isolated numerical tracing benchmark and independent named-source transfer."""

from pathlib import Path
import hashlib
import itertools
import json
import re
import sys
import numpy as np
import pandas as pd
import pdfplumber

from paths import DATA, TRACING as OUT

from connectome import Connectome, FEATURES
from ranking import PairRanker

COMP = "CTXsp HY Isocortex MB OLF PAL RHP TH STR HIP".split()
PLACES = {"Motor": "MOp", "S1": "SSp", "RSC": "RSP", "DG": "DG"}
METHODS = ["learned", "direct", "nearest", "size_direct", "local_then_direct", "fixed_isocortex"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, d):
    p = OUT / name
    if isinstance(d, pd.DataFrame):
        d.to_csv(p, index=False, float_format="%.12g")
    else:
        p.write_text(json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sun_tables():
    a = DATA / "Sun-MOESM12.xlsx"
    b = DATA / "Sun-MOESM19.xlsx"
    counts = pd.read_excel(a, sheet_name="Fig. 2g").rename(
        columns={
            "GBO": "donor",
            "Region": "candidate",
            "Number of Neurons": "cells",
            "Total Neurons": "total",
        }
    )
    starts = pd.read_excel(a, sheet_name="Fig. 2i").rename(
        columns={"GBO": "donor", "Num_Starter": "starter", "Num_Neurons": "total"}
    )
    ids = pd.read_excel(b, sheet_name="ED Fig. 5h").query("Type=='GBO'").copy()
    ids["host"] = ids["GBO or NPC"].str.strip()
    fields = ids.host.str.split()
    ids["donor"] = fields.str[0].astype(int)
    ids["placement"] = fields.str[1].map(PLACES)
    ids["starter"] = ids["Starter Number"]
    ids["total_logcheck"] = np.rint(np.power(10.0, ids["log(Total Neuron + 1)"]) - 1).astype(int)
    ids["row_ED5h"] = ids.index + 2
    starts["row_2i"] = starts.index + 2
    counts["row_2g"] = counts.index + 2
    assert ids.host.is_unique and ids.placement.notna().all()
    join = ids.merge(
        starts[["donor", "starter", "total", "row_2i"]],
        on=["donor", "starter"],
        validate="one_to_one",
    )
    assert (
        len(join) == 20
        and (join.total == join.total_logcheck).all()
        and not join.duplicated(["donor", "total"]).any()
    )
    f = counts.merge(
        join[["donor", "total", "host", "placement"]], on=["donor", "total"], validate="many_to_one"
    )
    assert (
        len(f) == 126
        and set(f.candidate) == set(COMP)
        and not f.duplicated(["host", "candidate"]).any()
    )
    assert np.max(abs(f.cells / f.total - f.Proportion)) < 1.0e-6 and f.host.nunique() == 20
    cov = f.groupby(["donor", "placement", "host", "total"], as_index=False).agg(
        reported_compartments=("candidate", "size"), accounted=("cells", "sum")
    )
    cov["residual"] = cov.total - cov.accounted
    assert (cov.residual >= 0).all()
    join = join.merge(
        cov[["host", "reported_compartments", "accounted", "residual"]],
        on="host",
        validate="one_to_one",
    )
    save(
        "sun-host-binding.csv",
        join[
            [
                "donor",
                "host",
                "placement",
                "starter",
                "total",
                "accounted",
                "residual",
                "reported_compartments",
                "row_ED5h",
                "row_2i",
                "total_logcheck",
            ]
        ],
    )
    save(
        "sun-author-counts.csv",
        f[["donor", "host", "placement", "candidate", "cells", "total", "Proportion", "row_2g"]],
    )
    return join, f


def descriptors(graph, locations, candidates):
    rows = []
    for place, src in itertools.product(locations, candidates):
        pair = [graph.describe(src, place, side) for side in ["ipsi", "contra"]]
        if any(t is None or not np.isfinite(list(t.values())).all() for t in pair):
            continue
        desc = {k: float(np.mean([x[k] for x in pair])) for k in FEATURES}
        flow = np.mean([np.expm1(x["direct"]) for x in pair])
        vol = graph.node_volume(src)
        rows.append(
            {
                "placement": place,
                "candidate": src,
                **desc,
                "size_direct": vol * flow,
                "local": graph.overlapping(src, place),
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def weights(p):
    return (
        1.0
        / (
            p.donor.nunique()
            * p.groupby("donor").placement.transform("nunique")
            * p.groupby(["donor", "placement"]).host.transform("nunique")
            * p.groupby("host").host.transform("size")
        )
    ).to_numpy()


def train(counts, feat):
    r = counts.merge(
        feat.reset_index(names="feature_row")[["placement", "candidate", "feature_row"]],
        on=["placement", "candidate"],
        validate="many_to_one",
    )
    pairs = []
    for host, g in r.groupby("host"):
        for a, b in itertools.combinations(g.itertuples(), 2):
            if a.cells == b.cells:
                continue
            if a.cells < b.cells:
                a, b = b, a
            pairs.append((a.donor, a.placement, host, a.feature_row, b.feature_row))
    pp = pd.DataFrame(pairs, columns=["donor", "placement", "host", "u", "v"])
    w = weights(pp)
    assert np.isclose(w.sum(), 1.0)
    model = PairRanker(kernel=False, penalty=0.05).fit(
        feat[FEATURES].to_numpy(), pp.u.to_numpy(), pp.v.to_numpy(), w
    )
    return model, pp


def predictions(m, feats, hsieh=False):
    d = feats.copy()
    d["learned"] = m.score(d[FEATURES].to_numpy())
    d["nearest"] = d.negative_distance
    # Distinct integer bands guarantee the prefixed candidate cannot be overtaken by a direct-score tie break.
    d["local_then_direct"] = d.local.astype(float) * 100 + d.direct
    d["fixed_isocortex"] = (d.candidate == "Isocortex").astype(float) * 100 + d.direct
    return d


def ordered(g, method):
    return g.sort_values(
        [method, "direct", "nearest", "candidate"]
        if method not in ["direct", "nearest"]
        else (
            [method, "nearest", "candidate"]
            if method == "direct"
            else [method, "direct", "candidate"]
        ),
        ascending=[False] * (3 if method not in ["direct", "nearest"] else 2) + [True],
        kind="stable",
    )


def score_group(scores, obs, residual, scope, method, graph, place, external=False):
    scores = scores.copy()
    if scope == "nonlocal":
        scores = scores[~scores.local]
    full = ordered(scores, method)
    g = full.merge(
        obs[["candidate", "measured", "low", "high"]],
        on="candidate",
        how="inner",
        validate="one_to_one",
    )
    mapp = set(scores.candidate)
    # Identifiability is conditional on the declared candidate domain and (for external data) the reported top-20 panel.
    mx = g.measured.max() if len(g) else np.nan
    unscored = obs[~obs.candidate.isin(mapp)].copy()
    if scope == "nonlocal":
        unscored = unscored[~unscored.candidate.map(lambda s: graph.overlapping(s, place))]
    identifiable = bool(
        len(g) and mx > residual and (unscored.empty or mx > unscored.measured.max())
    )
    winners = set(g.loc[np.isclose(g.measured, mx), "candidate"])
    call = list(full.candidate)
    num = 0
    credit = 0.0
    strong = 0
    strong_credit = 0.0
    for a, b in itertools.combinations(g.to_dict("records"), 2):
        if graph.overlapping(a["candidate"], b["candidate"]):
            continue
        diff = a["measured"] - b["measured"]
        lim = 0.002 if external else 0.0
        if abs(diff) <= lim + 1.0e-12:
            continue
        delta = (a[method] - b[method]) * np.sign(diff)
        val = 1.0 if delta > 1.0e-10 else 0.0 if delta < -1.0e-10 else 0.5
        num += 1
        credit += val
        if min(a["high"], b["high"]) < max(a["low"], b["low"]):
            strong += 1
            strong_credit += val
    return dict(
        method=method,
        scope=scope,
        n_candidates=len(full),
        measured_candidates=len(g),
        pairs=num,
        concordance=credit / num if num else np.nan,
        robust_pairs=strong,
        robust_concordance=strong_credit / strong if strong else np.nan,
        top_identifiable=identifiable,
        top_measured="|".join(sorted(winners)),
        pick=call[0] if call else "",
        first3="|".join(call[:3]),
        hit1=len(winners.intersection(call[:1])) / len(winners) if identifiable else np.nan,
        hit3=len(winners.intersection(call[:3])) / len(winners) if identifiable else np.nan,
    )


def native_sun(graph):
    join, raw = sun_tables()
    feat = descriptors(graph, PLACES.values(), COMP)
    assert len(feat) == 40, feat.groupby("placement").size()
    save("sun-native-graph-features.csv", feat)
    fold_rows = []
    test_metrics = []
    allr = []
    foldweights = {}
    for donor, place in itertools.product(
        sorted(raw.donor.unique()), sorted(raw.placement.unique())
    ):
        train_dat = raw[(raw.donor != donor) & (raw.placement != place)]
        model, pp = train(train_dat, feat)
        assert donor not in set(pp.donor) and place not in set(pp.placement)
        fold = f"{donor}_{place}"
        foldweights[fold] = model.snapshot()
        fold_rows.append(
            dict(
                fold=fold,
                test_donor=int(donor),
                test_placement=place,
                train_hosts=pp.host.nunique(),
                train_donors=pp.donor.nunique(),
                train_places=pp.placement.nunique(),
                train_pairs=len(pp),
                train_host_keys="|".join(sorted(pp.host.unique())),
            )
        )
        ss = predictions(model, feat[feat.placement == place])
        sub = raw[(raw.donor == donor) & (raw.placement == place)]
        for host, g in sub.groupby("host"):
            obs = g.assign(
                measured=g.cells.astype(float),
                low=g.cells.astype(float),
                high=g.cells.astype(float),
            )
            residue = int(join.set_index("host").loc[host, "residual"])
            for row in ss.to_dict("records"):
                allr.append(
                    dict(
                        donor=int(donor),
                        host=host,
                        fold=fold,
                        observed_cells=obs.set_index("candidate").measured.get(
                            row["candidate"], np.nan
                        ),
                        **row,
                    )
                )
            for scope, method in itertools.product(["all", "nonlocal"], METHODS):
                test_metrics.append(
                    dict(
                        donor=donor,
                        placement=place,
                        host=host,
                        fold=fold,
                        **score_group(ss, obs, residue, scope, method, graph, place),
                    )
                )
    m, pp = train(raw, feat)
    save(
        "sun-full-model.json",
        dict(
            features=FEATURES,
            model=m.snapshot(),
            training_hosts=20,
            training_rows=len(raw),
            training_pairs=len(pp),
        ),
    )
    save("sun-fold-models.json", foldweights)
    save("sun-crossed-folds.csv", pd.DataFrame(fold_rows))
    save("sun-oof-predictions.csv", pd.DataFrame(allr))
    out = pd.DataFrame(test_metrics)
    save("sun-host-tests.csv", out)
    block = out.groupby(["method", "scope", "donor", "placement"], as_index=False).agg(
        concordance=("concordance", "mean"),
        hit1=("hit1", "mean"),
        hit3=("hit3", "mean"),
        hosts=("host", "size"),
        pairs=("pairs", "sum"),
    )
    save("sun-block-tests.csv", block)
    agg = block.groupby(["scope", "method"], as_index=False).agg(
        concordance=("concordance", "mean"),
        top1=("hit1", "mean"),
        top3=("hit3", "mean"),
        donor_placement_blocks=("donor", "size"),
        blocks_with_top=("hit1", "count"),
        rank_pairs=("pairs", "sum"),
    )
    save("sun-summary.csv", agg)
    return m


def hsieh_table():
    file = DATA / "hsieh-si.pdf"
    rows = []
    with pdfplumber.open(file) as pdf:
        for i, (loc, text) in enumerate(
            [("CP", "striatal"), ("TH", "thalamic"), ("MOp", "motor")], 4
        ):
            page = pdf.pages[i].extract_text()
            assert text in page.lower()
            for line in page.splitlines():
                f = line.split()
                if (
                    len(f) != 11
                    or not re.fullmatch(r"\w+", f[0])
                    or not all(re.fullmatch(r"[01]\.\d{3}", c) for c in f[1:])
                ):
                    continue
                n = np.asarray(f[1:], float)
                assert (
                    abs(np.mean(n[:3]) - n[3]) < 0.00101 and abs(np.mean(n[5:8]) - n[8]) < 0.00101
                )
                rows.append(
                    dict(
                        placement=loc,
                        candidate=f[0],
                        measured=n[3] + n[8],
                        low=n[:3].min() + n[5:8].min() - 0.001,
                        high=n[:3].max() + n[5:8].max() + 0.001,
                        ipsi_mean=n[3],
                        contra_mean=n[8],
                        page=i + 1,
                        **{f"ipsi_{j + 1}": n[j] for j in range(3)},
                        **{f"contra_{j + 1}": n[5 + j] for j in range(3)},
                    )
                )
    d = pd.DataFrame(rows)
    assert len(d) == 60 and d.groupby("placement").size().eq(20).all()
    save("hsieh-source-table.csv", d)
    return d


def external(graph, model):
    data = hsieh_table()
    out = []
    allr = []
    pairrows = []
    for place, group in data.groupby("placement"):
        feat = descriptors(graph, [place], group.candidate)
        scores = predictions(model, feat)
        mids = group.merge(scores, on=["placement", "candidate"], how="left")
        allr.append(mids)
        for method in METHODS[:-1]:
            for scope in ["all", "nonlocal"]:
                out.append(
                    dict(
                        placement=place,
                        **score_group(scores, group, 0, scope, method, graph, place, True),
                    )
                )
            for a, b in itertools.combinations(
                sorted(
                    mids.dropna(subset=[method]).to_dict("records"), key=lambda x: x["candidate"]
                ),
                2,
            ):
                if graph.overlapping(a["candidate"], b["candidate"]):
                    continue
                delta = a["measured"] - b["measured"]
                if abs(delta) <= 0.002 + 1.0e-10:
                    continue

                def sign(s):
                    return int(s > 1.0e-10) - int(s < -1.0e-10)

                robust = a["low"] > b["high"] or b["low"] > a["high"]
                pairrows.append(
                    dict(
                        placement=place,
                        A=a["candidate"],
                        B=b["candidate"],
                        method=method,
                        observed=sign(delta),
                        call=sign(a[method] - b[method]),
                        robust=robust,
                    )
                )
    save("hsieh-nominations.csv", pd.concat(allr))
    save("hsieh-placement-tests.csv", pd.DataFrame(out))
    pairs = pd.DataFrame(pairrows)
    sw = []
    for (a, b, m), s in pairs.groupby(["A", "B", "method"]):
        for x, y in itertools.combinations(s.itertuples(), 2):
            if x.observed * y.observed < 0:
                sw.append(
                    dict(
                        A=a,
                        B=b,
                        method=m,
                        first=x.placement,
                        second=y.placement,
                        observed1=x.observed,
                        observed2=y.observed,
                        pred1=x.call,
                        pred2=y.call,
                        stringent=x.robust and y.robust,
                        both_correct=x.observed == x.call and y.observed == y.call,
                    )
                )
    save("hsieh-source-pairs.csv", pairs)
    save("hsieh-switches.csv", pd.DataFrame(sw))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = Connectome()
    m = native_sun(g)
    external(g, m)
    print(pd.read_csv(OUT / "sun-summary.csv").round(3).to_string(index=False))
    ext = pd.read_csv(OUT / "hsieh-placement-tests.csv")
    print(
        ext.query("scope=='all'")[
            ["placement", "method", "n_candidates", "pick", "top_measured", "concordance", "hit1"]
        ]
        .round(3)
        .to_string(index=False)
    )
    ss = pd.read_csv(OUT / "hsieh-switches.csv")
    print(ss.query("stringent").groupby("method").both_correct.agg(["size", "sum"]))


if __name__ == "__main__":
    main()
