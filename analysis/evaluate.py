"""Evaluate held placements and jointly held placement pairs without using test labels for mixture fitting."""

from resolution import *
from itertools import combinations

OUT = ROOT / "results"
MOD = ROOT / "model"
D = TRACING
METHODS = ["mixture", "contact", "nearest", "one_step", "afferent", "local_first"]


def credit(v, o):
    return 1.0 if v == o else 0.5 if v == 0 else 0.0


def sign(x):
    return int(x > 1e-12) - int(x < -1e-12)


def label(a, b, m):
    if m == "local_first":
        v = sign(a[m] - b[m])
        if v == 0:
            v = sign(a["one_step"] - b["one_step"])
        return v
    return sign(a[m] - b[m])


def describe(f, m, truth, g, lim):
    order = policy_order(f, m)
    truth = truth.set_index("candidate")
    maxval = truth.measured.max()
    best = set(truth[abs(truth.measured - maxval) < 1e-12].index)
    measured = g1 = order.merge(
        truth, left_on="candidate", right_index=True, how="inner", validate="one_to_one"
    )
    pairs = []
    for a, b in combinations(sorted(g1.to_dict("records"), key=lambda r: r["candidate"]), 2):
        if g.overlapping(a["candidate"], b["candidate"]):
            continue
        diff = a["measured"] - b["measured"]
        if abs(diff) <= lim + 1e-12:
            continue
        o = sign(diff)
        v = label(a, b, m)
        strong = a["low"] > b["high"] or b["low"] > a["high"]
        pairs.append(
            dict(
                A=a["candidate"],
                B=b["candidate"],
                obs=o,
                pred=v,
                robust=strong,
                credit=credit(v, o),
            )
        )
    first = order.iloc[0]["candidate"]
    three = list(order.candidate.head(3))
    strong = [p["credit"] for p in pairs if p["robust"]]
    inds = [i for i, s in enumerate(order.candidate, 1) if s in best]
    return dict(
        pick=first,
        truth="|".join(sorted(best)),
        winner_rank=min(inds) if inds else None,
        top1=float(first in best) / len(best),
        top3=len(set(three) & best) / len(best),
        first3="|".join(three),
        pairs=len(pairs),
        pair_accuracy=np.mean([p["credit"] for p in pairs]) if pairs else np.nan,
        robust_pairs=len(strong),
        robust_accuracy=np.mean(strong) if strong else np.nan,
        observed_gap=maxval - truth.at[first, "measured"] if first in truth.index else np.nan,
    ), pairs


def main():
    OUT.mkdir(exist_ok=True)
    g = Atlas().g
    ft = pd.read_csv(MOD / "all-development-features.csv")
    w = json.loads((MOD / "frozen-model.json").read_text())["weights"]
    h = pd.read_csv(D / "hsieh-source-table.csv")
    sun = pd.read_csv(D / "sun-author-counts.csv")
    ref = pd.read_csv(D / "hsieh-switches.csv")
    results = []
    allpairs = []
    scores = []
    sw = []
    oldr = pd.read_csv(D / "hsieh-nominations.csv")
    # Only broad-only or location-blocked estimates enter the evaluation grid.
    for v in ["pooled hierarchy", "localized hierarchy", "combined held location"]:
        for mode in (
            ["parcel"]
            if v == "pooled hierarchy"
            else (
                ["coord", "narrow", "wide", "surface", "parcel"]
                if v == "combined held location"
                else ["coord"]
            )
        ):
            for loc, truth in h.groupby("placement"):
                f = ft[(ft.study == "Hsieh") & (ft["mode"] == mode) & (ft.placement == loc)].copy()
                key = {
                    "pooled hierarchy": "broad named",
                    "localized hierarchy": "broad coordinate",
                }.get(v) or "hold " + loc
                f["mixture"] = f[COLUMNS].to_numpy() @ np.asarray(w[key])
                if v == "combined held location" and mode == "coord":
                    for row in f.to_dict("records"):
                        scores.append(dict(**row, mass=row["mixture"], training_key=key))
                for met in METHODS:
                    summary, pairs = describe(f, met, truth, g, 0.002)
                    results.append(
                        dict(variant=v, geometry=mode, placement=loc, method=met, **summary)
                    )
                    if met == "mixture" and mode in ["coord", "parcel"]:
                        allpairs.extend(
                            dict(variant=v, geometry=mode, placement=loc, **p) for p in pairs
                        )
    for v, mode in [
        ("pooled hierarchy", "parcel"),
        ("localized hierarchy", "coord"),
        ("combined held pair", "coord"),
        ("combined narrow", "narrow"),
        ("combined wide", "wide"),
        ("combined surface", "surface"),
        ("combined named", "parcel"),
    ]:
        for p1, p2 in combinations(sorted(h.placement.unique()), 2):
            key = {
                "pooled hierarchy": "broad named",
                "localized hierarchy": "broad coordinate",
            }.get(v) or "hold " + "/".join([p1, p2])
            aa = {}
            for loc in [p1, p2]:
                f = ft[(ft.study == "Hsieh") & (ft["mode"] == mode) & (ft.placement == loc)].copy()
                f["mixture"] = f[COLUMNS].to_numpy() @ np.asarray(w[key])
                for met in METHODS:
                    _, pp = describe(f, met, h[h.placement == loc], g, 0.002)
                    aa[loc, met] = {(p["A"], p["B"]): p for p in pp}
            for met in METHODS:
                x, y = aa[p1, met], aa[p2, met]
                for k in sorted(set(x) & set(y)):
                    a, b = x[k], y[k]
                    if a["obs"] * b["obs"] >= 0:
                        continue
                    sw.append(
                        dict(
                            variant=v,
                            geometry=mode,
                            method=met,
                            place1=p1,
                            place2=p2,
                            A=k[0],
                            B=k[1],
                            obs1=a["obs"],
                            obs2=b["obs"],
                            pred1=a["pred"],
                            pred2=b["pred"],
                            strict=a["robust"] and b["robust"],
                            both_correct=(a["pred"] == a["obs"] and b["pred"] == b["obs"]),
                            training_key=key,
                        )
                    )
    rd = pd.DataFrame(results)
    ss = pd.DataFrame(sw)
    csv_out(OUT / "location-holdouts.csv", rd)
    csv_out(OUT / "jointly-held-switches.csv", ss)
    csv_out(OUT / "pair-diagnostics.csv", allpairs)
    csv_out(OUT / "crossfit-fine-scores.csv", scores)
    totals = (
        ss[ss.strict]
        .groupby(["variant", "geometry", "method"], as_index=False)
        .agg(n=("both_correct", "size"), both_correct=("both_correct", "sum"))
    )
    assert totals.n.eq(17).all()
    csv_out(OUT / "switch-summary.csv", totals)
    sd = []
    for host, z in sun.groupby("host"):
        donor = int(z.donor.iloc[0])
        loc = z.placement.iloc[0]
        known = z.rename(columns={"cells": "measured"}).set_index("candidate").measured
        truth = pd.DataFrame(
            dict(candidate=COMP, measured=known.reindex(COMP, fill_value=0).to_numpy())
        )
        truth["low"] = truth["high"] = truth.measured
        for mode in ["coord", "parcel"]:
            f = ft[(ft.study == "Sun") & (ft["mode"] == mode) & (ft.placement == loc)].copy()
            f["mixture"] = f[COLUMNS].to_numpy() @ np.asarray(w[f"Sun {donor} {loc} {mode}"])
            for met in METHODS:
                vals, _ = describe(f, met, truth, g, 0)
                # Parallel check identical to the previous published-pair estimand rather than including reconstructed zeros.
                _, obs_pairs = describe(f, met, truth[truth.candidate.isin(known.index)], g, 0)
                sd.append(
                    dict(
                        donor=donor,
                        host=host,
                        placement=loc,
                        geometry=mode,
                        method=met,
                        **vals,
                        explicit_pairs=len(obs_pairs),
                        explicit_concordance=np.mean([r["credit"] for r in obs_pairs]),
                    )
                )
    so = pd.DataFrame(sd)
    csv_out(OUT / "sun-held-hosts.csv", so)
    summary = (
        so.groupby(["geometry", "method", "donor", "placement"])[
            ["top1", "top3", "pair_accuracy", "explicit_concordance"]
        ]
        .mean()
        .groupby(["geometry", "method"])
        .mean()
        .reset_index()
    )
    csv_out(OUT / "sun-summary.csv", summary)
    print(
        rd[
            ((rd.variant == "pooled hierarchy") | (rd.geometry == "coord"))
            & (rd.method == "mixture")
        ][["variant", "placement", "pick", "winner_rank", "pair_accuracy"]]
        .round(3)
        .to_string(index=False)
    )
    print(
        totals[
            (totals.geometry.isin(["coord", "parcel"]))
            & totals.variant.isin(["combined held pair", "localized hierarchy", "pooled hierarchy"])
        ]
        .pivot(index="method", columns="variant", values="both_correct")
        .to_string()
    )


if __name__ == "__main__":
    main()
