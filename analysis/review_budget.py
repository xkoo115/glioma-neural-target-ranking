"""Freeze equal-budget source nominations, then join measured profiles in a separate invocation."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from ordinal import COL, Ordinal
from paths import PACKAGE, WORK, TRACING, record_inputs, validate_receipt
from resolution import policy_order
from review_readouts import NAMED, DIVISIONS, TETZ, external_readings

OUT = WORK / "review-budget"
CFG = PACKAGE / "config/shortlist-review.json"
UNIT = ["study", "panel", "donor", "lesion", "side", "family"]
STRATUM = UNIT + ["scope", "fit"]


def menus():
    # Only the names of the reported sources and the pre-intervention locations enter here.
    baseline = pd.read_csv(
        WORK / "model/all-development-features.csv",
        usecols=["study", "mode", "placement", "candidate"],
    )
    fine = baseline.query("study == 'Hsieh' and mode == 'coord'")
    for loc, rows in fine.groupby("placement"):
        yield ("Hsieh", loc, "LN229", loc, "both", "named"), rows.candidate.tolist()
    for panel, donor, location, family in [
        ("1G", "XN171016B", "ACA", "named"),
        ("S2D", "XN201026A", "ACA", "named"),
        ("S2G", "XN161126A", "ACA", "named"),
        ("1D", "XN171016B", "ACA", "broad"),
        ("S2C", "XN201026A", "ACA", "broad"),
        ("S2F", "XN161126A", "ACA", "broad"),
        ("S3C", "XN171016B", "HIP", "broad"),
        ("S4C", "XN171016B", "CP", "broad"),
    ]:
        for side in ["ipsi", "contra"]:
            yield (
                ("Yang", panel, donor, location, side, family),
                NAMED if family == "named" else DIVISIONS,
            )
    for loc in ["Isocortex", "CP"]:
        yield ("Tetzlaff", "5H", "published group", loc, "both", "broad"), TETZ


def protected_packet(ai, nearest, n):
    first = list(dict.fromkeys([nearest[0], ai[0]]))
    ordered = sorted(
        ai,
        key=lambda x: (
            max(ai.index(x), nearest.index(x)),
            ai.index(x) + nearest.index(x),
            nearest.index(x),
            x,
        ),
    )
    return (first + [x for x in ordered if x not in first])[:n]


def issue():
    cfg = json.loads(CFG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    model = Ordinal()
    atlas = model.atlas
    channels = lru_cache(None)(atlas.channels)
    fits = pd.read_csv(WORK / "ordinal/weights.csv").set_index("held")
    baseline = pd.read_csv(WORK / "model/all-development-features.csv").query(
        "study == 'Hsieh' and mode == 'coord'"
    )
    scores, decisions, coverage = [], [], []
    for ident, sources in menus():
        study, _, _, loc, side, _ = ident
        case = dict(zip(UNIT, ident))
        if len(sources) != len(set(sources)):
            raise ValueError("Duplicated source in reported menu")
        rows = []
        for source in sources:
            # The paper explicitly names ventral pallidum. This label has no exact CCF option.
            if study == "Hsieh":
                value = (
                    baseline[
                        (baseline.placement == loc) & (baseline.candidate == source)
                    ]
                    .iloc[0]
                    .to_dict()
                )
            else:
                ch, seed = channels(loc)
                value = atlas.candidate(ch, seed, source, side)
            overlap = atlas.g.overlapping(source, loc)
            coverage.append(
                dict(
                    **case,
                    candidate=source,
                    supported=value is not None,
                    overlap=overlap,
                )
            )
            if value is not None:
                rows.append(
                    {**value, "candidate": source, "side": side, "overlap": overlap}
                )
        for scope in cfg["scopes"]:
            subset = pd.DataFrame(r for r in rows if scope == "all" or not r["overlap"])
            features = model.features(subset)
            for fit in [loc, "CP/MOp/TH"] if study == "Hsieh" else ["full"]:
                f = features.copy()
                f["ordinal"] = f[COL].to_numpy() @ fits.loc[fit, COL].to_numpy(float)
                ai, near = (
                    policy_order(f, method).candidate.tolist()
                    for method in ["ordinal", "nearest"]
                )
                k = cfg["primary_k"]
                shared = len(set(ai[:k]) & set(near[:k]))
                refer = (
                    cfg["referral"]["different_first"] and ai[0] != near[0]
                ) or shared < cfg["referral"]["minimum_shared_top3"]
                slots = min(
                    len(ai), cfg["review_budget"] if refer else cfg["automatic_budget"]
                )
                packet = protected_packet(ai, near, slots)
                key = dict(**case, scope=scope, fit=fit)
                decisions.append(
                    dict(
                        **key,
                        referred=refer,
                        slots=slots,
                        overlap_at_k=shared,
                        ai_first=ai[0],
                        nearest_first=near[0],
                        packet="|".join(packet),
                    )
                )
                for row in f.itertuples():
                    scores.append(
                        dict(
                            **key,
                            candidate=row.candidate,
                            ai_rank=ai.index(row.candidate) + 1,
                            nearest_rank=near.index(row.candidate) + 1,
                            ordinal=row.ordinal,
                            distance_mm=-row.nearest,
                        )
                    )
    for name, rows in [
        ("ranks", scores),
        ("decisions", decisions),
        ("coverage", coverage),
    ]:
        pd.DataFrame(rows).to_csv(
            OUT / (name + ".csv"), index=False, float_format="%.13g"
        )
    files = [
        CFG,
        PACKAGE / "analysis/review_budget.py",
        PACKAGE / "analysis/review_readouts.py",
        WORK / "ordinal/weights.csv",
        WORK / "model/frozen-model.json",
        WORK / "model/all-development-features.csv",
        WORK / "model/atoms.csv",
    ] + [OUT / (k + ".csv") for k in ["ranks", "decisions", "coverage"]]
    record_inputs(
        OUT / "calls-lock.json",
        files,
        "Baseline nominations, referral decisions and complete candidate coverage; prior to measured-profile join.",
    )


def readings():
    h = pd.read_csv(TRACING / "hsieh-source-table.csv")
    rows = [
        dict(
            study="Hsieh",
            panel=r.placement,
            donor="LN229",
            lesion=r.placement,
            side="both",
            family="named",
            candidate=r.candidate,
            point=r.measured,
            low=r.low,
            high=r.high,
            origin="published replicate table",
        )
        for r in h.itertuples()
    ]
    return pd.concat([pd.DataFrame(rows), external_readings()], ignore_index=True)


def compatible(frame):
    # A missing readout leaves the full range possible. No unseen source is assigned zero.
    return set(
        frame.loc[
            frame.high.fillna(np.inf) >= frame.low.fillna(-np.inf).max() - 1e-9,
            "candidate",
        ]
    )


def status(packet, winners):
    if winners.issubset(packet):
        return "hit"
    return "unresolved" if winners.intersection(packet) else "miss"


def evaluate():
    validate_receipt(OUT / "calls-lock.json")
    cfg = json.loads(CFG.read_text())
    ranks = pd.read_csv(OUT / "ranks.csv")
    choices = pd.read_csv(OUT / "decisions.csv").set_index(STRATUM)
    cov = pd.read_csv(OUT / "coverage.csv")
    truth = cov.merge(
        readings(),
        on=UNIT + ["candidate"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not truth._merge.eq("both").all():
        raise ValueError(
            "Every reported source must have an explicit reading or unreadable marker"
        )
    truth = truth.drop(columns="_merge")
    truth.to_csv(OUT / "measurements.csv", index=False)
    grouped = truth.groupby(UNIT)
    evaluated = []
    for keys, f in ranks.groupby(STRATUM):
        info = dict(zip(STRATUM, keys))
        t = grouped.get_group(keys[: len(UNIT)])
        if info["scope"] == "nonlocal":
            t = t[~t.overlap]
        scored = t[t.supported]
        if set(scored.candidate) != set(f.candidate):
            raise ValueError("Rank/measurement menu mismatch")
        all_possible, possible = compatible(t), compatible(scored)
        peak = scored.point.max()
        observed = set(
            scored.loc[np.isclose(scored.point, peak, atol=1e-9, rtol=0), "candidate"]
        )
        dec = choices.loc[keys]
        ai = f.sort_values("ai_rank").candidate.tolist()
        near = f.sort_values("nearest_rank").candidate.tolist()
        for budget in [*cfg["secondary_k"], "triage"]:
            k = int(dec.slots) if budget == "triage" else min(int(budget), len(ai))
            packets = {"ai": ai[:k], "nearest": near[:k]}
            if budget == "triage":
                packets["combined"] = dec.packet.split("|")
            for method, names in packets.items():
                packet = set(names)
                evaluated.append(
                    dict(
                        **info,
                        budget=budget,
                        method=method,
                        slots=k,
                        available=len(ai),
                        reported=len(t),
                        saturated=k == len(ai),
                        referred=bool(dec.referred),
                        candidates="|".join(names),
                        leading_readable="|".join(sorted(observed)),
                        point_hit=bool(packet & observed) if observed else None,
                        compatible_scored="|".join(sorted(possible)),
                        interval_status=status(packet, possible),
                        compatible_reported="|".join(sorted(all_possible)),
                        reported_status=status(packet, all_possible),
                        unsupported_possible="|".join(
                            sorted(all_possible - set(scored.candidate))
                        ),
                        unreadable=int(t.point.isna().sum()),
                    )
                )
    pd.DataFrame(evaluated).to_csv(OUT / "adjudication.csv", index=False)
    from review_summary import summarize

    summarize(OUT)
    print(
        "Wrote per-profile coverage, candidate costs and partial-identification bounds to",
        OUT,
    )
