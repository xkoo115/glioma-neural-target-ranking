"""Fit on tracing data only; score anatomical menus before any new tumour endpoint retrieval."""

from pathlib import Path
import datetime, hashlib, itertools, json
import numpy as np
import pandas as pd
from resolution import *
from paths import projection_workbook

OUT = ROOT / "model"
D = TRACING
METHOD = ["mixture", "contact", "one_step", "afferent", "nearest", "local_first"]


def load_evidence():
    h = pd.read_csv(D / "hsieh-source-table.csv")
    raw = pd.read_csv(D / "sun-author-counts.csv")
    ids = pd.read_csv(D / "sun-host-binding.csv")
    assert len(ids) == 20 and ids.residual.eq(0).all() and len(h) == 60
    return raw, ids, h


def build():
    OUT.mkdir(exist_ok=True)
    ver = ROOT / "verification"
    ver.mkdir(exist_ok=True)
    g = Atlas()
    raw, ids, h = load_evidence()
    feature = {}
    diagnostics = []
    for mode in ["parcel", "coord", "narrow", "wide", "surface"]:
        for study, places in [("Sun", SUN), ("Hsieh", HS)]:
            a = []
            for loc in places:
                names = COMP if study == "Sun" else h[h.placement == loc].candidate.tolist()
                tab, rec = rows_for(g, study, loc, names, mode)
                a.append(tab)
                diagnostics.append(rec)
            feature[study, mode] = pd.concat(a, ignore_index=True)
    csv_out(OUT / "geometry-qc.csv", diagnostics)
    allf = pd.concat([f.assign(mode=m) for (s, m), f in feature.items()], ignore_index=True)
    csv_out(OUT / "all-development-features.csv", allf)
    sw = {}
    fw = {}
    for mode in ["parcel", "coord"]:
        sw[mode] = groups_sun(feature["Sun", mode], raw, ids)
        fw[mode] = fit_mixture(sw[mode])
    weights = {"broad named": fw["parcel"].tolist(), "broad coordinate": fw["coord"].tolist()}
    fine = groups_fine(g, feature["Hsieh", "coord"], h, list(HS))
    full = fit_mixture(sw["coord"] + fine)
    weights["combined deployment"] = full.tolist()
    for k in [1, 2]:
        for hold in itertools.combinations(sorted(HS), k):
            pp = [p for p in HS if p not in hold]
            weights["hold " + "/".join(hold)] = fit_mixture(
                sw["coord"] + groups_fine(g, feature["Hsieh", "coord"], h, pp)
            ).tolist()
    for donor, loc in itertools.product(sorted(ids.donor.unique()), SUN):
        trainids = ids[(ids.donor != donor) & (ids.placement != loc)]
        data = raw[raw.host.isin(trainids.host)]
        for mode in ["parcel", "coord"]:
            weights[f"Sun {int(donor)} {loc} {mode}"] = fit_mixture(
                groups_sun(feature["Sun", mode], data, trainids)
            ).tolist()
    spec = {
        "channels": COLUMNS,
        "weights": weights,
        "deploy": "combined deployment",
        "brain_frame": "Allen 100um",
        "reference_sign": "inhibit higher mass; forced activation lower mass is relative only",
        "source_training": [
            "Sun native Fig 2g/2i and ED5h",
            "Hsieh native SI Table S1, all three locations",
        ],
        "therapeutic_outcome_training": "none in mass mixture",
        "inactive_W_regions": [n for i, n in enumerate(g.sources) if not g.active[i]],
        "contact_kernel_mm": 0.75,
        "coordinate_kernel_mm": 0.5,
        "regularization": 0.02,
    }
    json_out(OUT / "frozen-model.json", spec)
    # All possible candidate masses are available by summing registered atoms; no new endpoint may change this table.
    extras = "MO SS ACAv ACAd PL ILA ORB FRP HIP VIS AUD STR PAL MB RSPd BST".split()
    locs = list(dict.fromkeys(GRID + extras + g.sources))
    atom = []
    calls = []
    coverage = []
    meta = []

    def register(key, loc, ch, rc):
        meta.append(dict(case_key=key, **rc))
        mat, raw_flow = ch
        mass = mat @ full
        for i in np.flatnonzero(g.active):
            atom.append(
                dict(
                    case_key=key,
                    lesion=loc,
                    atom=g.sources[i % g.n],
                    side="ipsi" if i < g.n else "contra",
                    volume_mm3=g.volumes[i],
                    mass=mass[i],
                    per_volume_one_step=raw_flow[i],
                    **dict(zip(COLUMNS, mat[i])),
                )
            )
        feats = []
        for name, reg, side in [(n, n, "both") for n in NUCLEI] + [
            ("local_ipsi", loc, "ipsi"),
            ("local_contra", loc, "contra"),
        ]:
            ds = g.candidate(ch, rc, reg, side)
            coverage.append(dict(case_key=key, candidate=name, scoreable=ds is not None))
            if ds is not None:
                feats.append(dict(candidate=name, parcel=reg, side=side, **ds))
        f = pd.DataFrame(feats)
        f["mixture"] = f[COLUMNS].to_numpy() @ full
        for method in METHOD:
            for action in ["inhibit", "activate"]:
                z = policy_order(f, method, action)
                for rank, row in enumerate(z.to_dict("records"), 1):
                    calls.append(
                        dict(
                            case_key=key,
                            lesion=loc,
                            method=method,
                            protocol_action=action,
                            candidate=row["candidate"],
                            parcel=row["parcel"],
                            side=row["side"],
                            rank=rank,
                            score=row[method],
                        )
                    )

    for loc in locs:
        ch, rc = g.channels(loc)
        if ch is not None:
            register(loc, loc, ch, rc)
    for study, places in [("Sun", SUN), ("Hsieh", HS)]:
        for loc, co in places.items():
            ch, rc = g.channels(loc, co, "surface" if study == "Sun" else "bregma")
            register(study + "_" + loc, loc, ch, rc)
    csv_out(OUT / "atoms.csv", atom)
    csv_out(OUT / "locked-predictions.csv", calls)
    csv_out(OUT / "candidate-coverage.csv", coverage)
    csv_out(OUT / "registry-lesions.csv", meta)
    keys = [
        Path(__file__),
        CODE / "resolution.py",
        CODE / "connectome.py",
        DATA / "annotation-100.nrrd",
        DATA / "ontology.json",
        projection_workbook(DATA),
        D / "sun-host-binding.csv",
        D / "sun-author-counts.csv",
        D / "hsieh-source-table.csv",
        OUT / "frozen-model.json",
        OUT / "atoms.csv",
        OUT / "locked-predictions.csv",
        OUT / "registry-lesions.csv",
        OUT / "all-development-features.csv",
    ]
    record_inputs(
        ver / "model-freeze.json",
        keys,
        "Retrospective mass-model replay, before the therapeutic join",
    )


if __name__ == "__main__":
    build()
