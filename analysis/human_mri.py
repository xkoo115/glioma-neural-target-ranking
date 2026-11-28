"""From original preoperative lesion masks to audited right-frontal choices."""

from functools import lru_cache
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from native_rank import Connectome, PairRanker, PLACES, COMP, descriptors, train, weights
from paths import DATA, TRACING, WORK
from template_registration import main as register_templates

A, B = "R_precentral", "R_superiorfrontal"
CHANNELS = ["direct", "two_step", "three_step", "reverse", "fingerprint", "centrality"]
LOBES = {
    "front": "superiorfrontal rostralmiddlefrontal caudalmiddlefrontal medialorbitofrontal lateralorbitofrontal frontalpole parsopercularis parsorbitalis parstriangularis precentral paracentral",
    "pariet": "superiorparietal inferiorparietal postcentral supramarginal precuneus",
    "tempor": "bankssts superiortemporal middletemporal inferiortemporal transversetemporal temporalpole fusiform entorhinal parahippocampal",
    "occip": "cuneus lateraloccipital lingual pericalcarine",
    "insul": "insula",
    "cingul": "isthmuscingulate posteriorcingulate rostralanteriorcingulate caudalanteriorcingulate",
}


def choose(value):
    return A if value > 1e-10 else B if value < -1e-10 else "tie"


def inventory():
    records = {}
    for f in sorted((DATA / "openneuro-masks").rglob("sub-*_MNI152_tumor-mask.nii.gz")):
        records["OpenNeuro", f.name.split("_MNI")[0]] = ("expert", f)
    for name in ["upenn-masks", "upenn-official"]:
        for f in sorted((DATA / name).rglob("UPENN-GBM-*_11_*segm.nii.gz")):
            mode = "auto" if "automated_approx" in f.name else "reviewed"
            key = ("UPENN", f.name.split("_11_")[0] + "_11")
            if key not in records or mode == "reviewed":
                records[key] = (mode, f)
    return records


def preferred_examples(ids):
    f = inventory()
    return {p: f["UPENN", p][1] for p in ids}


def native_model():
    raw = pd.read_csv(TRACING / "sun-author-counts.csv")
    desc = descriptors(Connectome(), PLACES.values(), COMP)
    _, pairs = train(raw, desc)
    model = PairRanker(kernel=False, penalty=0.05).fit(
        desc[CHANNELS].to_numpy(), pairs.u.to_numpy(), pairs.v.to_numpy(), weights(pairs)
    )
    names = [
        s if "_" in s else s[0] + "_" + s[1:]
        for s in np.loadtxt(DATA / "strucLabels_with_sctx.csv", dtype=str, delimiter=",")
    ]
    W = np.loadtxt(DATA / "strucMatrix_with_sctx.csv", delimiter=",")
    if W.shape != (82, 82) or not np.allclose(W, W.T) or not (W.sum(1) > 0).all():
        raise ValueError("Unexpected structural matrix")
    P = W / W.sum(1, keepdims=True)
    P2 = P @ P
    P3 = P2 @ P
    central = np.full(len(P), 1 / len(P))
    for _ in range(160):
        q = 0.85 * (central @ P)
        central = q + (1 - q.sum()) / len(q)
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    F = np.stack(
        [np.log1p(1000 * v) for v in [P, P2, P3, P.T]]
        + [U @ U.T, np.broadcast_to(np.log1p(1000 * central)[:, None], P.shape)],
        axis=-1,
    )
    scores = model.score(F.reshape(-1, 6)).reshape(len(P), len(P))
    j, k = names.index(A), names.index(B)
    return pd.Series(scores[j] - scores[k], index=names), pd.Series(P[j] - P[k], index=names)


def main():
    out = WORK / "source-data/human"
    out.mkdir(parents=True, exist_ok=True)
    records = inventory()
    if not records:
        raise ValueError("No public tumour masks. See the MRI section in DATASETS.md.")
    if any(k[0] == "UPENN" for k in records) and not (WORK / "human/sri-to-mni.json").exists():
        register_templates()
    reg = (
        json.loads((WORK / "human/sri-to-mni.json").read_text())["affine"]["sri_RAS_to_mni_RAS"]
        if any(k[0] == "UPENN" for k in records)
        else None
    )
    atlas = nib.load(DATA / "dk68.nii.gz")
    names = [
        v.strip().replace("hemi-", "").replace("_lab-", "_")
        for v in (DATA / "dk68-label.txt").read_text().splitlines()
        if v.strip()
    ]
    if len(names) != 68:
        raise ValueError("Expected 68 cortical labels")
    mm = np.asarray(atlas.dataobj)
    centres = np.stack(
        [
            nib.affines.apply_affine(atlas.affine, np.argwhere(mm == names.index(s) + 1).mean(0))
            for s in [A, B]
        ]
    )
    lobar = {p: l for l, entries in LOBES.items() for p in entries.split()}
    approx, direct = native_model()
    delta = approx.loc[names].to_numpy()

    @lru_cache(maxsize=10)
    def grid(shape, xf):
        return np.asarray(
            resample_from_to(atlas, (shape, np.array(xf).reshape(4, 4)), order=0).dataobj,
            dtype=np.int16,
        ).ravel()

    calls = []
    parts = []
    for (co, person), (mode, path) in sorted(records.items()):
        image = nib.load(path)
        seg = np.asanyarray(image.dataobj)
        idx = np.flatnonzero(seg.ravel() > 0)
        if not len(idx):
            continue
        M = image.affine if co == "OpenNeuro" else np.asarray(reg) @ image.affine
        xyz = np.array(np.unravel_index(idx, seg.shape))
        x = M[0, :3] @ xyz + M[0, 3]
        if (x > 1e-6).sum() <= (x < -1e-6).sum():
            continue
        hist = np.bincount(grid(seg.shape, tuple(M.ravel()))[idx], minlength=69)[1:]
        if not hist.sum():
            continue
        totals = {
            l: sum(hist[i] for i, n in enumerate(names) if n.startswith("R_") and lobar[n[2:]] == l)
            for l in LOBES
        }
        if not totals["front"] or [l for l, v in totals.items() if v == max(totals.values())] != [
            "front"
        ]:
            continue
        w = hist / hist.sum()
        margin = float(w @ delta)
        first = choose(margin)
        allowed = (w > 0) & (w < 1 - 1e-12)
        changed = sum(
            choose((margin - w[i] * delta[i]) / (1 - w[i])) != first
            for i in np.flatnonzero(allowed)
        )
        xyz0 = nib.affines.apply_affine(M, xyz.mean(1))
        dist = np.linalg.norm(centres - xyz0, axis=1)
        calls.append(
            dict(
                patient=person,
                cohort=co,
                mask=mode,
                native_choice=first,
                native_margin=margin,
                nearest=choose(dist[1] - dist[0]),
                direct=choose(w @ direct.loc[names]),
                n_omissions=int(allowed.sum()),
                changed=int(changed),
                every_omission_stable=(not changed) if allowed.any() else None,
            )
        )
        for i in np.flatnonzero(w):
            parts.append(
                dict(
                    patient=person,
                    cohort=co,
                    parcel=names[i],
                    weight=w[i],
                    native_contribution=w[i] * delta[i],
                )
            )
    if not calls:
        raise ValueError("No mask met the right-frontal eligibility criteria")
    frame = pd.DataFrame(calls)
    frame.to_csv(out / "native-human-predictions.csv", index=False, float_format="%.12g")
    pd.DataFrame(parts).to_csv(
        out / "native-human-contributions.csv", index=False, float_format="%.12g"
    )
    stats = frame.groupby("cohort").agg(
        n=("patient", "size"), stable_all_omissions=("every_omission_stable", "sum")
    )
    stats.to_csv(out / "native-human-summary.csv")
    print(stats.to_string())


if __name__ == "__main__":
    main()
