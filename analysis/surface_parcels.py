"""Aggregate original es-fMRI GIFTI time series onto the DK68 fsaverage5 labels."""

import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
from paths import DATA


def extract(left, right):
    names = [
        s.strip().replace("hemi-", "").replace("_lab-", "_")
        for s in (DATA / "dk68-label.txt").read_text().splitlines()
        if s.strip()
    ]
    series = []
    coverage = []
    for hemi, path in [("L", left), ("R", right)]:
        labels = nib.load(DATA / f"fsavg5-{hemi}-dk.label.gii")
        vertices = np.asarray(labels.darrays[0].data)
        lookup = {label.label: label.key for label in labels.labeltable.labels}
        image = nib.load(path)
        data = (
            np.asarray(image.darrays[0].data)
            if len(image.darrays) == 1
            else np.stack([d.data for d in image.darrays])
        )
        if data.shape[1] != len(vertices):
            data = data.T
        if data.shape[1] != len(vertices):
            raise ValueError("GIFTI vertex dimension does not match the atlas")
        for name in (n for n in names if n.startswith(hemi + "_")):
            vox = data[:, vertices == lookup[name.split("_", 1)[1]]].astype(float)
            med = np.median(vox, axis=0)
            sd = vox.std(0)
            positive = med[med > 0]
            ok = np.zeros(len(med), bool)
            if len(positive):
                ok = (
                    np.isfinite(vox).all(0)
                    & (med > 0.1 * np.median(positive))
                    & (sd > 1e-6)
                    & (med / np.maximum(sd, 1e-6) >= 10)
                )
            coverage.append(ok.mean())
            series.append(vox[:, ok].mean(1) if ok.mean() >= 0.7 else np.full(len(vox), np.nan))
    return np.column_stack(series), np.asarray(coverage)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    t, c = extract(a.left, a.right)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.output, t)
    np.save(a.output.with_name(a.output.stem + "-coverage.npy"), c)
