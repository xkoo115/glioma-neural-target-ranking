"""Decode the authors' published 4dfp resting series and parcellate a common, verified grid."""

import io
from pathlib import Path
import re
import tarfile
import numpy as np
import scipy.sparse as sp
from scipy.io import loadmat
import nibabel as nib
from paths import DATA as S, WORK, sha256 as digest
import json

V = WORK / "functional"
CACHE = S


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def masked_rows(archive):
    # Validate all 65,549 rows directly against the same released subject/map, not just a guessed binary mask.
    selected = {}
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            if not member.isfile() or "Perceptron_rs1/RS_034_" not in member.name:
                continue
            tail = member.name.split("/")[-1]
            if tail.endswith("Perceptron_20110906.mat"):
                k = "matrix"
            elif tail.endswith("_V3.4dfp.img"):
                k = "volume"
            elif tail.endswith("_V3.4dfp.ifh"):
                k = "header"
            else:
                continue
            selected[k] = tf.extractfile(member).read()
            if len(selected) == 3:
                break
    h = selected["header"].decode()
    assert (
        "orientation             := 2" in h
        and "littleendian" in h
        and "73.5000  -87.0000  -84.0000" in h
    )
    maps = np.frombuffer(selected["volume"], dtype="<f4").reshape((-1, 8), order="F")
    ids = np.flatnonzero(np.any(maps != 0, axis=1) & np.isfinite(maps).all(axis=1))
    reference = loadmat(io.BytesIO(selected["matrix"]), variable_names=["V3"])["V3"]
    assert len(ids) == 65549 and np.array_equal(maps[ids, :], reference)
    return ids, h


def mapping(ids):
    # The 4dfp transverse disk grid is right->left, anterior->posterior, inferior->superior.
    # FSL's scaled-voxel coordinates for the corresponding axial 333 reference increase towards left/posterior-origin to anterior.
    # An independent coded-volume conversion by the reference nifti_4dfp utility verifies these voxel permutations.
    shape = (48, 64, 48)
    target_vox = np.column_stack(np.unravel_index(ids, shape, order="F"))
    reference_fsl = np.c_[
        3 * target_vox[:, 0],
        3 * (shape[1] - 1 - target_vox[:, 1]),
        3 * target_vox[:, 2],
        np.ones(len(ids)),
    ]
    T = np.loadtxt(S / "mni-to-711-fsl.mat")
    assert np.allclose(
        T, np.loadtxt(S / "711-1to3-fsl.mat") @ np.loadtxt(S / "mni-to-711-1mm.mat"), atol=0.0001
    )
    mni_fsl = reference_fsl @ np.linalg.inv(T).T
    # FSL standard MNI152_T1 LAS reference corner: RAS [+90,-126,-72] mm.
    mni = np.c_[90 - mni_fsl[:, 0], mni_fsl[:, 1] - 126, mni_fsl[:, 2] - 72]
    atl = nib.load(S / "dk68.nii.gz")
    a = np.rint(np.asanyarray(atl.dataobj)).astype(int)
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(atl.affine), mni)).astype(int)
    valid = (ijk >= 0).all(1) & (ijk < np.array(atl.shape)).all(1)
    labels = np.zeros(len(ids), int)
    labels[valid] = a[tuple(ijk[valid].T)]
    nn = np.bincount(labels, minlength=69)[1:]
    assert len(nn) == 68 and nn.min() >= 10
    for k in range(1, 69):
        meanx = mni[labels == k, 0].mean()
        assert meanx < 0 if k <= 34 else meanx > 0
    rows = np.flatnonzero(labels)
    reducer = sp.csr_matrix(
        (1 / nn[labels[rows] - 1], (labels[rows] - 1, rows)), shape=(68, len(ids))
    )
    checks = dict(
        brain_voxel_rows=len(ids),
        native_shape=shape,
        mapped_cortical_voxels=int(nn.sum()),
        min_voxels_per_parcel=int(nn.min()),
        max_voxels_per_parcel=int(nn.max()),
        corner_mni=[90, -126, -72],
        transform_matrix=T.tolist(),
        composition_difference=float(
            np.max(
                np.abs(
                    T - np.loadtxt(S / "711-1to3-fsl.mat") @ np.loadtxt(S / "mni-to-711-1mm.mat")
                )
            )
        ),
        release="OpenNeuro ds005003 v2.0.0",
        source_geometry="4dfp orientation 2; output matrix checked against individual voxel maps",
    )
    return reducer, checks


def main():
    archive = CACHE / "fda_language.tar.gz"
    V.mkdir(parents=True, exist_ok=True)
    ids, h = masked_rows(archive)
    reduce, checks = mapping(ids)
    out = V / "wustl-parcel-timeseries"
    out.mkdir(exist_ok=True)
    rows = []
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith("resid.mat"):
                continue
            sub = re.search(r"/(RS_\d{3})_", member.name)[1]
            part = re.search(r"Perceptron_rs([123])/", member.name)[1]
            b = tf.extractfile(member).read()
            arr = loadmat(io.BytesIO(b), variable_names=["rs_bold"])["rs_bold"]
            assert arr.shape[0] == len(ids) and np.isfinite(arr).all()
            series = (reduce @ arr).T
            assert len(series) > 15 and (np.std(series, axis=0) > 0).all()
            pp = out / f"{sub}-{part}.npy"
            np.save(pp, series)
            rows.append(
                dict(
                    subject=sub,
                    portion=part,
                    frames=len(series),
                    member=member.name,
                    sha256=digest(pp),
                )
            )
    assert len(rows) == 105 and len({r["subject"] for r in rows}) == 35
    checks["portions"] = rows
    save(V / "wustl-parcellation.json", checks)
    (V / "wustl-4dfp-header.txt").write_text(h)
    print("Verified and parcellated 105 portions from 35 people.", flush=True)


if __name__ == "__main__":
    main()
