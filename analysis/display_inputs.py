"""Compute original display geometry from atlas voxels and pretreatment segmentation labels."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_closing, map_coordinates
from skimage.measure import marching_cubes
import nibabel as nib
from resolution import Atlas, HS, ROOT, DATA, digest, json_out

OUT = ROOT / "display-data"
OUT.mkdir(parents=True, exist_ok=True)


def mesh(a):
    vol = a.vol
    zz = np.arange(vol.shape[2])[None, None, :]
    source = {}

    def get(name, mask, step):
        v, f, _, _ = marching_cubes(
            gaussian_filter(mask.astype(np.float32), 0.85), 0.48, step_size=step
        )
        source[name + "_vertices"] = v.astype("float32") * 0.1
        source[name + "_faces"] = f.astype("int32")

    get("brain", (vol > 0) & (zz < 57), 2)
    from scipy.ndimage import distance_transform_edt

    ids = source["brain_vertices"][source["brain_faces"]].mean(1) * 10
    vox = np.rint(ids).astype(int)
    vox[:, 2] = np.minimum(vox[:, 2], 56)
    near = distance_transform_edt(vol == 0, return_indices=True, return_distances=False)
    rid = vol[tuple(near[:, vox[:, 0], vox[:, 1], vox[:, 2]])]
    classes = [
        "Isocortex",
        "OLF",
        "HIP",
        "TH",
        "HY",
        "MB",
        "P",
        "MY",
        "CB",
        "STR",
        "PAL",
        "fiber tracts",
    ]
    owner = {
        v["id"]: next(
            (j + 1 for j, k in enumerate(classes) if k == n or k in a.g.paths.get(n, [])), 0
        )
        for n, v in a.g.nodes.items()
    }
    source["brain_categories"] = np.array([owner.get(int(k), 0) for k in rid], dtype=np.int8)
    for name in ["TH", "SSp", "MOs", "STR"]:
        get(name, a.label_mask(name), 2)
    np.savez_compressed(OUT / "atlas-surfaces.npz", **source)
    p = {}
    for loc in ["CP", "MOp", "TH"]:
        seed, r = a.seed(loc, HS[loc])
        x = round(r["input_ccf_ap_mm"] * 10)
        par = a.label_mask(loc)
        p[loc + "_ids"] = vol[x].astype(np.int32)
        p[loc + "_par"] = par[x]
        p[loc + "_weight"] = seed[x] / seed[x].max()
        p[loc + "_coordinate"] = np.array([r["input_ccf_ml_mm"], r["input_ccf_dv_mm"], x * 0.1])
        p[loc + "_ap"] = x
    np.savez_compressed(OUT / "lesion-sections.npz", **p)


def mri():
    from human_mri import preferred_examples
    import json

    IDS = ["UPENN-GBM-00185_11", "UPENN-GBM-00531_11"]
    labels = (DATA / "dk68-label.txt").read_text().splitlines()
    norm = [v.strip().replace("hemi-", "").replace("_lab-", "_") for v in labels if v.strip()]
    I, J = [norm.index(k) for k in ["R_precentral", "R_superiorfrontal"]]
    trans = np.array(
        json.loads((ROOT / "human/sri-to-mni.json").read_text())["affine"]["sri_RAS_to_mni_RAS"]
    )
    xx = np.arange(-78, 79)
    yy = np.arange(-106, 86)
    gx, gy = np.meshgrid(xx, yy)
    im = nib.load(DATA / "dk68.nii.gz")
    examples = preferred_examples(IDS)
    rec = {}
    stacks = {}
    for z in [15, 25, 35]:
        world = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z), np.ones(gx.size)])

        def cut(image, affine):
            xyz = (np.linalg.inv(affine) @ world)[:3]
            return map_coordinates(
                np.asanyarray(image.dataobj), xyz, order=0, mode="constant", cval=0
            ).reshape(gx.shape)

        lab = cut(im, im.affine)
        stacks["atlas_" + str(z)] = lab.astype(np.int16)
        stacks["envelope_" + str(z)] = binary_fill_holes(binary_closing(lab > 0, iterations=4))
        for k, p in examples.items():
            m = nib.load(p)
            stacks[k + "_" + str(z)] = cut(m, trans @ m.affine) > 0
            rec[k] = {"mask": p.name, "sha256": digest(p)}
    np.savez_compressed(OUT / "human-sections.npz", xx=xx, yy=yy, I=I + 1, J=J + 1, **stacks)
    json_out(
        OUT / "geometry-source.json",
        dict(
            atlas100=digest(DATA / "annotation-100.nrrd"),
            human_atlas=digest(DATA / "dk68.nii.gz"),
            affine=digest(ROOT / "human/sri-to-mni.json"),
            masks=rec,
        ),
    )


if __name__ == "__main__":
    mesh(Atlas())
    mri()
