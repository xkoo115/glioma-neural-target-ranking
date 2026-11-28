"""Voxel-to-region lesion representation and a count-conserving source distribution."""

from pathlib import Path
import gzip, hashlib, json, sys
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from paths import DATA, WORK as ROOT, TRACING, CODE, PACKAGE, record_inputs

from connectome import Connectome

COLUMNS = ["volume", "contact", "afferent", "two_step", "reverse"]
COMP = "CTXsp HY Isocortex MB OLF PAL RHP TH STR HIP".split()
NUCLEI = "MS NDB SI PPN LDT DR CS LC VTA SNc".split()
GRID = "ACA MOp MOs SSp RSP VISp CP CA1 TH PG P MOB PIR Isocortex".split()
# Coordinates below are read from the two sources' pretreatment implantation descriptions.
SUN = {
    "MOp": (1.2, 1.5, [1.5]),
    "SSp": (-0.9, 3.0, [1.5]),
    "RSP": (-2.3, 0.4, [1.7]),
    "DG": (-2.0, 1.6, [1.8, 2.6]),
}
HS = {"CP": (0.3, 2.0, [3.5]), "TH": (-1.8, 1.5, [3.8]), "MOp": (1.0, 1.2, [1.6])}


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_out(p, v):
    Path(p).write_text(
        json.dumps(v, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    )


def csv_out(p, t):
    pd.DataFrame(t).to_csv(p, index=False, float_format="%.13g")


class Atlas:
    def __init__(self):
        self.g = Connectome()
        g = self.g
        self.n = g.n
        self.sources = g.labels
        raw = (DATA / "annotation-100.nrrd").read_bytes().split(b"\n\n", 1)[1]
        self.vol = np.frombuffer(gzip.decompress(raw), dtype="<u4").reshape(
            (132, 80, 114), order="F"
        )
        lookup = np.full(int(self.vol.max()) + 1, -1, dtype=int)
        gray = np.zeros(len(lookup), bool)
        self.valid_labels = {}
        for name, v in g.nodes.items():
            i = v["id"]
            if i >= len(lookup):
                continue
            path = g.paths.get(name, []) + [name]
            gray[i] = "grey" in path
            match = [g.index[x] for x in path if x in g.index]
            assert len(match) <= 1
            if match:
                lookup[i] = match[0]
        self.gray = gray[self.vol]
        self.atom = lookup[self.vol]
        # Right-sided implant convention. W is arranged ipsilateral block then mirrored block.
        self.ips = np.broadcast_to(np.arange(114)[None, None, :] >= 57, self.vol.shape)
        self.atom = np.where(self.atom < 0, -1, self.atom + self.n * (~self.ips))
        self.hit = self.atom >= 0
        self.atom_flat = self.atom[self.hit]
        self.volumes = np.bincount(self.atom_flat, minlength=2 * self.n) * 0.001
        self.active = self.volumes > 0
        self.xyz = np.ogrid[:132, :80, :114]
        self.centres = np.full((2 * self.n, 3), np.nan)
        for k, axis in enumerate(self.xyz):
            v = np.broadcast_to(axis, self.vol.shape)[self.hit] * 0.1
            self.centres[self.active, k] = np.bincount(
                self.atom_flat, weights=v, minlength=2 * self.n
            )[self.active] / (self.volumes[self.active] * 1000)
        self.P = g.P.copy()
        self.P[~self.active, :] = 0
        self.P[:, ~self.active] = 0
        s = self.P.sum(1, keepdims=True)
        self.P = np.divide(self.P, s, out=np.zeros_like(self.P), where=s > 0)
        self.P2 = self.P @ self.P
        self.members = {k: np.array(g.indices(k), int) for k in g.nodes}

    @lru_cache(maxsize=100)
    def label_mask(self, parcel):
        if parcel not in self.g.nodes:
            raise ValueError("Unknown source atlas parcel " + parcel)
        ids = [
            v["id"]
            for k, v in self.g.nodes.items()
            if k == parcel or parcel in self.g.paths.get(k, [])
        ]
        return np.isin(self.vol, ids) & self.ips

    def membership(self, parcel, side="both"):
        ids = self.members.get(parcel, np.empty(0, int))
        if side == "both":
            ids = np.r_[ids, ids + self.n]
        elif side == "contra":
            ids = ids + self.n
        elif side != "ipsi":
            raise ValueError(side)
        return ids[self.active[ids]]

    def xyz_point(self, ap, ml, depth, surface):
        x = 5.4 - ap
        z = 5.739 + abs(ml)
        iv = np.rint([x * 10, z * 10]).astype(int)
        if iv[0] not in range(132) or iv[1] not in range(114):
            raise ValueError("Point outside CCF")
        ys = np.flatnonzero(self.gray[iv[0], :, iv[1]])
        baseline = 0.1 * ys[0] if surface and len(ys) else 0.332
        return np.array([x, baseline + depth, z])

    def seed(self, name, coord=None, reference="bregma", width=0.5):
        tissue = self.label_mask(name)
        mapped = tissue & self.hit
        if not mapped.any():
            return None, None
        rc = {
            "lesion": name,
            "coordinate_supplied": bool(coord),
            "depth_reference": reference,
            "width_mm": width,
            "fallback": False,
        }
        if coord:
            ap, ml, depths = coord
            pts = [self.xyz_point(ap, ml, d, reference == "surface") for d in depths]
            kernels = []
            for point in pts:
                sq = sum((0.1 * axis - v) ** 2 for axis, v in zip(self.xyz, point))
                w = np.where(sq <= (3 * width) ** 2, np.exp(-0.5 * sq / width**2), 0.0)
                kernels.append(w / w.sum())
            un = np.mean(kernels, axis=0)
            over = float(un[tissue].sum())
            cov = float(un[mapped].sum())
            num = int(np.sum((un > 0) & mapped))
            rc.update(
                overlap_named=over,
                mapped_mass=cov,
                mapped_voxels=num,
                input_ccf_ap_mm=float(np.mean(pts, axis=0)[0]),
                input_ccf_dv_mm=float(np.mean(pts, axis=0)[1]),
                input_ccf_ml_mm=float(np.mean(pts, axis=0)[2]),
            )
            if cov < 0.05 or num < 5:
                seed = mapped.astype(float)
                rc["fallback"] = True
            else:
                seed = un * mapped
        else:
            seed = mapped.astype(float)
            rc.update(
                overlap_named=1.0,
                mapped_mass=float(mapped.sum() / tissue.sum()),
                mapped_voxels=int(mapped.sum()),
            )
        seed /= seed.sum()
        centre = np.array([np.sum(seed * axis * 0.1) for axis in self.xyz])
        rc.update(zip(["ap_mm", "dv_mm", "ml_mm"], centre.tolist()))
        return seed, rc

    def channels(self, name, coord=None, reference="bregma", width=0.5):
        seed, rec = self.seed(name, coord, reference, width)
        if seed is None:
            return None, None
        g = self.g
        n = 2 * self.n
        q = np.bincount(self.atom_flat, weights=seed[self.hit], minlength=n)
        norm_q = np.divide(q, self.volumes, out=np.zeros(n), where=self.active)
        smooth = gaussian_filter(seed, 7.5, mode="constant", truncate=3.0)
        local = np.bincount(self.atom_flat, weights=smooth[self.hit], minlength=n)
        raw = self.P @ norm_q
        allmass = np.column_stack(
            [
                self.volumes,
                local,
                self.volumes * raw,
                self.volumes * (self.P2 @ norm_q),
                self.P.T @ q,
            ]
        )
        denom = allmass.sum(0)
        assert np.all(denom > 0)
        mat = allmass / denom
        assert np.allclose(mat.sum(0), 1) and (mat >= 0).all()
        return (mat, raw), rec

    def candidate(self, ch, rec, candidate, side="both"):
        ids = self.membership(candidate, side)
        if not len(ids):
            return None
        mat, raw = ch
        m = mat[ids].sum(0)
        v = self.volumes[ids]
        mean = np.array([rec[k] for k in ["ap_mm", "dv_mm", "ml_mm"]])
        distances = []
        for w in (ids[ids < self.n], ids[ids >= self.n]):
            if len(w):
                distances.append(
                    np.linalg.norm(
                        np.average(self.centres[w], axis=0, weights=self.volumes[w]) - mean
                    )
                )
        direct = float(np.average(raw[ids], weights=v))
        return {
            **dict(zip(COLUMNS, m)),
            "one_step": direct,
            "nearest": -float(np.mean(distances)),
            "local_first": float(side != "contra" and self.g.overlapping(candidate, rec["lesion"])),
            "atoms": len(ids),
        }


def fit_mixture(groups):
    # In each conditional observation, num/den is a predicted class share. Classes may be coarse sets or fine pairs.
    rows = []
    studies = sorted(set(g[0] for g in groups))
    for study in studies:
        ss = [g for g in groups if g[0] == study]
        sumw = sum(k[1] for k in ss)
        for _, weight, m, y in ss:
            y = np.asarray(y, float)
            y = y / y.sum()
            den = m.sum(0)
            for i in np.flatnonzero(y):
                rows.append((weight / sumw / len(studies) * y[i], m[i], den))
    w = np.array([z[0] for z in rows])
    x = np.stack([z[1] for z in rows])
    y = np.stack([z[2] for z in rows])
    assert np.isclose(w.sum(), 1.0)

    def obj(coef):
        a = np.maximum(x @ coef, 1e-280)
        b = np.maximum(y @ coef, 1e-280)
        diff = coef - 0.2
        # SLSQP may approach a face. Tiny lower bounds retain finite gradients.
        return -w @ (np.log(a) - np.log(b)) + 0.02 * (diff @ diff), -(
            x.T @ (w / a) - y.T @ (w / b)
        ) + 0.04 * diff

    opt = minimize(
        obj,
        np.full(5, 0.2),
        jac=True,
        method="SLSQP",
        bounds=[(1e-7, 1.0)] * 5,
        constraints=[dict(type="eq", fun=lambda b: b.sum() - 1, jac=lambda b: np.ones_like(b))],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x / opt.x.sum()


def rows_for(atlas, study, loc, menu, mode="coord"):
    coords = (SUN if study == "Sun" else HS if study == "Hsieh" else {}).get(loc)
    w = {"narrow": 0.25, "wide": 0.8}.get(mode, 0.5)
    ref = "surface" if study == "Sun" or mode == "surface" else "bregma"
    ch, r = atlas.channels(loc, coords if mode != "parcel" else None, ref, w)
    records = []
    for src in menu:
        d = atlas.candidate(ch, r, src)
        if d is not None:
            records.append(dict(study=study, placement=loc, candidate=src, **d))
    return pd.DataFrame(records), dict(study=study, mode=mode, **r)


def groups_sun(feats, raw, bindings):
    out = []
    for host, g in raw.groupby("host"):
        d = g.donor.iloc[0]
        loc = g.placement.iloc[0]
        f = feats[feats.placement == loc].set_index("candidate").loc[COMP]
        n = bindings[(bindings.donor == d) & (bindings.placement == loc)].shape[0]
        w = 1.0 / (bindings[bindings.donor == d].placement.nunique() * n)
        yy = g.set_index("candidate").cells.reindex(COMP, fill_value=0).to_numpy()
        assert int(yy.sum()) == int(bindings.loc[bindings.host == host, "total"].item())
        out.append(("Sun", w, f[COLUMNS].to_numpy(), yy))
    return out


def groups_fine(atlas, feats, measures, locations):
    out = []
    for loc in locations:
        f = feats[feats.placement == loc].set_index("candidate")
        a = measures[measures.placement == loc].set_index("candidate")
        pairs = []
        for s, t in __import__("itertools").combinations(f.index, 2):
            if atlas.g.overlapping(s, t):
                continue
            y = a.loc[[s, t], "measured"].to_numpy()
            if y.sum() > 0:
                pairs.append((f.loc[[s, t], COLUMNS].to_numpy(), y))
        for m, y in pairs:
            out.append(("Hsieh", 1.0 / len(pairs), m, y))
    return out


def policy_order(df, method, action="inhibit"):
    cols = [method] + [x for x in ["contact", "one_step"] if x != method] + ["candidate"]
    asc = [action == "activate"] * (len(cols) - 1) + [True]
    # Local-first gives priority to the local match for the stronger-driver choice, then to direct flow.
    if method == "local_first":
        cols = ["local_first", "one_step", "contact", "candidate"]
        asc = [action == "activate"] * 3 + [True]
    return df.sort_values(cols, ascending=asc, kind="stable")
