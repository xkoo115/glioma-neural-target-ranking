"""Inductive features for a lesion and candidate source in a directed, bilateral connectome."""

import gzip
import json
import warnings
from functools import lru_cache
import numpy as np
import pandas as pd
from paths import DATA as S, projection_workbook

FEATURES = [
    "direct",
    "two_step",
    "three_step",
    "reverse",
    "fingerprint",
    "centrality",
    "negative_distance",
    "log_volume",
    "tree_similarity",
    "same_division",
]
NETWORK = FEATURES[:6]
ANATOMY = FEATURES[6:]
OUTGOING = [s for s in FEATURES if s not in {"reverse", "centrality"}]


def walk(node):
    yield node
    for child in node["children"]:
        yield from walk(child)


class Connectome:
    def __init__(self):
        ontology = json.loads((S / "ontology.json").read_text())["msg"][0]
        nodes = list(walk(ontology))
        self.nodes = {n["acronym"]: n for n in nodes}
        self.paths = {}
        for node in nodes:
            for kid in node["children"]:
                self.paths[kid["acronym"]] = self.paths.get(node["acronym"], []) + [node["acronym"]]
        table = projection_workbook(S)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            a, b = [pd.read_excel(table, sheet_name=k, index_col=0) for k in ["W_ipsi", "W_contra"]]
        assert a.shape == b.shape == (213, 213) and list(a.index) == list(a.columns) == list(
            b.index
        ) == list(b.columns)
        self.labels = list(a.index)
        self.index = {v: k for k, v in enumerate(self.labels)}
        self.n = len(self.labels)
        W = np.block([[a.to_numpy(), b.to_numpy()], [b.to_numpy(), a.to_numpy()]]).astype(float)
        assert np.isfinite(W).all() and W.min() >= 0
        self.W = W
        mass = W.sum(1, keepdims=True)
        self.P = np.divide(W, mass, out=np.zeros_like(W), where=mass > 0)
        self.P2 = self.P @ self.P
        pi = np.ones(len(W)) / len(W)
        for _ in range(160):
            v = 0.85 * (pi @ self.P)
            pi = v + (1 - v.sum()) / len(v)
        self.pi = pi
        data = (S / "annotation-100.nrrd").read_bytes().split(b"\n\n", 1)[1]
        volume = np.frombuffer(gzip.decompress(data), dtype="<u4").reshape(
            (132, 80, 114), order="F"
        )
        ids, back = np.unique(volume[:, :, 57:], return_inverse=True)
        back = back.ravel()
        counts = np.bincount(back)
        xyz = np.indices(volume[:, :, 57:].shape).reshape(3, -1).T.astype(float)
        xyz[:, 2] += 57
        sums = np.stack([np.bincount(back, weights=col) for col in xyz.T], axis=1)
        aggregates = {int(i): np.r_[c, vv] for i, c, vv in zip(ids, counts, sums)}
        self.geometry = {}
        for node in reversed(nodes):
            v = aggregates.get(node["id"], np.zeros(4)).copy()
            for ch in node["children"]:
                v += self.geometry[ch["acronym"]]
            self.geometry[node["acronym"]] = v
        self.tracers = {}

    def node_volume(self, name):
        return self.geometry[name][0] * 0.001

    def centre(self, name):
        v = self.geometry[name]
        if v[0] == 0:
            raise ValueError("No centroid: " + name)
        return 0.1 * v[1:] / v[0]

    @lru_cache(maxsize=None)
    def indices(self, name):
        if name in self.index:
            return (self.index[name],)
        if name not in self.nodes:
            return ()
        return tuple(
            self.index[node["acronym"]]
            for node in walk(self.nodes[name])
            if node["acronym"] in self.index
        )

    @lru_cache(maxsize=None)
    def base_row(self, name, side):
        ix = list(self.indices(name))
        if not ix:
            return None
        wt = [self.node_volume(self.labels[i]) for i in ix]
        if sum(wt) == 0:
            return None
        return np.average(
            self.P[np.array(ix) + (self.n if side == "contra" else 0)], axis=0, weights=wt
        )

    def tracer_row(self, name, exp, side):
        if exp not in self.tracers:
            entries = json.loads((S / f"unilateral-{exp}.json").read_text())["msg"]
            values = {
                (e["structure_id"], e["hemisphere_id"]): e["projection_volume"]
                for e in entries
                if not e["is_injection"]
            }
            # The archived ChAT injections are right-sided. Blank unionizes remain unavailable, not assumed zero.
            v = np.array(
                [values.get((self.nodes[k]["id"], h), np.nan) for h in [2, 1] for k in self.labels]
            )
            missing = {self.labels[i % self.n] for i in np.flatnonzero(~np.isfinite(v))}
            if missing != {"SUBd", "SUBv"}:
                raise ValueError(f"Unexpected tracer support: {missing}")
            # Both tracer releases omit the same two old subiculum subdivisions.
            # The distribution is conditional on the common measured 211-area support.
            self.tracers[exp] = np.nan_to_num(v / np.nansum(v))
        v = self.tracers[exp]
        return v if side == "ipsi" else np.r_[v[self.n :], v[: self.n]]

    def division(self, name):
        p = self.paths.get(name, []) + [name]
        for item in [
            "Isocortex",
            "OLF",
            "HPF",
            "CTXsp",
            "STR",
            "PAL",
            "TH",
            "HY",
            "MB",
            "P",
            "MY",
            "CB",
        ]:
            if item in p:
                return item
        return "other"

    @lru_cache(maxsize=None)
    def describe(self, source, dest, side="ipsi", tracer=0):
        target = np.array(self.indices(dest), dtype=int)
        source_ids = np.array(self.indices(source), dtype=int)
        if (
            source not in self.nodes
            or dest not in self.nodes
            or len(target) == 0
            or min(self.node_volume(source), self.node_volume(dest)) <= 0
        ):
            return None
        p = self.tracer_row(source, tracer, side) if tracer else self.base_row(source, side)
        if p is None:
            return None
        dst = self.base_row(dest, "ipsi")
        if dst is None:
            return None
        src_cols = source_ids + (self.n if side == "contra" else 0)
        direct = p[target].sum()
        two = p @ self.P[:, target].sum(axis=1)
        three = p @ self.P2[:, target].sum(axis=1)
        reverse = dst[src_cols].sum() if len(src_cols) else np.nan
        dp = np.linalg.norm(p) * np.linalg.norm(dst)
        cos = (p @ dst) / dp if dp > 0 else 0.0
        x = self.centre(source).copy()
        if side == "contra":
            x[2] = 11.3 - x[2]
        distance = np.linalg.norm(x - self.centre(dest))
        u = self.paths.get(source, []) + [source]
        v = self.paths.get(dest, []) + [dest]
        tree = len(set(u) & set(v)) / len(set(u) | set(v))

        def log_flow(val):
            return np.log1p(1000.0 * val)

        values = [
            log_flow(direct),
            log_flow(two),
            log_flow(three),
            log_flow(reverse),
            cos,
            log_flow(self.pi[src_cols].sum()) if len(src_cols) else np.nan,
            -distance,
            np.log1p(self.node_volume(source)),
            tree,
            float(self.division(source) == self.division(dest)),
        ]
        return dict(zip(FEATURES, values))

    def mix(self, source, parcels, side):
        good = [self.describe(source, k, side) for k in parcels]
        good = [x for x in good if x is not None]
        if not good:
            return None
        return {f: float(np.mean([r[f] for r in good])) for f in FEATURES}

    def overlapping(self, source, dest):
        return (
            source == dest
            or source in self.paths.get(dest, [])
            or dest in self.paths.get(source, [])
        )


if __name__ == "__main__":
    a = Connectome()
    print(a.describe("NDB", "ACA"))
    print(a.describe("LDT", "TH", tracer=267151656))
