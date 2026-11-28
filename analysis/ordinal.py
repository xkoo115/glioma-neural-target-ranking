"""Learn a proximity-anchored ordinal correction from source ordering and source reversals."""

from itertools import combinations
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from resolution import *
from evaluate import describe

MOD = ROOT / "model"
OUT = ROOT / "ordinal"
OLD = TRACING
COL = ["q_distance", "q_contact", "q_mass", "q_enrichment"]


def mid(v):
    return (
        (rankdata(v, method="average") - 1) / (len(v) - 1) if len(v) > 1 else np.ones(len(v)) * 0.5
    )


class Ordinal:
    def __init__(self):
        self.atlas = Atlas()
        self.weights = json.loads((MOD / "frozen-model.json").read_text())["weights"]
        self.base = np.array(self.weights["broad coordinate"])
        self.atom = pd.read_csv(MOD / "atoms.csv")
        a = self.atom[self.atom.case_key.isin(self.atlas.sources)].copy()
        a["base_mass"] = a[COLUMNS].to_numpy() @ self.base
        means = a.groupby(["side", "atom"]).base_mass.mean()
        self.prior = np.array(
            [means.get((side, n), 0.0) for side in ["ipsi", "contra"] for n in self.atlas.sources]
        )
        assert np.isclose(self.prior.sum(), 1)

    def features(self, df):
        f = df.copy()
        f["base_mass"] = f[COLUMNS].to_numpy() @ self.base
        pri = []
        for r in f.itertuples():
            reg = getattr(r, "parcel", r.candidate)
            side = getattr(r, "side", "both")
            pri.append(self.prior[self.atlas.membership(reg, side)].sum())
        f["reference_mass"] = pri
        f["enrichment"] = np.log((f.base_mass + 1e-15) / (f.reference_mass + 1e-15))
        for k, v in zip(COL, ["nearest", "contact", "base_mass", "enrichment"]):
            f[k] = mid(f[v])
        return f


def prep(f, t, g):
    d = f.merge(t[["candidate", "measured"]], on="candidate", validate="one_to_one")
    pairs = {}
    for a, b in combinations(sorted(d.to_dict("records"), key=lambda a: a["candidate"]), 2):
        if g.overlapping(a["candidate"], b["candidate"]):
            continue
        pairs[a["candidate"], b["candidate"]] = (
            np.array([a[k] - b[k] for k in COL]),
            a["measured"] - b["measured"],
        )
    return pairs


def train(items, indices):
    # items: (study, donor, place, host, pair map, measurement resolution).
    subset = [it for it in items if (it[0] != "Hsieh" or it[2] in indices)]
    studies = sorted(set(t[0] for t in subset))
    labels = []
    weights = []
    yield_data = []
    for st in studies:
        data = [t for t in subset if t[0] == st]
        donors = sorted(set(t[1] for t in data))
        for don in donors:
            ds = [t for t in data if t[1] == don]
            places = sorted(set(t[2] for t in ds))
            byplace = {}
            for loc in places:
                hosts = [t for t in ds if t[2] == loc]
                byplace[loc] = {}
                for _, _, _, _, pairs, lim in hosts:
                    good = [u * np.sign(y) for u, y in pairs.values() if abs(y) > lim + 1e-12]
                    if good:
                        labs = np.stack(good)
                        labels.append(labs)
                        weights.append(
                            np.full(
                                len(labs),
                                1.0
                                / (
                                    len(studies)
                                    * len(donors)
                                    * len(places)
                                    * len(hosts)
                                    * len(labs)
                                ),
                            )
                        )
                    for name, (u, y) in pairs.items():
                        byplace[loc].setdefault(name, []).append((u, y))
            # Give this diversity objective a separate total budget per study that has reversals.
            for loc, pm in byplace.items():
                for name, values in list(pm.items()):
                    pm[name] = (values[0][0], np.mean([v[1] for v in values]))
            # store for second pass below
            yield_data.append((st, don, byplace, ds[0][-1]))
    obs = np.concatenate(labels)
    ww = np.concatenate(weights)
    ww = ww / ww.sum()
    diffs = []
    dw = []
    bags = []
    for st, don, mp, lim in yield_data:
        for l1, l2 in combinations(sorted(mp), 2):
            arr = []
            for k in sorted(mp[l1].keys() & mp[l2].keys()):
                a, y = mp[l1][k]
                b, z = mp[l2][k]
                if y * z < 0 and min(abs(y), abs(z)) > lim + 1e-12:
                    arr.append((a - b) * np.sign(y))
            if arr:
                bags.append((st, don, l1, l2, np.array(arr)))
    if bags:
        sts = set(x[0] for x in bags)
        for st, don, l1, l2, arr in bags:
            nd = len(set(x[1] for x in bags if x[0] == st))
            ng = sum(x[0] == st and x[1] == don for x in bags)
            diffs.append(arr)
            dw.append(np.full(len(arr), 1 / (len(sts) * nd * ng * len(arr))))
        obs = np.r_[obs, np.concatenate(diffs)]
        ww = np.r_[ww, np.concatenate(dw)] * 0.5
    prior = np.array([1.0, 0, 0, 0])
    assert np.isclose(ww.sum(), 1)

    def loss(w):
        z = 4 * obs @ w
        d = w - prior
        return ww @ np.logaddexp(0.0, -z) + 0.4 * (d @ d), -4 * (obs.T @ (ww * expit(-z))) + 0.8 * d

    opt = minimize(
        loss,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * 4,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))],
        options={"ftol": 1e-13, "maxiter": 300},
    )
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x, int(len(obs)), sum(len(v) for v in diffs)


def fit_items(model, allf):
    raw = pd.read_csv(OLD / "sun-author-counts.csv")
    h = pd.read_csv(OLD / "hsieh-source-table.csv")
    items = []
    cache = {}
    for (st, loc), f in allf[allf["mode"] == "coord"].groupby(["study", "placement"]):
        desc = model.features(f)
        cache[st, loc] = desc
        if st == "Sun":
            for host, t in raw[raw.placement == loc].groupby("host"):
                vals = t.set_index("candidate").Proportion.reindex(COMP, fill_value=0)
                tr = pd.DataFrame(dict(candidate=COMP, measured=vals.to_numpy()))
                items.append(
                    (st, str(t.donor.iloc[0]), loc, host, prep(desc, tr, model.atlas.g), 0.0)
                )
        else:
            items.append(
                (st, "LN229", loc, loc, prep(desc, h[h.placement == loc], model.atlas.g), 0.002)
            )
    return items, cache, h


def main():
    OUT.mkdir(exist_ok=True)
    o = Ordinal()
    ft = pd.read_csv(MOD / "all-development-features.csv")
    items, cache, h = fit_items(o, ft)
    opts = {}
    wrows = []
    for k in [0, 1, 2, 3]:
        for held in combinations(sorted(HS), k):
            key = "/".join(held) or "full"
            v, n, m = train(items, [l for l in HS if l not in held])
            opts[key] = v
            wrows.append(
                dict(held=key, training_ordinal_rows=n, reversal_rows=m, **dict(zip(COL, v)))
            )
    csv_out(OUT / "weights.csv", wrows)
    sums = []
    switches = []
    ind = []
    for loc in HS:
        f = cache["Hsieh", loc].copy()
        f["ordinal"] = f[COL].to_numpy() @ opts[loc]
        ind.extend(f.assign(fold=loc).to_dict("records"))
        sums.append(
            dict(
                placement=loc, **describe(f, "ordinal", h[h.placement == loc], o.atlas.g, 0.002)[0]
            )
        )
    for a, b in combinations(sorted(HS), 2):
        key = "/".join([a, b])
        parts = []
        for loc in [a, b]:
            f = cache["Hsieh", loc].copy()
            f["ordinal"] = f[COL].to_numpy() @ opts[key]
            _, pair = describe(f, "ordinal", h[h.placement == loc], o.atlas.g, 0.002)
            parts.append({(v["A"], v["B"]): v for v in pair})
        for k in sorted(parts[0].keys() & parts[1].keys()):
            x, y = parts[0][k], parts[1][k]
            if x["obs"] * y["obs"] >= 0:
                continue
            switches.append(
                dict(
                    held=key,
                    A=k[0],
                    B=k[1],
                    obs1=x["obs"],
                    obs2=y["obs"],
                    pred1=x["pred"],
                    pred2=y["pred"],
                    strict=x["robust"] and y["robust"],
                    both_correct=x["obs"] == x["pred"] and y["obs"] == y["pred"],
                )
            )
    csv_out(OUT / "held-locations.csv", sums)
    csv_out(OUT / "held-switches.csv", switches)
    csv_out(OUT / "fine-score-features.csv", ind)
    # The deposited atoms determine new menus without estimating new parameters.
    registry = pd.read_csv(MOD / "registry-lesions.csv").set_index("case_key")
    exports = []
    features = []
    for key, z in o.atom.groupby("case_key", sort=False):
        n = 2 * o.atlas.n
        mat = np.zeros((n, 5))
        rr = np.zeros(n)
        ix = np.array(
            [
                o.atlas.g.index[a] + (o.atlas.n if s == "contra" else 0)
                for a, s in zip(z.atom, z.side)
            ]
        )
        mat[ix] = z[COLUMNS].to_numpy()
        rr[ix] = z.per_volume_one_step
        loc = z.lesion.iloc[0]
        r = registry.loc[key]
        cs = []
        for name, reg, side in [(v, v, "both") for v in NUCLEI] + [
            ("local_ipsi", loc, "ipsi"),
            ("local_contra", loc, "contra"),
        ]:
            k = o.atlas.candidate((mat, rr), r, reg, side)
            if k:
                cs.append(dict(candidate=name, parcel=reg, side=side, **k))
        f = o.features(pd.DataFrame(cs))
        f["ordinal"] = f[COL].to_numpy() @ opts["full"]
        features.extend(f.assign(case_key=key, lesion=loc).to_dict("records"))
        for ac in ["inhibit", "activate"]:
            for method in ["ordinal", "nearest"]:
                order = policy_order(f, method, ac)
                for i, (_, row) in enumerate(order.iterrows(), 1):
                    exports.append(
                        dict(
                            case_key=key,
                            lesion=loc,
                            method=method,
                            action=ac,
                            candidate=row.candidate,
                            rank=i,
                            score=row[method],
                        )
                    )
    csv_out(OUT / "registry-menu-features.csv", features)
    csv_out(OUT / "locked-calls.csv", exports)
    files = [
        Path(__file__),
        ROOT / "verification/model-freeze.json",
        OUT / "weights.csv",
        OUT / "locked-calls.csv",
        OUT / "registry-menu-features.csv",
    ]
    record_inputs(
        ROOT / "verification/second-freeze.json",
        files,
        "Amended ordinal replay; no therapeutic endpoint entered fitting",
    )
    print(pd.DataFrame(wrows).round(3).to_string(index=False))
    print(
        pd.DataFrame(sums)[["placement", "pick", "winner_rank", "pair_accuracy"]].to_string(
            index=False
        )
    )
    s = pd.DataFrame(switches).query("strict")
    print("strict", s.both_correct.sum(), len(s))


if __name__ == "__main__":
    main()
