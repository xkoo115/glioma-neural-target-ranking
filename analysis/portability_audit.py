"""How much does a locked model add to anatomy over all native lesion parcels?"""

from pathlib import Path
import pandas as pd
import numpy as np
from paths import WORK as ROOT

OUT = ROOT / "results"


def save(n, x):
    pd.DataFrame(x).to_csv(OUT / n, index=False, float_format="%.12g")


def main():
    q = pd.read_csv(ROOT / "ordinal/registry-menu-features.csv")
    reg = pd.read_csv(ROOT / "model/registry-lesions.csv")
    valid = set(pd.read_csv(ROOT / "model/atoms.csv", usecols=["atom"]).atom.unique())
    assert len(valid) == 211
    data = q[q.case_key.isin(valid)]
    thresholds = []
    rows = []
    for loc, t in data.groupby("case_key"):
        for action in ["inhibit", "activate"]:
            ranks = {}
            for met, value, desc in [
                ("amended", "ordinal", action == "inhibit"),
                ("distance_driver", "nearest", action == "inhibit"),
                ("nearest_site", "nearest", True),
                ("direct_driver", "one_step", action == "inhibit"),
            ]:
                ranks[met] = list(
                    t.sort_values(
                        [value, "contact", "candidate"],
                        ascending=[not desc, not desc, True],
                        kind="stable",
                    ).candidate
                )
            ar = ranks["amended"]
            rows.append(
                dict(
                    lesion=loc,
                    action=action,
                    ai=ar[0],
                    nearest=ranks["nearest_site"][0],
                    distance_driver=ranks["distance_driver"][0],
                    direct_driver=ranks["direct_driver"][0],
                    top3_overlap_literal=len(set(ar[:3]) & set(ranks["nearest_site"][:3])),
                    top3_overlap_driver=len(set(ar[:3]) & set(ranks["distance_driver"][:3])),
                )
            )
    df = pd.DataFrame(rows)
    save("all-native-parcel-choices.csv", df)
    for ac, t in df.groupby("action"):
        for k in ["nearest", "distance_driver", "direct_driver"]:
            thresholds.append(
                dict(
                    action=ac,
                    comparator=k,
                    n=len(t),
                    first_agree=sum(t.ai == t[k]),
                    first_disagree=sum(t.ai != t[k]),
                    unique_ai_first=t.ai.nunique(),
                    local_ipsi=sum(t.ai == "local_ipsi"),
                    local_contra=sum(t.ai == "local_contra"),
                )
            )
    save("all-parcel-agreement.csv", thresholds)
    old = (
        pd.read_csv(ROOT / "diagnosis/all-17-switch-decisions.csv")
        .query("method=='learned'")
        .rename(
            columns={
                "first": "place1",
                "second": "place2",
                "observed1": "obs1",
                "observed2": "obs2",
            }
        )
    )
    old["held"] = old.place1 + "/" + old.place2
    x = pd.read_csv(OUT / "jointly-held-switches.csv")
    x = x[(x.variant == "combined held pair") & x.strict].copy()
    x["held"] = x.place1 + "/" + x.place2
    amended = pd.read_csv(ROOT / "ordinal/held-switches.csv").query("strict")
    keep = ["held", "A", "B", "obs1", "obs2"]
    grid = None
    for name, t in [
        ("old", old),
        ("mass", x[x.method == "mixture"]),
        ("amended", amended),
        ("nearest", x[x.method == "nearest"]),
        ("contact", x[x.method == "contact"]),
        ("direct", x[x.method == "one_step"]),
    ]:
        t = t.copy()
        # Older study orders can be reversed relative to sorted pair. Preserve measured signs.
        flip = t.held.apply(lambda key: key.split("/") != sorted(key.split("/")))
        t["held"] = t.held.apply(lambda key: "/".join(sorted(key.split("/"))))
        for a, b in [("obs1", "obs2"), ("pred1", "pred2")]:
            t.loc[flip, [a, b]] = t.loc[flip, [b, a]].to_numpy()
        t[name] = np.where(t.both_correct, 1, np.where(t.pred1 * t.pred2 < 0, -1, 0))
        grid = (
            t[keep + [name]]
            if grid is None
            else grid.merge(t[keep + [name]], on=keep, validate="one_to_one")
        )
    assert len(grid) == 17
    save("strict-joint-methods.csv", grid.sort_values(["held", "A", "B"]))
    print(pd.DataFrame(thresholds).to_string(index=False))
    print(grid.groupby(["amended", "nearest"]).size())
    print(grid[["old", "mass", "amended", "nearest"]].apply(pd.Series.value_counts).fillna(0))


if __name__ == "__main__":
    main()
