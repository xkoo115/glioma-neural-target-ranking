"""Issue calls on declared baseline packets; score and hash without receiving outcome columns."""

from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from resolution import *
from ordinal import Ordinal, COL

OUT = ROOT / "challenge"
MOD = ROOT / "model"


def main():
    OUT.mkdir(exist_ok=True)
    p = PACKAGE / "config/site-menus.json"
    cases = json.loads(p.read_text())
    o = Ordinal()
    atlas = o.atlas
    mass = np.array(o.weights["combined deployment"])
    weights = (
        pd.read_csv(ROOT / "ordinal/weights.csv").set_index("held").loc["full", COL].to_numpy(float)
    )
    ready = []
    cov = []
    for c in cases:
        loc = c["lesion"]
        action = c["action"]
        ch, rc = atlas.channels(loc)
        options = (
            c["menu"]
            if c["menu"] != "original"
            else (
                [(v, v, "both") for v in NUCLEI]
                + [("local_ipsi", loc, "ipsi"), ("local_contra", loc, "contra")]
            )
        )
        f = []
        for name, reg, side in options:
            v = atlas.candidate(ch, rc, reg, side)
            cov.append(
                dict(
                    case=c["id"], candidate=name, parcel=reg, hemisphere=side, covered=v is not None
                )
            )
            if v:
                f.append(dict(candidate=name, parcel=reg, side=side, **v))
        if len(f) < 2:
            continue
        f = o.features(pd.DataFrame(f))
        f["mixture"] = f[COLUMNS].to_numpy() @ mass
        f["ordinal"] = f[COL].to_numpy() @ weights
        for label, method, ac in [
            ("mass", "mixture", action),
            ("amended", "ordinal", action),
            ("nearest_site", "nearest", "inhibit"),
            ("direct_driver", "one_step", action),
            ("local_contact", "contact", "inhibit"),
            ("distance_driver", "nearest", action),
        ]:
            ordered = policy_order(f, method, ac)
            for i, r in enumerate(ordered.to_dict("records"), 1):
                ready.append(
                    dict(
                        case=c["id"],
                        lesion=loc,
                        choice_space="frozen broad" if c["menu"] == "original" else "study pair",
                        action=action,
                        policy=label,
                        rank=i,
                        candidate=r["candidate"],
                        score=r[method],
                        mass=r["mixture"],
                        ordinal=r["ordinal"],
                        distance_mm=-r["nearest"],
                        population=c["population"],
                    )
                )
    csv_out(OUT / "calls-before-outcome-join.csv", ready)
    csv_out(OUT / "case-coverage.csv", cov)
    fs = [
        p,
        Path(__file__),
        ROOT / "verification/model-freeze.json",
        ROOT / "verification/second-freeze.json",
        OUT / "calls-before-outcome-join.csv",
        OUT / "case-coverage.csv",
    ]
    record_inputs(OUT / "case-menu-lock.json", fs, "Study menus scored before joining outcomes")
    d = pd.DataFrame(ready)
    print(d[d["rank"] == 1].pivot(index="case", columns="policy", values="candidate").to_string())


if __name__ == "__main__":
    main()
