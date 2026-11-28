"""Paired patient-level evaluation of numerical predictions for Extended Data Fig. 5."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from rank_profile import order_credit


def patient_interval(differences):
    v = np.asarray(differences, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return (np.nan, np.nan)
    rng = np.random.default_rng(271126)
    return tuple(np.quantile(rng.choice(v, (20000, len(v))).mean(axis=1), [0.025, 0.975]))


def gains(tumour_pairs, stimulus_pairs):
    """Columns A, B and receiver identify choices; raw outcomes and scores stay in local tables."""
    tumour = pd.read_csv(tumour_pairs)
    stim = pd.read_csv(stimulus_pairs)
    out = []

    def estimate(name, table, truth, channels, within):
        table = table.copy()
        for m in channels:
            table[m] = order_credit(table[m].to_numpy(), truth)
        per = table.groupby(["subject", within])[channels].mean().groupby("subject").mean()
        d = per[channels[0]] - per[channels[1]]
        lo, hi = patient_interval(d)
        out.append(
            dict(
                group=name,
                method=channels[0],
                comparator=channels[1],
                patients=len(d),
                delta=d.mean(),
                low=lo,
                high=hi,
            )
        )

    for group, df in tumour.groupby("group"):
        estimate(group, df, df.truth.to_numpy(), ["simple_blend", "early"], "h")
    stim = stim[~stim.receiver.str.endswith("_precentral")]
    estimate("stimulation", stim, (stim.yA - stim.yB).to_numpy(), ["mixture", "early"], "receiver")
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tumour_pairs", type=Path)
    ap.add_argument("stimulus_pairs", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    gains(a.tumour_pairs, a.stimulus_pairs).to_csv(a.output, index=False)
