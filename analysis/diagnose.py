"""Exact counterfactual score decomposition of the historical three-study-location misses."""

from pathlib import Path
import json, itertools
import numpy as np
import pandas as pd
from resolution import ROOT, TRACING, Atlas

OUT = ROOT / "diagnosis"
D = TRACING


def main():
    OUT.mkdir(exist_ok=True)
    j = json.loads((D / "sun-full-model.json").read_text())
    features = j["features"]
    m = j["model"]
    a = pd.read_csv(D / "hsieh-nominations.csv")
    raw = pd.read_csv(D / "sun-author-counts.csv")
    tr = pd.read_csv(D / "sun-native-graph-features.csv").merge(
        raw[["placement", "candidate"]].drop_duplicates(), on=["candidate", "placement"]
    )
    lo = tr[features].min()
    hi = tr[features].max()
    rows = []
    summ = []
    coverage = []
    for loc, x in a.groupby("placement"):
        x = x.copy()
        x["old_rank"] = x.learned.rank(ascending=False, method="min").astype(int)
        x["empirical_rank"] = x.measured.rank(ascending=False, method="min").astype(int)
        x["nearest_rank"] = x.nearest.rank(ascending=False, method="min").astype(int)
        best = x.sort_values("measured", ascending=False).iloc[0]
        picked = x.sort_values("learned", ascending=False).iloc[0]
        mb = picked[features].to_numpy(float)
        tb = best[features].to_numpy(float)
        contrib = (mb - tb) / np.array(m["scale"]) * np.array(m["coef"])
        assert abs(sum(contrib) - (picked.learned - best.learned)) < 1e-8
        for f, c in zip(features, contrib):
            rows.append(
                dict(
                    placement=loc,
                    feature=f,
                    selected=picked.candidate,
                    truth=best.candidate,
                    selected_value=picked[f],
                    winner_value=best[f],
                    signed_gap_contribution=c,
                    training_min=lo[f],
                    training_max=hi[f],
                    selected_outside_broad_range=not lo[f] <= picked[f] <= hi[f],
                    measured_winner_outside_range=not lo[f] <= best[f] <= hi[f],
                )
            )
        for r in x.itertuples():
            vals = np.array([getattr(r, k) for k in features])
            outside = (vals < lo.values - 1e-10) | (vals > hi.values + 1e-10)
            coverage.append(
                dict(
                    placement=loc,
                    candidate=r.candidate,
                    measured=r.measured,
                    empirical_rank=r.empirical_rank,
                    learned_rank=r.old_rank,
                    nearest_rank=r.nearest_rank,
                    n_outside_features=int(outside.sum()),
                    outside_features="|".join(np.array(features)[outside]),
                )
            )
        second = x.sort_values("measured", ascending=False).iloc[1]
        summ.append(
            dict(
                placement=loc,
                AI=picked.candidate,
                measured=best.candidate,
                measured_winner_rank=int(best.old_rank),
                nearest_rank_of_truth=int(best.nearest_rank),
                selected_measured_rank=int(picked.empirical_rank),
                measured_best=best.measured,
                measured_selected=picked.measured,
                measured_second=second.candidate,
                retrospective_score_gap=float(sum(contrib)),
                empirical_margin=best.measured - second.measured,
                top_robust_to_bounds=best.low > x[x.candidate != best.candidate].high.max(),
                biggest_gap_channel=features[int(np.argmax(contrib))],
                largest_contribution=float(max(contrib)),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "exact-feature-contributions.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "three-misses.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "out-of-training-support.csv", index=False)
    sw = pd.read_csv(D / "hsieh-switches.csv").query("stringent").copy()
    sw["pattern"] = np.select(
        [sw.both_correct, sw.pred1 * sw.pred2 == 0, sw.pred1 == sw.pred2],
        ["both correct", "tie", "no predicted switch"],
        default="switch in wrong direction",
    )
    sw.to_csv(OUT / "all-17-switch-decisions.csv", index=False)
    tab = sw.groupby(["method", "pattern"]).size().unstack(fill_value=0)
    tab.to_csv(OUT / "switch-error-types.csv")
    print(pd.DataFrame(summ).to_string(index=False))
    print(tab)


if __name__ == "__main__":
    main()
