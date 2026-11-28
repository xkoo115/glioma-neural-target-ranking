"""Animal-level volumes in an independent long-horizon, two-sided sensory manipulation."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import openpyxl
from bs4 import BeautifulSoup
from paths import DATA, WORK

R = WORK / "olfactory"


def group_permutation(a, b):
    """Exact, two-sided comparison of means under exchangeability of the observed group labels."""
    values = np.r_[a, b]
    k = len(b)
    n = len(a)
    chosen = np.array(list(combinations(range(len(values)), k)))
    sampled = values[chosen].sum(axis=1)
    delta = (values.sum() - sampled) / n - sampled / k
    return float(np.mean(abs(delta) >= abs(np.mean(a) - np.mean(b)) - 1e-10)), len(sampled)


def run():
    R.mkdir(parents=True, exist_ok=True)
    f = DATA / "chen-fig2.xlsx"
    w = openpyxl.load_workbook(f, read_only=True, data_only=True)
    values = list(w["Fig. 2l"].values)
    assert values[0][1:6:2] == ("CKO", "CKO (L-naris Occlusion)", "CKO (R-naris Occlusion)")
    rows = []
    info = []
    tables = {}
    for name, i in [("control", 1), ("left", 3), ("right", 5)]:
        for pos, row in enumerate(values[2:], 3):
            l, r = row[i : i + 2]
            assert (l is None) == (r is None)
            if l is None:
                continue
            rows.append(
                dict(
                    occluded_naris=name,
                    source_row=pos,
                    age_at_intervention_days=31,
                    age_at_outcome_days=210,
                    left_OB_mm3=l,
                    right_OB_mm3=r,
                    total_bilateral_OB_mm3=l + r,
                    treated_side_mm3=l if name == "left" else r if name == "right" else None,
                    opposite_side_mm3=r if name == "left" else l if name == "right" else None,
                    entry_in_source_symmetry_analysis=l + r > 0,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(R / "olfactory-bilateral-volumes.csv", index=False)
    sym = list(w["Fig. 2m"].values)
    rng = np.random.default_rng(3957)
    for j, (name, g) in enumerate(df.groupby("occluded_naris", sort=False), 1):
        nonzero = g[g.total_bilateral_OB_mm3 > 0]
        ratios = (nonzero.left_OB_mm3 / nonzero.total_bilateral_OB_mm3).to_numpy()
        oracle = np.array([row[j] for row in sym[1:] if row[j] is not None])
        # Published symmetry values are rounded and Fig. 2m omits the two-zero pairs.
        assert (
            len(oracle) == len(ratios)
            and np.max(np.abs(np.sort(ratios) - np.sort(oracle))) < 0.0011
        )
        diff = (g.left_OB_mm3 - g.right_OB_mm3).to_numpy()
        if name == "right":
            diff = -diff
        total = g.total_bilateral_OB_mm3.to_numpy()
        tables[name] = (g.left_OB_mm3.to_numpy(), g.right_OB_mm3.to_numpy(), total)
        info.append(
            dict(
                group=name,
                n=len(g),
                zero_both=int((total == 0).sum()),
                mean_left=g.left_OB_mm3.mean(),
                mean_right=g.right_OB_mm3.mean(),
                mean_total=total.mean(),
                median_total=np.median(total),
                paired_sign_lower=(diff < 0).sum(),
                paired_ties=(diff == 0).sum(),
                paired_sign_higher=(diff > 0).sum(),
                two_sided_sign_p=binomtest((diff < 0).sum(), sum(diff != 0)).pvalue,
                paired_definition="left minus right"
                if name == "control"
                else "occluded minus opposite",
            )
        )
    pd.DataFrame(info).to_csv(R / "olfactory-arm-summary.csv", index=False)
    results = []
    for endpoint, index in [("total bilateral OB volume", 2), ("left minus right OB volume", None)]:
        a, b = [
            tables[n][index] if index is not None else tables[n][0] - tables[n][1]
            for n in ("left", "right")
        ]
        p, perms = group_permutation(a, b)
        z = rng.choice(a, (50000, len(a)), replace=True).mean(1) - rng.choice(
            b, (50000, len(b)), replace=True
        ).mean(1)
        lo, hi = np.quantile(z, [0.025, 0.975])
        results.append(
            dict(
                contrast="left-occluded group minus right-occluded group",
                endpoint=endpoint,
                mean_diff_mm3=a.mean() - b.mean(),
                descriptive_animal_bootstrap_lower=lo,
                descriptive_animal_bootstrap_upper=hi,
                conditional_permutation_p_two_sided=p,
                permutations=perms,
                n_left=len(a),
                n_right=len(b),
            )
        )
    pd.DataFrame(results).to_csv(R / "olfactory-between-assignments.csv", index=False)


if __name__ == "__main__":
    run()
