"""A numerical two-source action benchmark, followed by independent endpoint checks."""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

from paths import DATA, WORK

OUT = WORK / "specialist"
from connectome import Connectome

F = ["direct", "two_step", "three_step", "negative_distance"]
TR = {"PPN": 264566672, "LDT": 267151656}
P = {"pons": "PG", "thalamus": "TH"}


def save(name, d):
    if isinstance(d, pd.DataFrame):
        d.to_csv(OUT / name, index=False, float_format="%.12g")
    else:
        (OUT / name).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")


def pdx_contrasts(animals):
    """Summarize the native PDX observations and the two primary-source count discrepancies."""
    # Figure 2F/H captions give these denominators in the order mock, PPN, LDT.
    caption_counts = {
        "pons": {"mock": 5, "PPN": 5, "LDT": 5},
        "thalamus": {"mock": 4, "PPN": 4, "LDT": 5},
    }
    rng = np.random.default_rng(27112026)
    arm_rows, comparisons = [], []
    for place, cohort in animals.groupby("placement", sort=False):
        bounds, samples, bootstrap = {}, {}, {}
        for arm, group in cohort.groupby("arm", sort=False):
            y = group.proliferation.to_numpy(float)
            total = caption_counts[place][arm]
            if len(y) > total or not np.all((0 <= y) & (y <= 100)):
                raise ValueError("Unexpected EdU measurements or denominator in " + place)
            samples[arm] = y
            bootstrap[arm] = rng.choice(y, (50000, len(y)), replace=True).mean(axis=1)
            missing = total - len(y)
            bounds[arm] = (y.sum() / total, (y.sum() + 100 * missing) / total)
            arm_rows.append(
                dict(
                    placement=place,
                    arm=arm,
                    workbook_n=len(y),
                    caption_n=total,
                    measured_mean_pct=y.mean(),
                    caption_mean_low=bounds[arm][0],
                    caption_mean_high=bounds[arm][1],
                )
            )
        a, b = samples["PPN"], samples["LDT"]
        diff = a.mean() - b.mean()
        pooled = np.r_[a, b]
        assignments = np.array(list(combinations(range(len(pooled)), len(a))))
        sums = pooled[assignments].sum(axis=1)
        permuted = sums / len(a) - (pooled.sum() - sums) / len(b)
        ci = np.quantile(bootstrap["PPN"] - bootstrap["LDT"], [0.025, 0.975])
        comparisons.append(
            dict(
                placement=place,
                n_ppn=len(a),
                n_ldt=len(b),
                ppn_minus_ldt_pp=diff,
                bootstrap_low=ci[0],
                bootstrap_high=ci[1],
                assignments=comb(len(pooled), len(a)),
                exact_p=np.mean(np.abs(permuted) >= abs(diff) - 1e-10),
                caption_diff_low=bounds["PPN"][0] - bounds["LDT"][1],
                caption_diff_high=bounds["PPN"][1] - bounds["LDT"][0],
            )
        )
    table = pd.DataFrame(comparisons)
    order = table.exact_p.sort_values()
    adjusted = np.maximum.accumulate(order.to_numpy() * np.arange(len(order), 0, -1))
    table.loc[order.index, "holm_p"] = np.minimum(1, adjusted)
    save("pdx-arm-count-audit.csv", pd.DataFrame(arm_rows))
    save("pdx-active-contrasts.csv", table)


def acute_model():
    source = DATA / "drexler-source-data.xlsx"
    frame = pd.read_excel(source, sheet_name="Figure 2", header=None)

    def get(row, arm):
        lab = frame.iloc[row - 1, 0]
        assert lab in ([arm] if arm != "mock" else ["CTL", "control", "Mock", "mock"])
        points = frame.iloc[row - 1, 1:6].dropna()
        numeric = pd.to_numeric(points, errors="coerce")
        assert all(x == "EdU/HNA [%]" for x in points[numeric.isna()])
        values = numeric.dropna()
        assert list(values.index) == list(range(1, len(values) + 1))
        return values.to_numpy(float)

    train = {}
    y = []
    for name, start in [("pons", 10), ("thalamus", 3)]:
        a, b = get(start + 1, "PPN"), get(start + 2, "LDT")
        train[name] = dict(PPN=a.mean(), LDT=b.mean())
        y.append(float(np.mean((a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b))))
    graph = Connectome()
    feat = {}
    for loc, dst in P.items():
        feat[loc] = {s: graph.describe(s, dst, "ipsi", n) for s, n in TR.items()}
    delta = np.array([[feat[loc]["PPN"][k] - feat[loc]["LDT"][k] for k in F] for loc in P])
    scale = np.sqrt((delta**2).mean(0))
    scale[scale < 1e-9] = 1
    X = np.concatenate((delta / scale, -delta / scale))
    yt = np.r_[y, 1 - np.array(y)]

    def loss(b):
        z = X @ b
        return float(np.mean(np.logaddexp(0.0, z) - yt * z) + 0.025 * (b @ b)), X.T @ (
            expit(z) - yt
        ) / len(yt) + 0.05 * b

    model = minimize(
        loss, np.zeros(4), jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14}
    )
    assert model.success
    pred = []
    frows = []
    for i, (loc, dst) in enumerate(P.items()):
        for s in TR:
            frows.append(dict(placement=loc, source=s, **{k: feat[loc][s][k] for k in F}))
        raw = {
            "native learned": float(X[i] @ model.x),
            "direct": delta[i, 0],
            "nearest": delta[i, 3],
            "site lookup": train[loc]["PPN"] - train[loc]["LDT"],
        }
        for meth, score in raw.items():
            if abs(score) < 1e-10:
                driver = "tie"
                lower = "tie"
            else:
                driver = "PPN" if score > 0 else "LDT"
                lower = "LDT" if score > 0 else "PPN"
            pred.append(
                dict(
                    placement=loc,
                    method=meth,
                    driver=driver,
                    lower_activation_choice=lower,
                    margin=score,
                )
            )
        # An always-activate control directly specifies its delivered action.
        for site in TR:
            pred.append(
                dict(
                    placement=loc,
                    method="fixed " + site,
                    driver=None,
                    lower_activation_choice=site,
                    margin=None,
                )
            )
    save("native-action-features.csv", pd.DataFrame(frows))
    save(
        "native-action-model.json",
        dict(
            training_panels=["2C", "2B"],
            endpoint="higher acute proliferation under activation",
            scale=scale.tolist(),
            beta=model.x.tolist(),
            training_A_probability=y,
            features=F,
            penalty=0.05,
        ),
    )
    calls = pd.DataFrame(pred)
    save("native-action-calls-before-join.csv", calls)
    save(
        "action-decision-receipt.json",
        {
            "method_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "calls_sha256": hashlib.sha256(
                (OUT / "native-action-calls-before-join.csv").read_bytes()
            ).hexdigest(),
            "workbook_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
    )
    # PDX rows are accessed only after the policy calls above have been written.
    measures = []
    for loc, (panel, start) in {"pons": ("2F", 17), "thalamus": ("2H", 24)}.items():
        for j, n in enumerate(["mock", "PPN", "LDT"]):
            for k, v in enumerate(get(start + j, n)):
                measures.append(
                    dict(
                        placement=loc,
                        panel=panel,
                        arm=n,
                        within_arm=k + 1,
                        source_cell=f"{chr(66 + k)}{start + j}",
                        proliferation=v,
                    )
                )
    animals = pd.DataFrame(measures)
    save("pdx-native-animals.csv", animals)
    pdx_contrasts(animals)
    means = animals.groupby(["placement", "arm"]).proliferation.mean()
    out = []
    for v in pred:
        l = v["placement"]
        m = means.loc[l]
        active = m[["PPN", "LDT"]]
        tied = abs(m["PPN"] - m["LDT"]) < 1e-10
        higher = "tie" if tied else active.idxmax()
        lower = "tie" if tied else active.idxmin()
        chosen = (
            (m["PPN"] + m["LDT"]) / 2
            if v["lower_activation_choice"] == "tie"
            else m[v["lower_activation_choice"]]
        )
        out.append(
            dict(
                **v,
                measured_higher=higher,
                correct=int(tied or v["lower_activation_choice"] == lower),
                chosen_edu=chosen,
                mock_edu=m["mock"],
                chosen_minus_mock=chosen - m["mock"],
                other_edu=m["PPN"] + m["LDT"] - chosen,
            )
        )
    out = pd.DataFrame(out)
    save("pdx-policy-outcomes.csv", out)
    print(out.groupby("method")[["correct", "chosen_edu", "mock_edu"]].mean().round(3))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    acute_model()
