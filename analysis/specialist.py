"""A numerical two-source action benchmark, followed by independent endpoint checks."""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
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
            "fixed PPN": 1.0,
            "fixed LDT": -1.0,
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
    means = animals.groupby(["placement", "arm"]).proliferation.mean()
    out = []
    for v in pred:
        l = v["placement"]
        m = means.loc[l]
        higher = "PPN" if m["PPN"] > m["LDT"] else "LDT"
        chosen = (
            (m["PPN"] + m["LDT"]) / 2
            if v["lower_activation_choice"] == "tie"
            else m[v["lower_activation_choice"]]
        )
        out.append(
            dict(
                **v,
                measured_higher=higher,
                correct=int(higher == v["driver"]),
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
