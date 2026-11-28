"""Directly recover all three actual prefrontal donor curves from the published vector charts."""

import re
import pdfplumber
import numpy as np
import pandas as pd
from paths import DATA, WORK

R = WORK / "yang"


def arm_name(c):
    if c == 0:
        return "control"
    r, g, b = c
    if b > 0.85 and r < 0.35:
        return "DBB activation"
    if r > 0.55 and b > 0.75:
        return "DBB ablation"
    if r > 0.55 and g > 0.55 and b < 0.3:
        return "DBB ChAT knockdown"
    raise ValueError(c)


def get_calibration(pg, xu, yt, values):
    ticks = sorted(
        set(
            round(l["top"], 4)
            for l in pg.lines
            if abs(l["x1"] - xu) < 0.15
            and l["height"] < 0.02
            and 1.5 < l["width"] < 4.6
            and yt[0] < l["top"] < yt[1]
        )
    )
    assert len(ticks) == len(values), (ticks, values)
    coef = np.polyfit(ticks, values, 1)
    assert np.max(abs(np.polyval(coef, ticks) - values)) < 0.2
    return coef, ticks


def main():
    R.mkdir(parents=True, exist_ok=True)
    source = DATA / "yang-supp.pdf"
    defs = [
        (
            "XN171016B",
            18,
            "S9J/K",
            411.74,
            544.94,
            469.38,
            40,
            10,
            304.10,
            (465, 515),
            [200, 150, 100, 50],
            (340, 384),
            ("control", "DBB activation"),
            (9, 10),
            (8, 6),
        ),
        (
            "XN201026A",
            20,
            "S10D/E",
            462.13,
            283.82,
            221.78,
            50,
            10,
            347.79,
            (219, 259),
            [200, 150, 100, 50],
            (397, 439),
            ("control", "DBB ablation", "DBB ChAT knockdown", "DBB activation"),
            (6, 6, 6, 7),
            (5, 5, 5, 5),
        ),
        (
            "XN161126A",
            20,
            "S10I/J",
            461.78,
            524.75,
            462.11,
            50,
            10,
            344.98,
            (460, 502),
            [100, 80, 60, 40, 20],
            (395, 438),
            ("control", "DBB ablation", "DBB ChAT knockdown", "DBB activation"),
            (6, 6, 6, 6),
            (5, 5, 5, 5),
        ),
    ]
    rows = []
    verts = []
    calchecks = []
    with pdfplumber.open(source) as d:
        for who, num, panel, x, y0, y1, last, step, xb, yt, ys, xr, labels, kmn, bn in defs:
            pg = d.pages[num - 1]
            cap = " ".join(d.pages[num].extract_text().split())
            assert who in cap
            tx = sorted(
                set(
                    round(l["x0"], 4)
                    for l in pg.lines
                    if abs(l["top"] - y0) < 0.14
                    and l["width"] < 0.02
                    and 1.4 < l["height"] < 5
                    and x - 0.2 <= l["x0"] <= x + 118
                )
            )
            assert len(tx) == 1 + last // step and np.ptp(np.diff(tx)) < 0.1, (who, tx)
            word_days = [
                w["text"]
                for w in sorted(pg.extract_words(), key=lambda a: a["x0"])
                if w["text"].isdigit()
                and x - 7 <= w["x0"] <= tx[-1] + 4
                and y0 + 1 <= w["top"] <= y0 + 10
            ]
            assert list(map(int, word_days)) == list(range(0, last + 1, step))
            candidates = [
                k
                for k in pg.curves
                if abs(k["x0"] - x) < 0.15
                and abs(k["top"] - y1) < 0.15
                and abs(k["bottom"] - y0) < 0.15
                and k["width"] > 45
                and len(k["pts"]) > 11
            ]
            assert len(candidates) == len(labels)
            cal, ticks = get_calibration(pg, xb, yt, ys)
            ybase = {18: 544.85, 20: (283.47 if who == "XN201026A" else 524.42)}[num]
            bars = sorted(
                {
                    (round(c["x0"], 2), round(c["top"], 2))
                    for c in pg.curves
                    if xr[0] < c["x0"] < xr[1]
                    and 4 < c["width"] < 11
                    and abs(c["bottom"] - ybase) < 0.18
                    and c["top"] < ybase - 8
                    and len(c["pts"]) in (5, 6)
                }
            )
            assert len(bars) == len(labels), (who, bars)
            flux = {a: float(np.polyval(cal, b[1])) for a, b in zip(labels, bars)}
            assert (
                min(flux.values()) > 1 and max(flux.values()) < max(ys) + 1
            )  # day 20 is above the break
            for v in candidates:
                typ = arm_name(v["stroking_color"])
                j = labels.index(typ)
                coords = np.array(v["pts"])
                days = (coords[:, 0] - tx[0]) * last / (tx[-1] - tx[0])
                prob = (y0 - coords[:, 1]) / (y0 - y1)
                assert (
                    max(abs(days - np.rint(days))) < 0.10
                    and min(np.diff(days)) >= -0.03
                    and max(np.diff(prob)) < 0.01
                )
                days = np.rint(days).astype(int)
                err = float(np.max(abs(prob * kmn[j] - np.rint(prob * kmn[j]))))
                good = err <= 0.045
                if good:
                    prob = np.rint(prob * kmn[j]) / kmn[j]
                prob = np.clip(prob, 0, 1)
                st = pd.DataFrame(dict(day=days, prob=prob)).groupby("day").prob.min().sort_index()
                assert st.iloc[0] > 0.99 and st.iloc[-1] < 0.015
                at = lambda day: float(st.loc[st.index <= day].iloc[-1])
                rmst = sum(at(z) for z in range(30))
                med = int(st[st <= 0.5005].index[0])
                for tm, pp in st.items():
                    verts.append(
                        dict(
                            donor=who,
                            panel=panel,
                            arm=typ,
                            day_after_graft=int(tm),
                            survival_probability=pp,
                        )
                    )
                rows.append(
                    dict(
                        donor=who,
                        implant="prefrontal/ACA",
                        panel=panel,
                        actual_site="DBB",
                        group=typ,
                        source_n_BLI=bn[j],
                        source_n_OS=kmn[j],
                        day20_flux_in_plotted_1e5_units=flux[typ],
                        KM_median_days_from_graft=med,
                        day30_survival=at(30),
                        restricted_mean_days_to_day30=rmst,
                        n_quantization_checked=good,
                        plotted_curve_only=True,
                    )
                )
            calchecks.append(
                dict(
                    donor=who,
                    vector_x_ticks=tx,
                    flux_tick_positions=ticks,
                    flux_ticks=ys,
                    mean_bar_points=bars,
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(R / "three-ACA-donor-actual-arms.csv", index=False)
    pd.DataFrame(verts).to_csv(R / "three-ACA-native-survival-steps.csv", index=False)


if __name__ == "__main__":
    main()
