"""Recover means or conservative intervals from Yang's external figures in display coordinates."""

import numpy as np
import pandas as pd
import pdfplumber
from PIL import Image
import io
from paths import DATA

NAMED = "ACA AI AUD FRP ILA MO ORB PL RSP SS VIS AON TTd DP PIR CLA EP GPi ventral_pallidum SI GPe MS NDB VAL VM AM CM MD ZI LHA DR LC CA1 ENT".split()
DIVISIONS = "Isocortex OLF CTXsp CNU TH HY MB HB HPF".split()
TETZ = [
    "Fibre tracts",
    "Mid- and Hindbrain",
    "OLF",
    "HY",
    "HIP",
    "TH",
    "CNU",
    "Isocortex",
]

NAMED_FAMILIES = (
    ["Isocortex"] * 11
    + ["OLF"] * 4
    + ["CTXsp"] * 2
    + ["CNU"] * 6
    + ["TH"] * 5
    + ["HY"] * 2
    + ["MB", "HB"]
    + ["HPF"] * 2
)
assert len(NAMED_FAMILIES) == len(NAMED) == 34

PANELS = [
    ("S2D", 4, 291.47, 698.79, 452.78, "XN201026A", "Cg", "named"),
    ("S2G", 4, 295.05, 699.59, 773.63, "XN161126A", "Cg", "named"),
    ("S2C", 4, 99.69, 256.86, 453.11, "XN201026A", "Cg", "broad"),
    ("S2F", 4, 100.73, 262.16, 771.65, "XN161126A", "Cg", "broad"),
    ("S3C", 6, 110.99, 331.39, 696.57, "XN171016B", "HIP", "broad"),
    ("S4C", 8, 113.46, 333.73, 717.99, "XN171016B", "CPu", "broad"),
]


def vector_panel(pdf, spec):
    panel, page, left, right, zero, donor, placement, scope = spec
    p = pdf.pages[page - 1]
    k = 1000 / p.height
    lines = np.array(
        [[o[t] * k for t in ("x0", "x1", "top", "bottom")] for o in p.lines]
    )
    x, xx, y, yy = lines.T
    ticks = np.sort(
        x[
            (abs(y - zero) < 0.20)
            & (x > left + 2)
            & (x < right - 1)
            & (xx - x < 0.05)
            & (yy - y > 2)
            & (yy - y < 10)
        ]
    )
    labels = NAMED if scope == "named" else DIVISIONS
    assert len(ticks) == len(labels), (panel, ticks)
    step = np.median(np.diff(ticks))
    assert np.max(abs(np.diff(ticks) - step)) < 0.15
    axis = (
        (abs(x - left) < 1)
        & (xx - x < 0.05)
        & (yy - y > 9)
        & (y > zero - 170)
        & (y < zero)
    )
    span = zero - min(y[axis])
    assert 80 < span < 155
    rows = []
    for j, (label, t) in enumerate(zip(labels, ticks)):
        for side, sign in [("ipsi", -1), ("contra", 1)]:
            centre = t + sign * 0.186 * step
            ids = np.where(
                (abs((x + xx) / 2 - centre) < 0.05 * step)
                & (abs((xx - x) / step - 0.244) < 0.035)
                & (abs(yy - y) < 0.06)
                & (y >= zero - span - 1)
                & (y <= zero + 0.3)
            )[0]
            if len(ids) != 1:
                raise ValueError((panel, label, side, lines[ids]))
            mid = y[ids[0]]
            val = max(0.0, (zero - mid) * 100 / span)
            rows.append(
                dict(
                    panel=panel,
                    donor=donor,
                    placement=placement,
                    scope=scope,
                    source=label,
                    family=NAMED_FAMILIES[j] if scope == "named" else label,
                    side=side,
                    x=centre,
                    y=mid,
                    axis_span=span,
                    low=val,
                    high=val,
                    readout="vector_mean",
                )
            )
    return rows


def runs(values):
    edges = np.flatnonzero(np.diff(np.r_[False, values, False]))
    return list(zip(edges[::2], edges[1::2]))


def raster_panel(a, spec):
    panel, scope, zero, top, tick_y, xmin = spec
    h, w, _ = a.shape
    s = w / 1000
    zero = int(round(zero * s))
    upper = int(round(top * s))
    span = zero - upper
    dark = a.max(axis=2) < 105
    tips = runs(dark[int(round(tick_y * s))])
    ticks = np.array(
        [(i + j - 1) / 2 for i, j in tips if i >= xmin * s and 1.8 <= j - i <= 9]
    )
    labels = NAMED if scope == "named" else DIVISIONS
    assert len(ticks) == len(labels), (panel, ticks / s)
    step = np.median(np.diff(ticks))
    rows = []
    for j, (label, t) in enumerate(zip(labels, ticks)):
        for side, sign in [("ipsi", -1), ("contra", 1)]:
            centre = t + sign * 0.186 * step
            cx = int(round(centre))
            # Genuine black mean marks span approximately a quarter of the tick spacing.
            # Error-bar caps have half that width. Select only a unique centre-aligned wide segment.
            lo_y = upper
            if panel == "1G" and j in (1, 2, 3, 4, 5):
                lo_y = round(1178 * s)  # printed legend above all data in these columns
            if panel == "1D" and j >= 1:
                lo_y = round(193 * s)  # printed legend band above these groups
            candidates = []
            for iy in range(lo_y, zero - max(2, round(0.55 * s))):
                for i, e in runs(
                    dark[iy, cx - round(0.18 * step) : cx + round(0.18 * step) + 1]
                ):
                    left = cx - round(0.18 * step) + i
                    right = cx - round(0.18 * step) + e
                    if (
                        0.202 * step <= right - left <= 0.32 * step
                        and abs((left + right - 1) / 2 - centre) < 0.045 * step
                    ):
                        candidates.append(iy)
                        break
            # Colour support bounds the mean where points or baseline ink obscure it.
            clip = a[
                lo_y : zero + 2, cx - round(0.105 * step) : cx + round(0.105 * step) + 1
            ].astype(int)
            red, green, blue = np.moveaxis(clip, -1, 0)
            mask = (
                (blue - red > 35) & (green - red > 22)
                if side == "ipsi"
                else (red - green > 35) & (blue - green > 30)
            )
            ys = np.flatnonzero(mask.any(axis=1)) + lo_y
            ylo = max(lo_y, (ys.min() - 2) if len(ys) else zero)
            yhi = min(zero, (ys.max() + 2) if len(ys) else zero)
            # Broken axes can put the plotted true mean outside the range of mean display coordinates
            # of individual dots, but not outside their min and max.
            groups = (
                np.split(
                    np.asarray(candidates, int),
                    np.flatnonzero(np.diff(candidates) > 3) + 1,
                )
                if candidates
                else []
            )
            groups = [
                g for g in groups if len(g) and ylo - 2 <= np.median(g) <= yhi + 2
            ]
            if len(groups) == 1:
                mid = float(np.median(groups[0]))
                err = 1.5
                low = max(0.0, (zero - mid - err) * 100 / span)
                high = max(0.0, (zero - mid + err) * 100 / span)
                state = "raster_mean"
            elif len(ys):
                mid = np.nan
                low = max(0.0, (zero - yhi) * 100 / span)
                high = max(0.0, (zero - ylo) * 100 / span)
                state = "raster_point_bounds"
            else:
                mid = low = high = np.nan
                state = "unreadable"
            rows.append(
                dict(
                    panel=panel,
                    donor="XN171016B",
                    placement="Cg",
                    scope=scope,
                    source=label,
                    family=NAMED_FAMILIES[j] if scope == "named" else label,
                    side=side,
                    x=centre / s,
                    y=mid / s,
                    axis_span=span / s,
                    low=low,
                    high=high,
                    readout=state,
                )
            )
    return rows


def panel_image(p, page):
    o = max(p.pages[page - 1].images, key=lambda a: a["width"] * a["height"])
    return np.array(
        Image.open(io.BytesIO(o["stream"].get_data())).convert("RGB")
    ).astype(float)


def tetz_fractions():
    rows = []
    with pdfplumber.open(DATA / "tetz-article.pdf") as p:
        main = panel_image(p, 12)

    def pix(x, y):
        return (round(635 + x * 1165 / 950), round(850 + y * 450 / 367))

    # The colour legend runs from dark (small fraction) to light (large).
    x0, yt = pix(314, 80)
    x0, yb = pix(314, 188)
    key = main[yt : yb + 1, x0 - 2 : x0 + 3].mean(1)[::-1]
    for label, y0 in [
        ("Fibre tracts", 73),
        ("Mid- and Hindbrain", 108),
        ("OLF", 145),
        ("HY", 185),
        ("HIP", 223),
        ("TH", 260),
        ("CNU", 288),
        ("Isocortex", 315),
    ]:
        for placement, xx in [("Isocortex", 211), ("CP", 262)]:
            x, y = pix(xx, y0)
            patch = main[y - 2 : y + 3, x - 2 : x + 3, :].reshape(-1, 3)
            inds = (
                np.argmin(np.linalg.norm(key[:, None, :] - patch, axis=-1), axis=0)
                * 100
                / (len(key) - 1)
            )
            rows.append(
                dict(
                    panel="5H",
                    quantity="regional input fraction",
                    placement=placement,
                    source=label,
                    low=inds.min(),
                    high=inds.max(),
                    x=x,
                    y=y,
                )
            )

    return rows


def external_readings():
    rows = []
    with pdfplumber.open(DATA / "yang-supp.pdf") as pdf:
        for spec in PANELS:
            rows.extend(vector_panel(pdf, spec))
    with Image.open(DATA / "yang-fig1.jpg") as im:
        rgb = np.asarray(im.convert("RGB"))
    rows.extend(raster_panel(rgb, ("1G", "named", 1386.7, 1142.0, 1391.0, 56.0)))
    rows.extend(raster_panel(rgb, ("1D", "broad", 276.0, 151.0, 278.5, 800.0)))
    measures = []
    for r in rows:
        measures.append(
            dict(
                study="Yang",
                panel=r["panel"],
                donor=r["donor"],
                lesion={"Cg": "ACA", "HIP": "HIP", "CPu": "CP"}[r["placement"]],
                side=r["side"],
                family=r["scope"],
                candidate=r["source"],
                low=r["low"],
                high=r["high"],
                origin=r["readout"],
            )
        )
    for r in tetz_fractions():
        measures.append(
            dict(
                study="Tetzlaff",
                panel=r["panel"],
                donor="published group",
                lesion=r["placement"],
                side="both",
                family="broad",
                candidate=r["source"],
                low=r["low"],
                high=r["high"],
                origin="calibrated heatmap",
            )
        )
    result = pd.DataFrame(measures)
    result["point"] = (result.low + result.high) / 2
    return result
