"""Calibrate and digitize a published plot locally. Each series keeps its source provenance."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def pick(pdf_path, page_number, section, series, kind, x0, x1, y0, y1, out):
    import matplotlib.pyplot as plt
    import pypdfium2 as pdf

    doc = pdf.PdfDocument(pdf_path)
    page = doc[page_number - 1]
    fig, axis = plt.subplots(figsize=(12, 9))
    axis.imshow(page.render(scale=2.3).to_pil())
    axis.set_title("Zoom to the panel, then press a key to start calibration.")
    plt.waitforbuttonpress(timeout=-1)
    axis.set_title("Click the origin, the x reference, then the y reference.")
    reference = np.asarray(plt.ginput(3, timeout=0))
    if reference.shape != (3, 2):
        raise ValueError("Three calibration clicks are required")
    basis = np.column_stack([reference[1] - reference[0], reference[2] - reference[0]])
    if abs(np.linalg.det(basis)) < 1:
        raise ValueError("Axis calibration is singular")
    axis.set_title("Click each observation or survival plateau start. Press Enter when finished.")
    points = np.asarray(plt.ginput(-1, timeout=0))
    plt.close(fig)
    if not len(points):
        raise ValueError("No observations selected")
    scaled = np.linalg.solve(basis, (points - reference[0]).T).T
    values = np.array([x0, y0]) + scaled * np.array([x1 - x0, y1 - y0])
    frame = pd.DataFrame(values, columns=["x", "y"])
    frame.insert(0, "kind", kind)
    frame.insert(0, "series", series)
    frame.insert(0, "panel", section)
    frame["input_figure"] = Path(pdf_path).name
    frame["page"] = page_number
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        prev = pd.read_csv(out)
        duplicates = (prev.panel == section) & (prev.series == series)
        if duplicates.any():
            raise ValueError(
                "This panel/series already exists. Use a separate file for a repeat reading."
            )
        frame = pd.concat([prev, frame], ignore_index=True)
    frame.to_csv(out, index=False)


def survival_summary(points, horizon):
    q = points[["x", "y"]].sort_values("x", kind="stable")
    t = q.x.to_numpy(float)
    s = q.y.to_numpy(float)
    if not len(t) or (t < 0).any() or (s < 0).any() or (s > 1).any() or (np.diff(s) > 1e-8).any():
        raise ValueError("Expected a non-increasing survival curve on a 0–1 scale")
    if t[0] > 0:
        t = np.r_[0, t]
        s = np.r_[1, s]
    if t[0] != 0 or s[0] < 1 - 1e-8:
        raise ValueError("Survival curves must start at 1")
    median = float(t[s <= 0.5][0]) if (s <= 0.5).any() else np.nan
    lengths = np.diff(np.clip(np.r_[t, horizon], 0, horizon))
    return median, float(lengths @ s)


def optional_results(data, output):
    path = data / "chart-readings.csv"
    if not path.is_file():
        return {}, None
    readings = pd.read_csv(path)
    qpp = {}
    raphe = []
    dots = readings.query("panel=='QPP-S6D' and kind=='points'")
    if not dots.empty:
        if dots.groupby("series").size().to_dict() != {"control": 6, "inhibit": 6}:
            raise ValueError("QPP S6D requires six measured symbols per arm")
        dots = dots.assign(reading="embedded", arm=dots.series, photon_flux_millions=dots.y)
        folder = output / "qpp-figure-check"
        folder.mkdir(parents=True, exist_ok=True)
        dots.to_csv(folder / "qpp-day21-dots.csv", index=False)
        qpp["burden"] = {
            "local_ipsi": dots.query("arm=='inhibit'").y.mean(),
            "vehicle": dots.query("arm=='control'").y.mean(),
        }
    for panel, names in [("QPP-S6G", {"control", "inhibit"}), ("raphe-1O", {"DR", "MR", "mock"})]:
        curves = readings[(readings.panel == panel) & (readings.kind == "survival")]
        if curves.empty:
            continue
        if set(curves.series) != names:
            raise ValueError("Incomplete plotted groups for " + panel)
        stats = {k: survival_summary(g, 56) for k, g in curves.groupby("series")}
        if panel == "QPP-S6G":
            qpp["survival"] = {"local_ipsi": stats["inhibit"][0], "vehicle": stats["control"][0]}
        else:
            raphe = [
                dict(
                    plotted_label=k,
                    median=m,
                    rmst_56=v,
                    source="published legend; caption assigns durations",
                )
                for k, (m, v) in stats.items()
            ]
    if raphe:
        frame = pd.DataFrame(raphe).set_index("plotted_label")
        frame.to_csv(output / "raphe-legend-sensitivity.csv")
        return qpp, frame
    return qpp, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--kind", choices=["points", "survival"], required=True)
    ap.add_argument("--axes", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    pick(args.pdf, args.page, args.panel, args.series, args.kind, *args.axes, args.output)
