"""Art direction shared by the original quantitative plates; input data remain separate."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mc
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import MaxNLocator
from paths import WORK as ROOT

FIG = ROOT / "figures"
INK = "#172e42"
SLATE = "#506676"
MUTED = "#8294a1"
GRID = "#d9e2e3"
TEAL = "#087e83"
MINT = "#d1ebe3"
BLUE = "#3871aa"
SKY = "#c6dced"
PURPLE = "#80588f"
PINK = "#c65376"
AMBER = "#bc6b29"
SAND = "#f1dcc7"
LIGHT = "#f4f7f6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.solid_capstyle": "round",
        "savefig.facecolor": "white",
    }
)


def csv(s):
    aliases = {
        "source-data/native/sun-author-counts.csv": "tracing/sun-author-counts.csv",
        "source-data/specialist/pdx-observations.csv": "specialist/pdx-native-animals.csv",
        "source-data/specialist/pdx-policy-values.csv": "specialist/pdx-policy-outcomes.csv",
    }
    return pd.read_csv(ROOT / aliases.get(s, s))


def ax(f, rect):
    return f.add_axes(rect)


def off(a):
    a.axis("off")


def clean(a, axis="y"):
    a.set_axisbelow(True)
    a.grid(axis=axis, color=GRID, lw=0.6)


def tag(a, s, txt, yy=1.07):
    a.text(
        -0.005,
        yy,
        s,
        transform=a.transAxes,
        fontweight="bold",
        fontsize=10.3,
        va="bottom",
        color=INK,
    )
    a.text(
        0.067 if a.get_position().width > 0.4 else 0.090,
        yy + 0.003,
        txt,
        transform=a.transAxes,
        fontweight="bold",
        fontsize=8.0,
        va="bottom",
        color=INK,
    )


def canvas(title, sub, height=5.6):
    f = plt.figure(figsize=(7.35, height), facecolor="white")
    f.text(0.032, 0.972, title, fontsize=13.2, weight="bold", va="top", color=INK)
    f.text(0.033, 0.925, sub, fontsize=7.2, va="top", color=SLATE)
    f.add_artist(
        Line2D([0.033, 0.972], [0.887, 0.887], color=GRID, linewidth=0.7, transform=f.transFigure)
    )
    return f


def finish(f, name, svg=False):
    FIG.mkdir(exist_ok=True)
    f.savefig(
        FIG / (name + ".pdf"), metadata={"Author": "TumorTreater research project", "Title": name}
    )
    f.savefig(FIG / (name + ".png"), dpi=235)
    if svg:
        f.savefig(FIG / (name + ".svg"))
    plt.close(f)


def lab(a, x, y, t, **kw):
    return a.text(x, y, t, va="center", **kw)


def dotkey(f, x, y, txt, color):
    f.add_artist(
        Line2D(
            [x],
            [y],
            marker="o",
            markersize=4.4,
            mec="none",
            ls="",
            color=color,
            transform=f.transFigure,
        )
    )
    f.text(x + 0.0105, y, txt, va="center", fontsize=6.5, color=SLATE)


def mesh(a, include=("brain", "TH", "SSp", "MOs"), dark=False):
    d = np.load(ROOT / "display-data/atlas-surfaces.npz")
    u = np.array([0.94, 0.0, -0.342])
    u /= np.linalg.norm(u)
    v = np.array([-0.155, -0.89, -0.425])
    v -= v.dot(u) * u
    v /= np.linalg.norm(v)
    towards = -np.cross(u, v)
    light = np.array([-0.45, -0.68, 0.58])
    light /= np.linalg.norm(light)
    palette = {
        "brain": "#afc5cf",
        "TH": "#d88063",
        "SSp": "#4fa7a8",
        "MOs": "#9a89b2",
        "STR": "#b6a1bb",
    }
    polys = []
    depth = []
    rgba = []
    for name in include:
        w = d[name + "_vertices"]
        tri = w[d[name + "_faces"]]
        p = tri @ np.stack([u, v], axis=1)
        faces = d[name + "_faces"]
        raw = -np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        vn = np.zeros_like(w)
        for k in range(3):
            np.add.at(vn, faces[:, k], raw)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        norm = vn[faces].mean(1)
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-12)
        diffuse = np.maximum(0, norm @ light)
        half = (light + towards) / np.linalg.norm(light + towards)
        spec = np.maximum(norm @ half, 0) ** 14
        h = np.clip(
            0.64 + 0.38 * diffuse + 0.09 * np.maximum(0, norm @ towards) + 0.055 * spec, 0.64, 1.11
        )
        color = mc.to_rgb(palette[name])
        co = np.clip(np.array(color)[None, :] * h[:, None], 0, 1)
        if name == "brain" and "brain_categories" in d:
            shades = [
                "#c4cfce",
                "#aebecd",
                "#c4d0cb",
                "#9aaaae",
                "#c2b6ae",
                "#a1b6b7",
                "#b5c3c2",
                "#c9ccc0",
                "#bac5c8",
                "#c2cbd2",
                "#adc2c2",
                "#bec3ac",
                "#899fa7",
            ]
            colors = np.array([mc.to_rgb(s) for s in shades])[d["brain_categories"]]
            # Average the labels at adjacent faces for a continuous anatomical tint.
            cc = np.zeros((len(w), 3))
            counts = np.zeros(len(w))
            for k in range(3):
                np.add.at(cc, faces[:, k], colors)
                np.add.at(counts, faces[:, k], 1)
            cc /= np.maximum(counts[:, None], 1)
            colors = 0.68 * cc[faces].mean(1) + 0.32 * np.array(mc.to_rgb("#bfced3"))
            co = np.clip(colors * h[:, None] + 0.032 * np.power(diffuse[:, None], 2), 0, 1)
        polys.append(p)
        depth.extend(tri.mean(axis=1) @ towards)
        rgba.extend(co)
    vv = np.concatenate(polys)
    order = np.argsort(depth)
    rgb = np.array(rgba)[order]
    a.add_collection(
        PolyCollection(vv[order], facecolor=rgb, edgecolor=rgb, linewidth=0.14, antialiaseds=True)
    )
    pts = vv.reshape(-1, 2)
    a.set(
        xlim=(pts[:, 0].min() - 0.4, pts[:, 0].max() + 0.5),
        ylim=(pts[:, 1].min() - 0.3, pts[:, 1].max() + 0.35),
        aspect="equal",
    )
    off(a)
    return lambda x: (x @ u, x @ v)


def section(a, loc, weights=True):
    d = np.load(ROOT / "display-data/lesion-sections.npz")
    h = d[loc + "_ids"]
    par = d[loc + "_par"]
    density = d[loc + "_weight"]
    yy, xx = np.indices(h.shape)
    env = binary_surface(h)
    a.contourf(
        xx / 10,
        yy / 10,
        (h > 0).astype(float),
        levels=[0.5, 1.5],
        colors=["#e2eaec"],
        antialiased=True,
    )
    a.contour(xx / 10, yy / 10, env, levels=[0.5], colors=["#92a7ac"], linewidths=0.65)
    a.contour(
        xx / 10, yy / 10, (h > 0).astype(float), levels=[0.5], colors=["#93a5ad"], linewidths=0.45
    )
    a.contourf(xx / 10, yy / 10, par.astype(float), levels=[0.5, 1.1], colors=["#adc9d1"])
    if weights and density.max() > 0.2:
        a.contourf(
            xx / 10,
            yy / 10,
            density,
            levels=[0.08, 0.28, 0.62, 1.01],
            colors=["#edc6aa", "#d99169", "#b65343"],
        )
    cx, cy, _ = d[loc + "_coordinate"]
    a.plot(cx, cy, marker="+", color=INK, ms=5.5, mew=0.85)
    a.set(xlim=(0.15, 11.25), ylim=(7.9, 0), aspect="equal")
    off(a)


def binary_surface(h):
    from scipy.ndimage import maximum_filter, minimum_filter

    # Display a restrained subset of parcel boundaries at 100-micrometre atlas resolution.
    edge = (maximum_filter(h, 3) != minimum_filter(h, 3)) & (h > 0)
    return edge.astype(float)
