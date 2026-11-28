"""Real outcome and human-MRI plates. No third-party panel pixels are used."""

from plate_style import *
from matplotlib.colors import ListedColormap
from scipy.stats import rankdata
import json


def therapy():
    f = canvas(
        "When the two policies select different sites",
        "Cortical activation  ·  two disease models in the Huang-Hobbs study  ·  original numerical workbooks",
        6.2,
    )
    a = ax(f, [0.105, 0.600, 0.351, 0.179])
    tag(a, "a", "Contralateral cortex at P30", 1.38)
    d = csv("challenge/huang-invasion-points.csv")
    groups = [
        ("ipsi", "vehicle"),
        ("ipsi", "activation"),
        ("contra", "vehicle"),
        ("contra", "activation"),
    ]
    for i, (s, g) in enumerate(groups):
        v = d[(d.side == s) & (d.arm == g)].infiltration.to_numpy()
        col = SLATE if g == "vehicle" else (BLUE if s == "ipsi" else TEAL)
        pos = i + 0.34 * (i > 1)
        a.scatter(
            pos + np.linspace(-0.12, 0.12, len(v)),
            v,
            s=14,
            c=col,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        a.hlines(v.mean(), pos - 0.20, pos + 0.20, color=col, lw=1.6)
    a.set(
        xticks=[0, 1, 2.34, 3.34],
        xticklabels=["Vehicle", "Activate", "Vehicle", "Activate"],
        xlim=(-0.45, 3.8),
        ylim=(-3, 104),
        ylabel="Tumour-positive sections (%)",
    )
    a.tick_params(axis="x", labelsize=6.3)
    clean(a)
    a.text(
        0.19,
        -0.29,
        "Ipsilateral",
        transform=a.transAxes,
        ha="center",
        color=BLUE,
        weight="bold",
        fontsize=6.7,
    )
    a.text(
        0.80,
        -0.29,
        "Contralateral",
        transform=a.transAxes,
        ha="center",
        color=TEAL,
        weight="bold",
        fontsize=6.7,
    )
    a = ax(f, [0.635, 0.614, 0.324, 0.164])
    tag(a, "b", "Effect by activation site", 1.43)
    e = csv("challenge/huang-invasion-contrasts.csv")
    for i, r in e.iterrows():
        c = [BLUE, TEAL, AMBER][i]
        a.hlines(i, r.lo, r.hi, color=c, lw=1.4)
        a.scatter(r.value, i, color=c, s=19)
    a.axvline(0, lw=0.7, color=SLATE, ls="--")
    a.set(
        yticks=[0, 1, 2],
        yticklabels=["Ipsi", "Contra", "Difference"],
        ylim=(2.6, -0.6),
        xlim=(-3, 80),
        xticks=[0, 20, 40, 60, 80],
        xlabel="Activation effect (percentage points)",
    )
    clean(a, "x")
    f.text(
        0.571,
        0.526,
        "More positive sections under the model choice",
        color=AMBER,
        fontsize=6.7,
        weight="bold",
    )
    f.add_artist(
        Line2D([0.037, 0.966], [0.514, 0.514], color=GRID, lw=0.75, transform=f.transFigure)
    )
    a = ax(f, [0.103, 0.208, 0.354, 0.222])
    tag(a, "c", "One active survival arm was observed", 1.13)
    d = csv("challenge/huang-survival-km.csv")
    events = csv("challenge/huang-survival-events.csv")
    horizon = max(150, int(events.days.max())) + 3
    for k, co, lab in [("CNO", TEAL, "Contra activation"), ("Saline", SLATE, "Vehicle")]:
        t = d[d.arm == k]
        a.step(np.r_[0, t.day], np.r_[1, t.survival], where="post", lw=1.8, color=co, label=lab)
        u = t[t.censored > 0]
        a.scatter(u.day, u.survival, marker="+", c=co, s=25, linewidth=0.9)
    a.axhline(0.5, lw=0.6, color=MUTED, ls=":")
    a.set(
        xlim=(0, horizon),
        ylim=(-0.03, 1.04),
        yticks=[0, 0.5, 1],
        xticks=[0, 30, 60, 90, 120, 150],
        ylabel="Survival probability",
        xlabel="Days",
    )
    clean(a)
    a.legend(frameon=False, loc="upper right", handlelength=1.3, fontsize=6.0)
    f.text(0.043, 0.108, "At risk", fontsize=6.3, weight="bold")
    for row, k in enumerate(["CNO", "Saline"]):
        f.text(
            0.042,
            0.082 - row * 0.024,
            "Contra" if k == "CNO" else "Vehicle",
            fontsize=5.8,
            color=TEAL if row == 0 else SLATE,
        )
        for tm in [0, 30, 60, 90, 120, 150]:
            v = sum((events.arm == k) & (events.days >= tm))
            f.text(
                0.103 + 0.354 * tm / horizon, 0.082 - row * 0.024, str(v), fontsize=6, ha="center"
            )
    a = ax(f, [0.650, 0.215, 0.301, 0.200])
    tag(a, "d", "What survival can decide", 1.24)
    h = csv("challenge/huang-restricted-survival.csv").query("tau==90").iloc[0]
    a.axvline(0, color=SLATE, lw=0.75, ls="--")
    a.hlines(0, h.bs_low, h.bs_high, color=TEAL, lw=2.1)
    a.scatter(h.difference_vs_vehicle, 0, s=22, c=TEAL)
    a.hlines(
        1, h.AI_minus_unobserved_ipsi_low, h.AI_minus_unobserved_ipsi_high, color=AMBER, lw=2.1
    )
    a.plot(
        [h.AI_minus_unobserved_ipsi_low, h.AI_minus_unobserved_ipsi_high],
        [1, 1],
        "|",
        ms=8,
        color=AMBER,
    )
    a.set(
        xlim=(-44, 59),
        ylim=(1.55, -0.55),
        yticks=[0, 1],
        yticklabels=["AI − vehicle", "AI − nearest"],
        xticks=[-40, -20, 0, 20, 40],
        xlabel="Difference in days through day 90",
    )
    clean(a, "x")
    f.text(
        0.553, 0.110, "AI − vehicle  •  conditional bootstrap interval", fontsize=6.3, color=TEAL
    )
    f.text(
        0.553, 0.079, "AI − nearest  •  bounds for the unobserved site", fontsize=6.3, color=AMBER
    )
    finish(f, "Fig4")


def comparisons():
    f = canvas(
        "What a matched programme can establish",
        "One-donor acute target reversal, one observed suppression programme and a disputed survival comparison",
        5.95,
    )
    a = ax(f, [0.088, 0.551, 0.403, 0.223])
    tag(a, "a", "Two active nuclei in one PDX donor", 1.30)
    d = csv("source-data/specialist/pdx-observations.csv")
    for j, where in enumerate(["pons", "thalamus"]):
        for i, (k, c) in enumerate([("mock", SLATE), ("PPN", BLUE), ("LDT", AMBER)]):
            v = d[(d.placement == where) & (d.arm == k)].proliferation.to_numpy()
            pos = i + j * 3.8
            a.scatter(
                pos + np.linspace(-0.15, 0.15, len(v)),
                v,
                s=15,
                c=c,
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
            a.hlines(v.mean(), pos - 0.23, pos + 0.23, lw=1.5, color=c)
    a.set(
        xticks=[1, 4.8],
        xticklabels=["Pons", "Thalamus"],
        ylim=(0, 42),
        ylabel="EdU-positive cells at 24 h (%)",
    )
    clean(a)
    for i, (name, col) in enumerate([("Mock", SLATE), ("PPN", BLUE), ("LDT", AMBER)]):
        dotkey(f, 0.121 + i * 0.081, 0.487, name, col)
    a = ax(f, [0.631, 0.574, 0.303, 0.192])
    tag(a, "b", "Lower-proliferation choices", 1.42)
    vals = csv("source-data/specialist/pdx-policy-values.csv")
    methods = ["native learned", "site lookup", "nearest", "fixed PPN", "fixed LDT"]
    g = vals.pivot(index="placement", columns="method", values="lower_activation_choice").loc[
        ["pons", "thalamus"], methods
    ]
    for y in range(2):
        for x in range(len(methods)):
            k = g.iloc[y, x]
            correct = vals[
                (vals.placement == g.index[y]) & (vals.method == methods[x])
            ].correct.item()
            a.add_patch(
                Rectangle(
                    (x - 0.47, y - 0.41), 0.94, 0.82, fc=MINT if correct else "#ede6df", ec="none"
                )
            )
            a.text(
                x,
                y,
                k,
                va="center",
                ha="center",
                fontsize=6.2,
                weight="bold" if correct else "normal",
            )
    a.set(
        xlim=(-0.52, 4.52),
        ylim=(1.5, -0.5),
        xticks=range(5),
        xticklabels=[
            "Tracer\nmodel",
            "Site\nlookup",
            "Near\nas driver",
            "Fixed\nPPN",
            "Fixed\nLDT",
        ],
        yticks=[0, 1],
        yticklabels=["Pons", "Thal."],
    )
    a.spines[["left", "bottom"]].set_visible(False)
    a.tick_params(length=0, labelsize=5.9)
    f.text(
        0.574,
        0.486,
        "Green cells mark the lower observed 24-h EdU mean.",
        fontsize=6.0,
        color=SLATE,
    )
    f.add_artist(
        Line2D([0.032, 0.969], [0.447, 0.447], lw=0.7, color=GRID, transform=f.transFigure)
    )
    a = ax(f, [0.102, 0.129, 0.321, 0.223])
    tag(a, "c", "Motor-cortex suppression", 1.23)
    q = csv("challenge/qpp-figure-check/qpp-day21-dots.csv")
    for i, (k, c) in enumerate([("control", SLATE), ("inhibit", TEAL)]):
        v = q[q.arm == k].photon_flux_millions.to_numpy()
        a.scatter(
            i + np.linspace(-0.13, 0.13, len(v)), v, s=19, color=c, edgecolors="white", lw=0.4
        )
        a.hlines(v.mean(), i - 0.21, i + 0.21, color=c, lw=1.6)
    a.set(
        xticks=[0, 1],
        xticklabels=["Vehicle", "Ipsi inhibition"],
        xlim=(-0.45, 1.45),
        ylim=(0, 83),
        ylabel="Day-21 photon flux (10⁶)",
    )
    clean(a)
    f.text(
        0.072,
        0.058,
        "Plot-derived  ·  AI and nearest chose the same site.",
        color=TEAL,
        fontsize=6.4,
        weight="bold",
    )
    a = ax(f, [0.628, 0.132, 0.301, 0.220])
    tag(a, "d", "Raphe survival by plotted label", 1.23)
    rr = csv("challenge/raphe-legend-sensitivity.csv").set_index("plotted_label")
    for j, (k, c) in enumerate([("mock", SLATE), ("MR", BLUE), ("DR", TEAL)]):
        v = rr.loc[k, "rmst_56"]
        a.hlines(j, 40, v, color=GRID, lw=1.5)
        a.scatter(v, j, s=21, color=c)
        a.text(v + 0.38, j, f"{v:.1f}", va="center", fontsize=6.4)
    a.set(
        ylim=(2.6, -0.6),
        xlim=(40, 55),
        xticks=[40, 45, 50, 55],
        yticks=[0, 1, 2],
        yticklabels=["Mock", "MR · nearest", "DR · AI"],
        xlabel="Curve-based mean days to day 56",
    )
    clean(a, "x")
    f.text(
        0.562,
        0.057,
        "Caption assigns durations; the site key is unresolved.",
        color=AMBER,
        fontsize=6.25,
        weight="bold",
    )
    finish(f, "Fig5")


def patient():
    f = canvas(
        "How much a human location changes a nomination",
        "Three axial sections per mask  ·  fixed right precentral–superior frontal comparison  ·  pretreatment segmentation labels",
        6.0,
    )
    mats = np.load(ROOT / "display-data/human-sections.npz")
    v = csv("source-data/human/native-human-predictions.csv").set_index("patient")
    ids = ["UPENN-GBM-00185_11", "UPENN-GBM-00531_11"]
    extent = [mats["xx"][0], mats["xx"][-1], mats["yy"][0], mats["yy"][-1]]
    for row, (case, label) in enumerate(zip(ids, ["a", "b"])):
        yt = 0.844 - row * 0.270
        choice = v.loc[case]
        f.text(0.037, yt, f"{label}   UPenn {case.split('-')[-1][:5]}", fontsize=8.7, weight="bold")
        for j, z in enumerate([15, 25, 35]):
            a = ax(f, [0.032 + j * 0.142, yt - 0.228, 0.145, 0.213])
            atlas = mats["atlas_" + str(z)]
            env = mats["envelope_" + str(z)]
            a.contourf(env, levels=[0.5, 1.1], colors=["#e3e9ec"], extent=extent, origin="lower")
            a.contour(
                env, levels=[0.5], linewidths=0.38, colors=[MUTED], extent=extent, origin="lower"
            )
            for lab in np.unique(atlas)[1:]:
                a.contour(
                    (atlas == lab).astype(float),
                    levels=[0.5],
                    colors=["#b3c1c6"],
                    linewidths=0.24,
                    extent=extent,
                    origin="lower",
                )
            for field, c in [
                (atlas == mats["I"], "#7ab1bf"),
                (atlas == mats["J"], "#b199c3"),
                (mats[case + "_" + str(z)], "#e59965"),
            ]:
                if field.any():
                    a.contourf(
                        field,
                        levels=[0.5, 1.1],
                        colors=[c],
                        alpha=0.75,
                        extent=extent,
                        origin="lower",
                    )
            if j == 0:
                a.plot([-59, -39], [-87, -87], color=INK, lw=1)
                a.text(-51, -98, "20 mm", fontsize=4.7, ha="center")
            a.text(6, -97, f"z {z} mm", fontsize=5.7, color=SLATE)
            a.set(xlim=(-74, 74), ylim=(-100, 77), aspect="equal")
            off(a)
        f.text(
            0.483,
            yt - 0.022,
            (
                "Right precentral"
                if choice.native_choice == "R_precentral"
                else "Right superior frontal"
            ),
            color=BLUE,
            fontsize=9.6,
            weight="bold",
        )
        f.text(0.485, yt - 0.069, f"Signed margin   {choice.native_margin:+.4f}", fontsize=7.5)
        f.text(
            0.485,
            yt - 0.104,
            f"Deletion switches   {int(choice.changed)} / {int(choice.n_omissions)}",
            fontsize=6.8,
            color=SLATE,
        )
        dd = csv("source-data/human/native-human-contributions.csv")
        g = dd[dd.patient == case].copy()
        g["abs"] = g.native_contribution.abs()
        g = g.nlargest(4, "abs").iloc[::-1]
        a = ax(f, [0.774, yt - 0.20, 0.180, 0.124])
        a.barh(
            range(len(g)),
            g.native_contribution,
            color=[BLUE if a > 0 else PURPLE for a in g.native_contribution],
            height=0.56,
        )
        a.axvline(0, lw=0.55, color=INK)
        a.set_yticks(
            range(len(g)),
            [
                str(s)
                .replace("R_", "")
                .replace("L_", "L ")
                .replace("superiorfrontal", "sup. frontal")
                .replace("caudalmiddlefrontal", "caud. mid-fr.")
                .replace("rostralmiddlefrontal", "rost. mid-fr.")
                .replace("caudalanteriorcingulate", "caud. cing.")
                .replace("paracentral", "paracentral")[:16]
                for s in g.parcel
            ],
        )
        a.tick_params(labelsize=5.1, length=1.3)
        a.xaxis.set_major_locator(MaxNLocator(3))
        clean(a, "x")
    for x, c, label in [
        (0.052, AMBER, "Tumour mask"),
        (0.172, "#73a6b6", "Precentral"),
        (0.275, PURPLE, "Superior frontal"),
    ]:
        dotkey(f, x, 0.330, label, c)
    f.text(0.735, 0.333, "Largest signed parcel contributions", fontsize=5.75, color=SLATE)
    f.add_artist(
        Line2D([0.033, 0.967], [0.309, 0.309], lw=0.75, color=GRID, transform=f.transFigure)
    )
    a = ax(f, [0.117, 0.091, 0.383, 0.148])
    tag(a, "c", "Signed margins across 137 patients", 1.15)
    yys = {}
    for j, (co, c) in enumerate([("OpenNeuro", PURPLE), ("UPENN", BLUE)]):
        vals = v[v.cohort == co].native_margin.to_numpy()
        t = np.argsort(vals)
        y = j + 0.125 * np.sin(np.arange(len(t)) * 2.39996)
        a.scatter(vals[t], y, s=6.8, color=c, alpha=0.75)
    a.axvline(0, c=SLATE, lw=0.7, ls="--")
    a.set(
        yticks=[0, 1],
        yticklabels=["OpenNeuro", "UPenn"],
        ylim=(-0.45, 1.45),
        xlabel="Precentral minus superior frontal",
    )
    clean(a, "x")
    a = ax(f, [0.671, 0.092, 0.276, 0.145])
    tag(a, "d", "Sensitivity to mask composition", 1.15)
    ss = csv("source-data/human/native-human-summary.csv")
    for j, r in ss.iterrows():
        a.barh(j, 100 * r.stable_all_omissions / r.n, height=0.46, color=TEAL)
        a.barh(
            j,
            100 - 100 * r.stable_all_omissions / r.n,
            left=100 * r.stable_all_omissions / r.n,
            height=0.46,
            color=GRID,
        )
        a.text(101, j, f"{r.stable_all_omissions}/{r.n}", va="center", fontsize=6.1)
    a.set(
        yticks=[0, 1],
        yticklabels=["OpenNeuro", "UPenn"],
        ylim=(-0.45, 1.45),
        xlim=(0, 116),
        xticks=[0, 50, 100],
        xlabel="Stable to every single omission (%)",
    )
    clean(a, "x")
    finish(f, "Fig6")


def cortical_source():
    """Extended Data 9 reuses the individual observations in Figure 4."""
    f = canvas(
        "Native cortical intervention records",
        "Contralateral cortical infiltration in IUE mice and survival in a separate RCAS cohort",
        3.82,
    )
    a = ax(f, [0.105, 0.255, 0.325, 0.432])
    tag(a, "a", "IUE tumour-positive sections", 1.14)
    d = csv("challenge/huang-invasion-points.csv")
    for x, side in enumerate(["ipsi", "contra"]):
        for j, (arm, color) in enumerate([("vehicle", SLATE), ("activation", AMBER)]):
            values = d[(d.side == side) & (d.arm == arm)].infiltration.to_numpy()
            pos = 3 * x + j
            a.scatter(
                pos + np.linspace(-0.13, 0.13, len(values)),
                values,
                color=color,
                s=14,
                label=arm.capitalize() if x == 0 else None,
                zorder=3,
            )
            a.hlines(values.mean(), pos - 0.25, pos + 0.25, color=color, lw=1.3)
    a.set(
        xticks=[0.5, 3.5],
        xticklabels=["Ipsilateral", "Contralateral"],
        ylim=(-4, 106),
        xlabel="Site of cortical activation",
        ylabel="Positive sections (%)",
    )
    a.legend(loc="upper left", frameon=False, fontsize=5.8)
    clean(a)
    a = ax(f, [0.610, 0.255, 0.324, 0.432])
    tag(a, "b", "RCAS survival", 1.14)
    steps = csv("challenge/huang-survival-km.csv")
    for arm, col, lab in [("CNO", AMBER, "Contra activation"), ("Saline", SLATE, "Vehicle")]:
        s = steps[steps.arm == arm]
        a.step(np.r_[0, s.day], np.r_[100, 100 * s.survival], where="post", color=col, label=lab)
        cens = s[s.censored > 0]
        a.scatter(cens.day, 100 * cens.survival, marker="|", color=col, s=32)
    a.axhline(50, color=MUTED, lw=0.7, ls=":")
    a.set(xlim=(0, steps.day.max() + 3), ylim=(-3, 105), xlabel="Days", ylabel="Survival (%)")
    a.legend(loc="upper right", frameon=False, fontsize=5.8)
    clean(a)
    finish(f, "ED9")


def extra():
    f = canvas(
        "External data resolve different experimental questions",
        "Original source workbooks  ·  distinct cohorts, interventions and biological units",
        3.90,
    )
    a = ax(f, [0.078, 0.211, 0.235, 0.469])
    tag(a, "a", "Input laterality", 1.17)
    tt = csv("challenge/tetz-native-hemispheres.csv")
    for i, (name, c) in enumerate([("Tetz_cortex", BLUE), ("Tetz_striatum", PURPLE)]):
        v = tt[tt.case == name].contra_fraction.to_numpy()
        a.scatter(i + np.linspace(-0.1, 0.1, len(v)), v, s=15, c=c)
        a.hlines(v.mean(), i - 0.17, i + 0.17, color=c)
    a.axhline(0.5, lw=0.7, color=SLATE, ls="--")
    a.set(
        ylabel="Contralateral fraction",
        ylim=(0, 0.62),
        xticks=[0, 1],
        xticklabels=["Cortex", "Striatum"],
        xlim=(-0.45, 1.45),
    )
    clean(a)
    a = ax(f, [0.402, 0.211, 0.213, 0.469])
    tag(a, "b", "Untreated growth", 1.17)
    t = csv("challenge/seizure-native-size.csv")
    for j, (day, g) in enumerate(t.groupby("day")):
        a.scatter(
            j + np.linspace(-0.13, 0.13, len(g)), g["size"], color=[BLUE, TEAL, AMBER][j], s=13
        )
        a.hlines(g["size"].mean(), j - 0.19, j + 0.19, color=INK)
    a.set(
        xticks=[0, 1, 2],
        xticklabels=["7", "14", "21"],
        ylabel="Tumour area (mm²)",
        xlabel="Days after implantation",
    )
    clean(a)
    a = ax(f, [0.710, 0.211, 0.251, 0.469])
    tag(a, "c", "Oral drug survival", 1.17)
    s = csv("challenge/perampanel-km.csv")
    for name, co in [("Ctrl", SLATE), ("PER", TEAL)]:
        g = s[s.arm == name]
        a.step(np.r_[0, g.day], np.r_[1, g.survival], where="post", label=name, lw=1.5, color=co)
    a.legend(frameon=False, fontsize=6, loc="lower left")
    a.set(
        xlim=(0, s.day.max() + 2),
        ylim=(-0.02, 1.04),
        yticks=[0, 0.5, 1],
        ylabel="Survival probability",
        xlabel="Days",
    )
    clean(a)
    finish(f, "ED10")


if __name__ == "__main__":
    therapy()
    comparisons()
    patient()
    extra()
