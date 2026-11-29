"""Recreate framework, failure attribution and all held-location switch decisions."""

from plate_style import *
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, TwoSlopeNorm
import json

LOCS = ["CP", "MOp", "TH"]


def framework(zh=False):
    if zh:
        cn = next(
            (
                f.name
                for f in font_manager.fontManager.ttflist
                if any(
                    k in f.name
                    for k in ["PingFang", "Noto Sans CJK", "Microsoft YaHei", "Source Han Sans"]
                )
            ),
            None,
        )
        if cn is None:
            raise RuntimeError(
                "A Chinese font is required for the Chinese framework (e.g. Noto Sans CJK SC)."
            )
        plt.rcParams["font.family"] = [cn, "DejaVu Sans"]
    t = lambda en, ch: ch if zh else en
    f = canvas(
        t("From a glioma location to a testable neural target", "从胶质瘤病灶到可检验的神经靶点"),
        t(
            "Pretreatment coordinates enter the ranker. Source tracing and treatment outcomes enter two separate tests.",
            "模型只读取干预前的位置与参考连接。示踪数据检验来源定位，干预结果检验控瘤价值。",
        ),
        5.65,
    )
    f.text(
        0.035,
        0.851,
        t("a   Localize before intervention", "a   在干预前定位病灶"),
        fontsize=8.6,
        weight="bold",
    )
    a = ax(f, [0.025, 0.48, 0.51, 0.35])
    mesh(a)
    a.plot([0.06, 0.19], [0.085, 0.085], transform=a.transAxes, color=SLATE, lw=0.85)
    a.text(
        0.125,
        0.115,
        t("A  →  P", "前  →  后"),
        transform=a.transAxes,
        ha="center",
        fontsize=5.8,
        color=SLATE,
    )
    f.text(
        0.050,
        0.478,
        t("Allen mouse atlas  ·  100 μm voxels", "Allen 小鼠图谱  ·  100 μm 体素"),
        fontsize=6.4,
        color=SLATE,
    )
    for x, c, tt in [
        (0.051, AMBER, t("Thalamus", "丘脑")),
        (0.170, TEAL, t("Somatosensory cortex", "躯体感觉皮层")),
        (0.367, PURPLE, t("Motor area 2", "次级运动皮层")),
    ]:
        dotkey(f, x, 0.455, tt, c)
    f.text(
        0.561,
        0.851,
        t("b   Allocate and rank sources", "b   计算来源分布并排序"),
        fontsize=8.6,
        weight="bold",
    )
    a = ax(f, [0.557, 0.707, 0.138, 0.11])
    section(a, "TH")
    f.text(0.703, 0.791, t("Thalamic graft", "丘脑移植灶"), weight="bold", fontsize=7.6)
    f.text(
        0.703,
        0.764,
        t("Atlas parcel × coordinate uncertainty", "图谱分区 × 坐标不确定性"),
        fontsize=6.7,
        color=SLATE,
    )
    f.text(
        0.703,
        0.735,
        t("Same input and budget for each method", "模型与解剖对照使用相同输入和名额"),
        fontsize=6.7,
        color=SLATE,
    )
    weights = csv("ordinal/weights.csv").query("held=='full'").iloc[0]
    cols = ["q_distance", "q_mass", "q_enrichment"]
    labels = [
        t("Proximity", "邻近性"),
        t("Input mass", "传入量"),
        t("Lesion enrichment", "病灶特异富集"),
    ]
    a = ax(f, [0.567, 0.645, 0.396, 0.038])
    start = 0
    for k, co in zip(cols, [BLUE, TEAL, PURPLE]):
        w = weights[k]
        a.barh([0], [w], left=start, color=co, height=0.75)
        start += w
    a.set(xlim=(0, 1), ylim=(-0.5, 0.5))
    off(a)
    for i, (lbl, k, co) in enumerate(zip(labels, cols, [BLUE, TEAL, PURPLE])):
        f.text(
            0.565,
            0.616 - i * 0.029,
            f"{lbl}  {100 * weights[k]:.1f}%",
            fontsize=6.8,
            color=co,
            weight="bold",
        )
    f.text(
        0.565,
        0.492,
        t("Frozen shortlist  →  open endpoint tables", "冻结候选清单  →  打开实测结局表"),
        fontsize=8.2,
        weight="bold",
    )
    f.add_artist(
        Line2D([0.035, 0.966], [0.428, 0.428], lw=0.7, color=GRID, transform=f.transFigure)
    )
    f.text(
        0.035,
        0.394,
        t("c   Evaluate each experimental endpoint", "c   分别检验各实验的实测终点"),
        weight="bold",
        fontsize=8.5,
    )
    groups = [
        (
            0.040,
            t("Input tracing", "示踪来源"),
            t("20 hosts  /  3 donors", "20 个宿主 / 3 个供体"),
            t("Pooled traced neurons", "合并显示的示踪神经元数"),
            BLUE,
        ),
        (
            0.359,
            t("Site perturbation", "实际位点干预"),
            t("2 placements  /  1 donor", "2 个植入位置 / 1 个供体"),
            t("EdU-positive tumour cells at 24 h (%)", "激活后 24 小时 EdU 阳性肿瘤细胞（%）"),
            TEAL,
        ),
        (
            0.677,
            t("Tumour outcome", "肿瘤结局"),
            t("9 activated  /  11 vehicle", "9 只激活 / 11 只对照"),
            t("Survival probability in the RCAS model", "RCAS 模型中的生存概率"),
            AMBER,
        ),
    ]
    for x, g, h, j, cl in groups:
        f.text(x, 0.345, g, weight="bold", fontsize=10, color=cl)
        f.text(x, 0.308, h, fontsize=7.1, weight="bold")
        f.text(x, 0.280, j, fontsize=6.25, color=SLATE)
    # Miniatures are actual native counts, recipients and Kaplan–Meier observations.
    a = ax(f, [0.045, 0.072, 0.239, 0.170])
    h = csv("source-data/native/sun-author-counts.csv")
    ct = h.groupby("candidate").cells.sum().sort_values(ascending=False).head(5)
    a.bar(range(5), ct, color=BLUE, width=0.68)
    a.set(xticks=range(5), xticklabels=list(ct.index))
    a.tick_params(axis="x", labelrotation=24, labelsize=5.7)
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    a.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    a.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}")
    )
    a.tick_params(axis="y", labelsize=5.5, pad=1)
    a = ax(f, [0.376, 0.073, 0.226, 0.167])
    h = csv("source-data/specialist/pdx-observations.csv")
    for j, ((l, k), v) in enumerate(h[h.arm != "mock"].groupby(["placement", "arm"])):
        arr = v.proliferation.to_numpy()
        a.scatter(
            j + np.linspace(-0.16, 0.16, len(arr)), arr, s=9, color=TEAL if k == "PPN" else AMBER
        )
        a.hlines(arr.mean(), j - 0.25, j + 0.25, color=INK, lw=0.8)
    a.set(xticks=[0.5, 2.5], xticklabels=[t("Pons", "桥脑"), t("Thalamus", "丘脑")])
    a.set(ylim=(0, 42), yticks=[0, 20, 40])
    a.tick_params(axis="y", labelsize=5.5, pad=1)
    a = ax(f, [0.694, 0.073, 0.251, 0.167])
    h = csv("challenge/huang-survival-km.csv")
    for k, co in [("CNO", AMBER), ("Saline", SLATE)]:
        s = h[h.arm == k]
        a.step(np.r_[0, s.day], np.r_[1, s.survival], where="post", color=co, lw=1.55)
    a.set(xlim=(0, h.day.max() + 3), ylim=(-0.02, 1.04), xticks=[0, 60, 120], yticks=[0, 1])
    a.tick_params(axis="y", labelsize=5.5, pad=1)
    a.set_xlabel(t("Days", "天"), labelpad=0)
    finish(f, "framework-zh" if zh else "Fig1", True)
    plt.rcParams["font.family"] = "DejaVu Sans"


def diagnosis():
    f = canvas(
        "Why the fine-region winners were missed",
        "Three LN229 graft locations  ·  twenty tabulated source regions per location  ·  same reported cell line",
        5.65,
    )
    hi = csv("diagnosis/three-misses.csv").set_index("placement")
    for j, (loc, nick) in enumerate(
        zip(LOCS, ["Striatal graft", "Motor-cortex graft", "Thalamic graft"])
    ):
        x = 0.037 + j * 0.323
        f.text(x, 0.838, chr(97 + j) + "   " + nick, fontsize=8.6, weight="bold")
        a = ax(f, [x + 0.021, 0.613, 0.245, 0.209])
        section(a, loc)
        r = hi.loc[loc]
        f.text(
            x,
            0.593,
            f"Observed   {r.measured}   {100 * r.measured_best:.1f}%",
            fontsize=8,
            color=TEAL,
            weight="bold",
        )
        f.text(
            x,
            0.560,
            f"First choice   {r.AI}   {100 * r.measured_selected:.1f}%",
            fontsize=7.1,
            color=AMBER,
        )
    f.add_artist(
        Line2D([0.035, 0.968], [0.519, 0.519], linewidth=0.7, color=GRID, transform=f.transFigure)
    )
    a = ax(f, [0.163, 0.105, 0.255, 0.319])
    tag(a, "d", "What raised the wrong score?", 1.135)
    allc = csv("diagnosis/exact-feature-contributions.csv")
    keys = list(allc[allc.placement == "CP"].feature)
    nice = {
        "direct": "Direct",
        "two_step": "Two-step",
        "three_step": "Three-step",
        "reverse": "Reverse",
        "similarity": "Fingerprint",
        "centrality": "Centrality",
        "negative_distance": "Proximity",
        "log_source_volume": "Volume",
        "same_division": "Same division",
        "hierarchy": "Hierarchy",
        "cosine": "Fingerprint",
        "source_volume": "Volume",
        "hierarchy_similarity": "Hierarchy",
    }
    mat = allc.pivot(index="feature", columns="placement", values="signed_gap_contribution").loc[
        keys, LOCS
    ]
    h = a.imshow(
        mat, aspect="auto", cmap="PuOr_r", norm=TwoSlopeNorm(vcenter=0, vmin=-2.5, vmax=2.5)
    )
    a.set(
        yticks=range(len(keys)),
        yticklabels=[nice.get(x, x.replace("_", " ").capitalize()) for x in keys],
        xticks=range(3),
        xticklabels=["CP", "M1", "TH"],
    )
    a.tick_params(length=0, labelsize=6.0)
    a.spines[["left", "bottom"]].set_visible(False)
    for j, k in enumerate(LOCS):
        i = keys.index(hi.loc[k, "biggest_gap_channel"])
        v = mat.iloc[i, j]
        a.text(
            j,
            i,
            f"{v:+.2f}",
            ha="center",
            va="center",
            fontsize=5.9,
            color="white" if abs(v) > 1.7 else INK,
            fontweight="bold",
        )
    c = f.colorbar(
        h, cax=ax(f, [0.193, 0.047, 0.192, 0.014]), orientation="horizontal", ticks=[-2, 0, 2]
    )
    c.ax.tick_params(labelsize=5.5)
    c.outline.set_visible(False)
    a = ax(f, [0.549, 0.132, 0.402, 0.285])
    tag(a, "e", "Rank of the measured winner", 1.20)
    v = csv("results/location-holdouts.csv")
    o = csv("ordinal/held-locations.csv").set_index("placement")
    xs = np.arange(6)
    for loc, c, mark in zip(LOCS, [BLUE, PURPLE, TEAL], ["s", "o", "D"]):

        def get(var, m):
            geometry = "parcel" if var == "pooled hierarchy" else "coord"
            subset = v[
                (v.variant == var)
                & (v.geometry == geometry)
                & (v.method == m)
                & (v.placement == loc)
            ]
            return int(subset.winner_rank.item())

        vv = [
            hi.loc[loc, "measured_winner_rank"],
            get("pooled hierarchy", "mixture"),
            get("localized hierarchy", "mixture"),
            get("combined held location", "mixture"),
            o.loc[loc, "winner_rank"],
            get("combined held location", "nearest"),
        ]
        a.plot(
            xs,
            vv,
            marker=mark,
            ms=4.4,
            lw=1.25,
            color=c,
            label={"CP": "Striatum", "MOp": "Motor", "TH": "Thalamus"}[loc],
        )
    a.set(
        xticks=xs,
        xticklabels=[
            "Old",
            "Parcel\nmass",
            "Local\nseed",
            "Held\nmass",
            "Held\nordinal",
            "Nearest",
        ],
        ylim=(18, 0.2),
        yticks=[1, 5, 10, 15],
        ylabel="Rank (1 = best)",
        xlim=(-0.15, 5.15),
    )
    a.tick_params(axis="x", labelsize=6.0)
    clean(a)
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.47, -0.38),
        ncol=3,
        frameon=False,
        columnspacing=0.7,
        handlelength=1,
    )
    finish(f, "Fig2")


def switches():
    f = canvas(
        "Anatomical transfer under matched nomination budgets",
        "Reversals withhold both fine profiles. Shortlists withhold one. All three placements share the LN229 line.",
        5.7,
    )
    g = csv("results/strict-joint-methods.csv")
    names = ["old", "mass", "amended", "nearest", "contact", "direct"]
    labels = ["Old", "Mass", "Ordinal", "Nearest", "Contact", "Direct"]
    a = ax(f, [0.171, 0.114, 0.371, 0.647])
    tag(a, "a", "All stringent reversals", 1.12)
    arr = g[names].to_numpy()
    a.imshow(
        arr,
        aspect="auto",
        cmap=ListedColormap(["#cd845c", "#e0e7e9", "#237e80"]),
        vmin=-1.5,
        vmax=1.5,
    )
    for i in range(len(g)):
        for j in range(len(names)):
            a.text(
                j,
                i,
                {1: "+", 0: "·", -1: "×"}[arr[i, j]],
                ha="center",
                va="center",
                fontsize=6.2,
                color="white" if arr[i, j] != 0 else SLATE,
                weight="bold",
            )
        if i and g.held.iloc[i] != g.held.iloc[i - 1]:
            a.axhline(i - 0.5, color="white", lw=2.3)
    a.set(yticks=range(len(g)), yticklabels=g.A + " / " + g.B, xticks=range(6), xticklabels=labels)
    a.tick_params(length=0, labelsize=6.0)
    a.spines[["left", "bottom"]].set_visible(False)
    for j, (_, ss) in enumerate(g.groupby("held", sort=False)):
        i = ss.index[0]
        k = ss.index[-1]
        txt = ss.held.iloc[0].replace("MOp", "M1").replace("/", "–")
        f.text(
            0.025,
            0.761 - 0.647 * ((i + k + 1) / 2) / 17,
            txt,
            rotation=90,
            ha="center",
            va="center",
            fontsize=6,
            color=SLATE,
        )
    f.text(0.067, 0.044, "+  Both orders correct", fontsize=6.25, color=TEAL)
    f.text(0.245, 0.044, "·  No switch", fontsize=6.25, color=SLATE)
    f.text(0.364, 0.044, "×  Switch reversed", fontsize=6.25, color=AMBER)
    a = ax(f, [0.676, 0.535, 0.278, 0.219])
    tag(a, "b", "Recovery at both sites", 1.38)
    core = ["old", "mass", "amended", "nearest"]
    hits = (g[core] == 1).sum()
    yy = np.arange(4)
    a.barh(yy, hits, color=[MUTED, PURPLE, TEAL, BLUE], height=0.56)
    a.set(
        yticks=yy,
        yticklabels=["Old", "Mass", "Ordinal", "Nearest"],
        xticks=[0, 5, 10, 15, 17],
        xlim=(0, 18),
        ylim=(3.6, -0.6),
    )
    clean(a, "x")
    for y, val in enumerate(hits):
        a.text(val + 0.4, y, str(val), fontsize=6.6, va="center", weight="bold")
    a.set_xlabel("Correct reversals / 17")
    a = ax(f, [0.666, 0.131, 0.294, 0.204])
    tag(a, "c", "Where the two rules differ", 1.28)
    q = pd.crosstab(g.amended.eq(1), g.nearest.eq(1)).reindex(
        index=[True, False], columns=[True, False], fill_value=0
    )
    a.imshow(
        q,
        aspect="auto",
        cmap=mc.LinearSegmentedColormap.from_list("truth", ["#edf5f3", "#318684"]),
        vmin=0,
        vmax=max(9, q.to_numpy().max()),
    )
    for i in range(2):
        for j in range(2):
            a.text(
                j,
                i,
                str(q.iloc[i, j]),
                ha="center",
                va="center",
                weight="bold",
                fontsize=13,
                color="white" if q.iloc[i, j] >= 7 else INK,
            )
    a.set(
        xticks=[0, 1],
        xticklabels=["Nearest ✓", "Nearest missed"],
        yticks=[0, 1],
        yticklabels=["Ordinal ✓", "Ordinal\nmissed"],
    )
    a.tick_params(length=0, labelsize=6.0)
    a.spines[["left", "bottom"]].set_visible(False)
    f.text(0.647, 0.044, "Shared pairs from one experimental line.", fontsize=6.2, color=SLATE)
    from review_figure import add_budget_panel

    add_budget_panel(f)
    finish(f, "Fig3")


if __name__ == "__main__":
    framework()
    framework(True)
    diagnosis()
    switches()
