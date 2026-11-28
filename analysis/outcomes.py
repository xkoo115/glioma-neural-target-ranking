"""Join frozen nominations to homogeneous, source-labelled experimental outcomes."""

import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import chi2

from paths import DATA, WORK as ROOT, validate_receipt, file_id
from chart_readings import optional_results

OUT = ROOT / "challenge"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, t):
    pd.DataFrame(t).to_csv(OUT / name, index=False, float_format="%.12g")


def jwrite(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def km(t):
    out = []
    riskdiff = 0.0
    var = 0.0
    arms = sorted(t.arm.unique())
    for tm in sorted(t.days.unique()):
        at = t[t.days >= tm]
        ev = t[(t.days == tm) & (t.event == 1)]
        n = len(at)
        n1 = sum(at.arm == arms[0])
        e = len(ev)
        riskdiff += sum(ev.arm == arms[0]) - e * n1 / n
        if n > 1:
            var += n1 * (n - n1) * e * (n - e) / (n * n * (n - 1))
    for arm, g in t.groupby("arm"):
        surv = 1.0
        for day in sorted(g.days.unique()):
            n = sum(g.days >= day)
            events = sum((g.days == day) & (g.event == 1))
            cens = sum((g.days == day) & (g.event == 0))
            surv *= 1 - events / n
            out.append(dict(arm=arm, day=day, risk=n, events=events, censored=cens, survival=surv))
    steps = pd.DataFrame(out)
    med = steps[steps.survival <= 0.5].groupby("arm").day.min().to_dict()
    return steps, {str(k): int(v) for k, v in med.items()}, float(chi2.sf(riskdiff**2 / var, 1))


def run():
    validate_receipt(OUT / "case-menu-lock.json")
    called = pd.read_csv(OUT / "calls-before-outcome-join.csv")
    calls = called.query("rank==1").pivot(index="case", columns="policy", values="candidate")
    src = DATA
    iue = src / "Huang-Fig1.xlsx"
    er = src / "Huang-Source_Data_Extended_Data_Fig._1.xlsx"
    s = pd.read_excel(iue, sheet_name="Figure 1E")
    assert s.columns[6].lower() == "infiltration"
    obs = []
    for i, c in enumerate(s.columns[:4]):
        for k, v in s[c].iloc[:9].dropna().items():
            obs.append(
                dict(
                    side=["ipsi", "contra"][i // 2],
                    arm=["vehicle", "activation"][i % 2],
                    infiltration=float(v),
                    cell=f"{chr(65 + i)}{k + 2}",
                )
            )
    d = pd.DataFrame(obs)
    save("huang-invasion-points.csv", d)
    rng = np.random.default_rng(20261128)
    group = {}
    boots = {}
    sizes = []
    for k, g in d.groupby(["side", "arm"]):
        v = g.infiltration.to_numpy()
        group[k] = v.mean()
        boots[k] = rng.choice(v, (50000, len(v)), replace=True).mean(1)
        sizes.append(len(v))
    assert sorted(sizes) == [5, 5, 7, 9]
    differences = []
    arrs = {}
    for side in ["ipsi", "contra"]:
        arrs[side] = boots[side, "activation"] - boots[side, "vehicle"]
        differences.append(
            dict(
                contrast=side,
                value=group[side, "activation"] - group[side, "vehicle"],
                lo=np.quantile(arrs[side], 0.025),
                hi=np.quantile(arrs[side], 0.975),
            )
        )
    diff = differences[1]["value"] - differences[0]["value"]
    b = arrs["contra"] - arrs["ipsi"]
    differences.append(
        dict(
            contrast="contra minus ipsi",
            value=diff,
            lo=np.quantile(b, 0.025),
            hi=np.quantile(b, 0.975),
        )
    )
    save("huang-invasion-contrasts.csv", differences)
    s = pd.read_excel(er, sheet_name="Ex Fig 1A")
    obs = []
    for k, r in s.iterrows():
        matched = [c for c in ["CNO", "Saline"] if pd.notna(r[c])]
        if not matched:
            continue
        assert len(matched) == 1
        arm = matched[0]
        obs.append(dict(arm=arm, days=int(r.days), event=int(r[arm]), source_row=k + 2))
    os = pd.DataFrame(obs)
    assert os.groupby("arm").size().to_dict() == {"CNO": 9, "Saline": 11}
    save("huang-survival-events.csv", os)
    steps, med, p = km(os)
    save("huang-survival-km.csv", steps)
    assert os[os.event == 0].days.min() > 90
    restricted = []
    for tau in [30, 60, 90]:
        a, v = [np.minimum(os[os.arm == c].days.to_numpy(), tau) for c in ["CNO", "Saline"]]
        delta = a.mean() - v.mean()
        pooled = np.r_[a, v]
        ix = np.array(list(combinations(range(len(pooled)), len(a))), dtype=np.int16)
        sums = pooled[ix].sum(1)
        perms = sums / len(a) - (pooled.sum() - sums) / len(v)
        bs = rng.choice(a, (50000, len(a))).mean(1) - rng.choice(v, (50000, len(v))).mean(1)
        restricted.append(
            dict(
                tau=tau,
                rmst_AI_contra=a.mean(),
                rmst_vehicle=v.mean(),
                difference_vs_vehicle=delta,
                bs_low=np.quantile(bs, 0.025),
                bs_high=np.quantile(bs, 0.975),
                permutation_p=np.mean(np.abs(perms) >= abs(delta) - 1.0e-10),
                assignments=len(ix),
                AI_minus_unobserved_ipsi_low=a.mean() - tau,
                AI_minus_unobserved_ipsi_high=a.mean(),
            )
        )
    save("huang-restricted-survival.csv", restricted)
    qpp, raphe = optional_results(DATA, OUT)
    seiz = src / "41467_2025_66226_MOESM7_ESM.xlsx"
    z = pd.read_excel(seiz, sheet_name="Figure 4", header=None)
    sz = []
    for j, tm in enumerate([7, 14, 21], 1):
        assert str(tm) in z.iloc[1, j]
        for i, v in z.iloc[2:11, j].dropna().items():
            sz.append(dict(day=tm, size=float(v), cell=f"{chr(65 + j)}{i + 1}"))
    sz = pd.DataFrame(sz)
    assert list(sz.groupby("day").size()) == [3, 7, 9]
    save("seizure-native-size.csv", sz)
    per = src / "41467_2025_60074_MOESM10_ESM.xlsx"
    z = pd.read_excel(per, sheet_name="Fig. 5c", header=2).rename(
        columns={"mouse.id": "mouse", "treatment.group": "arm", "time": "days", "status": "event"}
    )
    assert z.mouse.is_unique and z["tumor.cells.injected"].nunique() == 1
    save("perampanel-native-os.csv", z)
    ps, pm, pp = km(z)
    save("perampanel-km.csv", ps)
    tetz = src / "tetz-original.xlsx"
    z = pd.read_excel(tetz, sheet_name="Portion_contralateral_Fig5")
    ta = []
    for c, case in zip(z, ["Tetz_cortex", "Tetz_striatum"]):
        for k, v in z[c].dropna().items():
            truth = "ipsi_brain" if v < 0.5 else "contra_brain" if v > 0.5 else "tie"
            ta.append(
                dict(
                    case=case,
                    source_column=c,
                    source_row=k + 2,
                    contra_fraction=v,
                    observed=truth,
                    amended=calls.loc[case, "amended"],
                    nearest=calls.loc[case, "nearest_site"],
                )
            )
    ta = pd.DataFrame(ta)
    save("tetz-native-hemispheres.csv", ta)
    # Each block shares disease, population, programme and clock. Vehicles never populate an active-site column.
    arms = []

    def enter(case, endpoint, time, native, secure, matched, role, measure, values):
        for site, value in values.items():
            arms.append(
                dict(
                    case=case,
                    endpoint=endpoint,
                    window=time,
                    native=native,
                    site_key_secure=secure,
                    comparable_neural_programme=matched,
                    role=role,
                    measure=measure,
                    site=site,
                    value=value,
                )
            )

    for cid in ["QPP_full", "QPP_homologues"]:
        if "burden" in qpp:
            enter(
                cid,
                "burden",
                "21 d",
                False,
                True,
                True,
                "primary",
                "day-21 group mean photon flux (million)",
                qpp["burden"],
            )
        if "survival" in qpp:
            enter(
                cid,
                "survival",
                "overall",
                False,
                True,
                True,
                "primary",
                "plotted median days",
                qpp["survival"],
            )
    enter(
        "Huang_IUE",
        "invasion",
        "postnatal day 30",
        True,
        True,
        True,
        "secondary",
        "difference vs side-matched vehicle in sampled sections with tumour in contralateral cortex, pp",
        {"local_ipsi": differences[0]["value"], "local_contra": differences[1]["value"]},
    )
    for cid in ["Huang_RCAS", "Huang_RCAS_full"]:
        enter(
            cid,
            "survival",
            "90 d",
            True,
            True,
            True,
            "primary",
            "restricted mean survival, days",
            {
                "local_contra": restricted[-1]["rmst_AI_contra"],
                "vehicle": restricted[-1]["rmst_vehicle"],
            },
        )
    if raphe is not None:
        enter(
            "raphe_pontine",
            "survival",
            "56 d",
            False,
            False,
            True,
            "primary",
            "curve-based restricted mean days",
            raphe.rmst_56.to_dict(),
        )
    pdx = pd.read_csv(ROOT / "specialist/pdx-native-animals.csv")
    for loc, t in pdx.groupby("placement"):
        enter(
            "PPN_LDT_" + ("pontine" if loc == "pons" else "thalamic"),
            "proliferation",
            "24 h",
            True,
            True,
            True,
            "secondary",
            "EdU-positive percentage",
            t.groupby("arm").proliferation.mean().to_dict(),
        )
    aa = pd.DataFrame(arms)
    save("site-outcome-arms.csv", aa)
    records = []
    for key, g in aa.groupby(["case", "endpoint", "window"], sort=False):
        cid, endpoint, window = key
        r = g.iloc[0]
        vals = g.set_index("site").value
        for model in ["mass", "amended"]:
            for comparator in ["nearest_site", "direct_driver", "distance_driver", "local_contact"]:
                a = calls.loc[cid, model] if cid in calls.index else None
                b = calls.loc[cid, comparator] if cid in calls.index else None
                ai_observed = a in vals and np.isfinite(vals[a])
                rule_observed = b in vals and np.isfinite(vals[b])
                two = bool(a != b and ai_observed and rule_observed)
                known = bool(
                    two and r.native and r.site_key_secure and r.comparable_neural_programme
                )
                dlt = (vals[a] - vals[b]) if two else np.nan
                wins = "unresolved"
                if known and dlt != 0:
                    wins = "model" if (dlt > 0) == (endpoint == "survival") else "comparator"
                elif known:
                    wins = "tie"
                records.append(
                    dict(
                        case=cid,
                        endpoint=endpoint,
                        window=window,
                        model=model,
                        comparator=comparator,
                        ai=a,
                        rule=b,
                        ai_observed=ai_observed,
                        rule_observed=rule_observed,
                        two_distinct_observed=two,
                        native=bool(r.native),
                        site_key_secure=bool(r.site_key_secure),
                        role=r.role,
                        delta_AI_minus_rule=dlt,
                        native_adjudication=known,
                        native_primary_adjudication=known and r.role == "primary",
                        support=wins,
                    )
                )
    ledger = pd.DataFrame(records)
    save("therapy-verdict.csv", ledger)
    files = {file_id(k): sha(k) for k in [iue, er, tetz, per, seiz]}
    jwrite(
        "endpoint-check.json",
        dict(
            source_sha256=files,
            huang_logrank_p=p,
            huang_medians=med,
            huang_interaction_pp=diff,
            raphe_graph_median_difference=None
            if raphe is None
            else float(raphe.loc["DR", "median"] - raphe.loc["MR", "median"]),
            raphe_graph_rmst_difference=None
            if raphe is None
            else float(raphe.loc["DR", "rmst_56"] - raphe.loc["MR", "rmst_56"]),
            perampanel_medians=pm,
            perampanel_logrank_p=pp,
            seizure_groups={str(k): float(v) for k, v in sz.groupby("day")["size"].mean().items()},
            tetz_n=len(ta),
            tetz_amended_correct=int(sum(ta.observed == ta.amended)),
            tetz_nearest_correct=int(sum(ta.observed == ta.nearest)),
            optional_chart_panels={"QPP": sorted(qpp), "raphe": raphe is not None},
            primary_eligible=int(
                ledger.query(
                    "model=='amended' and comparator=='nearest_site'"
                ).native_primary_adjudication.sum()
            ),
        ),
    )
    print((OUT / "endpoint-check.json").read_text())
    print(pd.DataFrame(restricted).round(3).to_string(index=False))


if __name__ == "__main__":
    run()
