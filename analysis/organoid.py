"""Link primary human tumours to measured neural microenvironment perturbations (Tables S1/S4/S5)."""

from collections import Counter
from pathlib import Path
import json

import openpyxl
import pandas as pd

from paths import DATA as SOURCES, WORK

RESULTS = V = WORK / "organoid"
DONORS = {"KP41", "KP43", "KP45"}
CONDITIONS = {"CD99", "MDK", "NCAM1", "PTPRZ1", "SCRAM", "Pt"}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    book = openpyxl.load_workbook(SOURCES / "ge-tables.xlsx", read_only=True, data_only=True)
    clinical = {
        r[1]: {"registry_alias": f"LB{r[0]}", "clinical_sampling": r[4]}
        for r in book["Table S1"].iter_rows(min_row=3, values_only=True)
        if r[1] in DONORS
    }
    assert set(clinical) == DONORS
    metrics = {
        r[0]: int(r[2]) for r in book["Table S4 "].iter_rows(min_row=3, values_only=True) if r[0]
    }
    assert set(metrics) == {f"{d}_{a}" for d in DONORS for a in CONDITIONS}

    reader = book["Table S5"].iter_rows(min_row=2, values_only=True)
    header = next(reader)
    positions = [
        header.index(n) for n in ["orig.ident", "Sample", "Condition", "TvsN", "predicted.id"]
    ]
    counts = Counter()
    cycling_score_sum = Counter()
    score_index = header.index("prediction.score.Cycling")
    cell_ids = set()
    for row in reader:
        if row[0] in cell_ids:
            raise ValueError(f"Duplicate cell identifier {row[0]}")
        cell_ids.add(row[0])
        key = tuple(row[k] for k in positions)
        score = float(row[score_index])
        assert 0 <= score <= 1.000001
        counts[key] += 1
        cycling_score_sum[key] += score
    records = [
        {
            **dict(zip(["orig_ident", "sample", "condition", "TvsN", "cell_state"], k)),
            "n": v,
            "cycling_score_sum": cycling_score_sum[k],
        }
        for k, v in counts.items()
    ]
    all_counts = pd.DataFrame(records)
    all_counts.sort_values(["sample", "TvsN", "cell_state"]).to_csv(
        RESULTS / "primary-organoid-source-counts.csv", index=False
    )
    print(
        "Raw sample labels:",
        all_counts[["orig_ident", "sample", "condition", "TvsN"]]
        .drop_duplicates()
        .to_string(index=False),
    )
    assert len(cell_ids) == 84236
    rows = []
    for src, estimate in sorted(metrics.items()):
        donor, target = src.split("_")
        # orig.ident is the source table's underscore library name; the second field is the authors' sample label.
        subset = all_counts[all_counts.orig_ident == src]
        assert len(subset), src
        classified = subset[subset.TvsN == "T"].groupby("cell_state").n.sum()
        assert len(classified), src
        rows.append(
            {
                "donor": donor,
                **clinical[donor],
                "condition": target,
                "library_S4": src,
                "S5_sample": "|".join(sorted(set(subset["sample"]))),
                "S5_condition": "|".join(sorted(set(subset["condition"]))),
                "sample_role": "primary human tumour before ex vivo interventions"
                if target == "Pt"
                else "scrambled organoid control"
                if target == "SCRAM"
                else "perturbed neural microenvironment",
                "library_estimated_cells_S4": estimate,
                "all_QC_cells_S5": int(subset.n.sum()),
                "tumour_cells_S5": int(classified.sum()),
                "author_Cycling_cells": int(classified.get("Cycling", 0)),
                "author_Cycling_pct": 100 * classified.get("Cycling", 0) / classified.sum(),
                "mean_Cycling_annotation_score": subset.loc[
                    subset.TvsN == "T", "cycling_score_sum"
                ].sum()
                / classified.sum(),
            }
        )
    out = pd.DataFrame(rows)
    assert len(out) == 18 and out.all_QC_cells_S5.sum() == len(cell_ids)
    controls = out.query("condition == 'SCRAM'").set_index("donor")
    derivatives = out.query("condition != 'Pt'").copy()
    derivatives["Cycling_pct_minus_own_control_pp"] = [
        r.author_Cycling_pct - controls.at[r.donor, "author_Cycling_pct"]
        for r in derivatives.itertuples()
    ]
    primaries = out.query("condition == 'Pt'").copy()
    out.to_csv(RESULTS / "primary-organoid-donor-arms.csv", index=False)
    primaries.to_csv(RESULTS / "primary-organoid-preintervention-features.csv", index=False)
    derivatives.to_csv(RESULTS / "primary-organoid-outcomes.csv", index=False)
    active = out[out.condition.isin(CONDITIONS - {"Pt", "SCRAM"})]
    cycling = active.pivot(index="donor", columns="condition", values="author_Cycling_pct")
    soft = active.pivot(index="donor", columns="condition", values="mean_Cycling_annotation_score")
    fixed = cycling.mean().idxmin()
    comparison = []
    for donor in cycling.index:
        observed = cycling.loc[donor].idxmin()
        held = cycling.drop(index=donor).mean().idxmin()
        comparison.append(
            {
                "donor": donor,
                "descriptive_observed_min_target": observed,
                "observed_min_pct": cycling.at[donor, observed],
                "full_panel_best_fixed_target": fixed,
                "full_panel_best_fixed_pct": cycling.at[donor, fixed],
                "fixed_chosen_only_from_other_donors": held,
                "held_out_fixed_pct": cycling.at[donor, held],
                "held_out_fixed_minus_observed_min_pp": cycling.at[donor, held]
                - cycling.at[donor, observed],
                "separation_from_second_lowest_pp": cycling.loc[donor].nsmallest(2).diff().iloc[-1],
                "sensitivity_lowest_mean_annotation_score_target": soft.loc[donor].idxmin(),
            }
        )
    pd.DataFrame(comparison).to_csv(RESULTS / "primary-organoid-donor-choice.csv", index=False)
    summary = {
        "matched_donors": sorted(DONORS),
        "libraries_per_donor": len(CONDITIONS),
        "preintervention_samples": len(primaries),
        "active_conditions_per_donor": 4,
        "distinct_neural_sites": 0,
        "all_QC_cells_including_primary": len(cell_ids),
        "source_columns_used_for_cycle_count": ["TvsN=T", "predicted.id=Cycling"],
    }
    (V / "primary-organoid-checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        out.pivot(index="donor", columns="condition", values="author_Cycling_pct")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
