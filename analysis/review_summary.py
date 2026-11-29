"""Keep paired outcomes and candidate costs stratified by study, resolution, side and fit."""

import numpy as np
import pandas as pd


def summarize(directory):
    frame = pd.read_csv(directory / "adjudication.csv", dtype={"budget": str})
    frame["variant"] = np.where(
        frame.fit.eq("CP/MOp/TH"), "omit all fine labels", "primary fit"
    )
    fields = ["study", "family", "side", "scope", "variant", "budget"]
    pairs = []
    for keys, x in frame.groupby(fields):
        units = ["panel", "lesion", "donor"]
        p = x.pivot(index=units, columns="method", values="reported_status")
        decisions = x[x.method == "ai"].set_index(units)
        a, n = p.ai, p.nearest
        both = (a == "hit") & (n == "hit")
        ai_only = (a == "hit") & (n == "miss")
        nearest_only = (a == "miss") & (n == "hit")
        neither = (a == "miss") & (n == "miss")
        row = dict(zip(fields, keys))
        row.update(
            profiles=len(p),
            both=int(both.sum()),
            ai_only=int(ai_only.sum()),
            nearest_only=int(nearest_only.sum()),
            neither=int(neither.sum()),
            unresolved=int((~(both | ai_only | nearest_only | neither)).sum()),
            saturated_profiles=int(decisions.saturated.sum()),
            referred=int(decisions.referred.sum()),
            displayed_per_policy=int(decisions.slots.sum()),
        )
        if keys[-1] == "triage":
            row.update(
                combined_hits=int((p.combined == "hit").sum()),
                combined_misses=int((p.combined == "miss").sum()),
                combined_unresolved=int((p.combined == "unresolved").sum()),
                automatic_combined_misses=int(
                    ((p.combined == "miss") & ~decisions.referred).sum()
                ),
                manual_candidate_slots=int(
                    decisions.loc[decisions.referred, "slots"].sum()
                ),
            )
        pairs.append(row)
    pd.DataFrame(pairs).to_csv(directory / "paired-summary.csv", index=False)
