"""Extract the two distinct channels of the Sun tracing figure, with audit coordinates."""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from paths import DATA as S, WORK

R = WORK / "heatmap"
SITES = {"S1": "SSp", "M1": "MOp", "RSP": "RSP", "HIP": "HIP"}
GROUPS = [
    (
        "isocortex",
        119,
        651,
        "AId AIp AIv ORBl ORBvl MOp MOs SSp SSs VISC VISa VISal VISam VISrl VISp VISpm VISl AUDp AUDv AUDpo AUDd ACAd ACAv RSPagl RSPv RSPd ECT PL TEa PERI GU ILA",
    ),
    ("subplate", 662, 713, "BLAp CLA EP"),
    ("olfactory", 726, 777, "AON PIR TTd"),
    ("hippocampal", 789, 841, "CA1 CA3 DG"),
    ("retrohippocampal", 852, 937, "ENTl ProS SUB POST PRE"),
    ("striatal_pallidal", 949, 1115, "LSr MEA CP ACB FS MS NDB GPe GPi SI"),
    (
        "thalamus",
        1127,
        1460,
        "LD PO SPA VM VPMpc RE AMd Eth MD MG VAL VPL AD AV LP AMv CL SMT VPM RT",
    ),
    ("hypothalamus", 1472, 1606, "TU MM SUM LHA STN DMH MPO PH"),
    ("midbrain_hindbrain", 1618, 1769, "MRN VTA IF PAG APN SNr PRNr DR PPN"),
]
DONORS = ["UP-10072"] * 3 + ["UP-9096", "UP-9121"]


def locally(im, x, y):
    return np.median(im[y - 1 : y + 2, x - 1 : x + 2].reshape(-1, 3), axis=0)


def extract():
    R.mkdir(exist_ok=True, parents=True)
    im = np.asarray(Image.open(S / "sun-fig2.png").convert("RGB")).astype(float)
    assert im.shape == (2334, 1784, 3)
    key = im[1070:1077, 278:342].mean(axis=0)
    rec = []
    for hemi, tops in [("ipsi", [1089, 1168, 1248, 1327]), ("contra", [1409, 1489, 1568, 1648])]:
        for placement, top in zip(SITES, tops):
            for i, donor in enumerate(DONORS):
                y = round(top + 2 + (i + 0.5) * 71 / 5)
                for fam, left, right, names in GROUPS:
                    names = names.split()
                    for j, src in enumerate(names):
                        x = round(left + 1 + (j + 0.5) * (right - left - 1) / len(names))
                        readings = []
                        for dx, dy in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]:
                            rgb = locally(im, x + dx, y + dy)
                            readings.append(
                                -1
                                if np.ptp(rgb) < 35
                                else int(np.argmin(np.linalg.norm(key - rgb, axis=1)))
                            )
                        rec.append(
                            dict(
                                host=f"{placement}-{i + 1}",
                                placement=placement,
                                donor=donor,
                                side=hemi,
                                family=fam,
                                source=src,
                                x=x,
                                y=y,
                                low=min(readings),
                                high=max(readings),
                            )
                        )
    df = pd.DataFrame(rec)
    assert not df.duplicated(["host", "side", "source"]).any() and df.host.nunique() == 20
    df.to_csv(R / "sun-inputs.csv", index=False)
    # Fig. 2f is a separate starter-cell channel; it was not collected at the clinical pre-treatment decision time.
    rows = []
    for placement, top in zip(SITES, [1927, 1997, 2067, 2137]):
        for i, donor in enumerate(DONORS):
            y = round(top + 2 + (i + 0.5) * 64 / 5)
            for left, right, labels in [
                (121, 279, "MOp MOs SSp VISam ACAd ACAv RSPd RSPv RSPagl"),
                (286, 392, "CA1 DG CA3 SUB CP cc"),
            ]:
                names = labels.split()
                for j, src in enumerate(names):
                    x = round(left + 1 + (j + 0.5) * (right - left - 1) / len(names))
                    readings = [
                        np.ptp(locally(im, x + dx, y + dy)) > 35
                        for dx, dy in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]
                    ]
                    rows.append(
                        dict(
                            host=f"{placement}-{i + 1}",
                            placement=placement,
                            donor=donor,
                            parcel=src,
                            x=x,
                            y=y,
                            positive=all(readings),
                        )
                    )
    pd.DataFrame(rows).to_csv(R / "starter-footprints.csv", index=False)


if __name__ == "__main__":
    extract()
