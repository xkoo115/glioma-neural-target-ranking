"""Recover the published prehabilitation volume pairs and intervals from their source tables."""

from lxml import etree as E
import pdfplumber
import pandas as pd
from paths import DATA, WORK


def main():
    xml = E.parse(str(DATA / "boccuni.xml"))
    rows = [
        [" ".join("".join(cell.itertext()).split()) for cell in r.xpath("./td|./th")]
        for r in xml.xpath("//table-wrap[1]//tr")
    ]

    def row(starts):
        return next(r[1:11] for r in rows if r and r[0].startswith(starts))

    treatments = row("Total days NICP")
    days = row("Days in between first MRI")
    with pdfplumber.open(DATA / "boccuni-si.pdf", pages=[4]) as p:
        tbl = p.pages[0].extract_tables()[0]

    def value_row(prefix):
        fmt = lambda v: "".join(str(v).lower().split())
        return [
            int(fmt(v)) / 1000 for v in next(r[1:11] for r in tbl if fmt(r[0]).startswith(prefix))
        ]

    before, after = value_row("tumorsize(pre"), value_row("tumorsize(post")
    frame = pd.DataFrame(
        {
            "case_number": range(1, 11),
            "baseline_ml": before,
            "followup_ml": after,
            "days_between_mri": days,
            "treatment_days": treatments,
        }
    )
    frame["change_ml"] = frame.followup_ml - frame.baseline_ml
    frame["relative_change_percent"] = 100 * frame.change_ml / frame.baseline_ml
    # Four cases met the paper's focal glioma/site linkage restriction. Preserve the complete underlying ten-case table locally.
    frame["in_focal_glioma_display"] = frame.case_number.isin([3, 5, 7, 9])
    out = WORK / "clinical"
    out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out / "published-volumes.csv", index=False)


if __name__ == "__main__":
    main()
