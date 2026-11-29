"""Inspect public study records for the site and time keys required to compare active interventions."""

import hashlib
import json
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

import openpyxl
import pandas as pd
import requests

from ordinal import Ordinal, COL
from paths import DATA, WORK
from resolution import policy_order

S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
DOI = "10.1093/neuonc/noag189.187"


def get(url, **params):
    r = requests.get(url, params=params or None, timeout=(10, 45))
    r.raise_for_status()
    return r.content


def list_files(pmc):
    tree = ET.fromstring(get(S3, **{"list-type": "2", "prefix": pmc + "."}))
    if tree.findtext("{*}IsTruncated") != "false":
        raise ValueError("Archive listing needs pagination")
    return [n.text for n in tree.findall(".//{*}Key")]


def cortical_pair():
    model = Ordinal()
    atlas = model.atlas
    ch, rec = atlas.channels("Isocortex")
    rows = []
    for name in ["DR", "LC"]:
        v = atlas.candidate(ch, rec, name, "both")
        if v is not None:
            rows.append(dict(candidate=name, side="both", **v))
    available = {r["candidate"] for r in rows}
    result = {
        "lesion": "Isocortex",
        "menu": ["DR", "LC"],
        "supported": sorted(available),
        "unavailable": sorted({"DR", "LC"} - available),
        "pair_rankable": len(rows) == 2,
    }
    if len(rows) == 2:
        f = model.features(pd.DataFrame(rows))
        w = (
            pd.read_csv(WORK / "ordinal/weights.csv")
            .set_index("held")
            .loc["full", COL]
            .to_numpy(float)
        )
        f["ordinal"] = f[COL].to_numpy() @ w
        result["orders"] = {
            policy + "_" + action: policy_order(f, policy, action).candidate.tolist()
            for policy, action in [
                ("ordinal", "activate"),
                ("ordinal", "inhibit"),
                ("nearest", "inhibit"),
            ]
        }
    return result


def main():
    dest = WORK / "site-keys"
    dest.mkdir(parents=True, exist_ok=True)
    baseline = cortical_pair()
    (dest / "cortical-baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
    files = {
        pmc: list_files(pmc) for pmc in ["PMC12396346", "PMC12715541", "PMC11648874"]
    }
    xml_name = next(k for k in files["PMC12715541"] if k.endswith(".xml"))
    xml = get(urljoin(S3, xml_name))
    doc = ET.fromstring(xml)
    fig = next(
        f
        for f in doc.iter("fig")
        if (f.findtext("label") or "").strip(" .:") in ["Fig. 1", "Figure 1"]
    )
    caption = " ".join(" ".join(fig.find("caption").itertext()).split())
    # Published source labels may describe duration even though the plotted curves name two nuclei.
    end = caption[caption.rfind("O.") :]
    if len(end) < 12:
        raise ValueError("Figure caption layout has changed")
    source = DATA / "drexler-source-data.xlsx"
    wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
    blocks = []
    for row in wb["Figure 2"].values:
        if isinstance(row[0], str) and row[0].startswith("Figure"):
            panel = row[0]
        elif row[0] in ["Mock", "CTL", "PPN", "LDT"]:
            blocks.append(
                dict(
                    panel=panel,
                    arm=row[0],
                    numeric_cells=sum(isinstance(v, (int, float)) for v in row[1:]),
                    outcome_units=[v for v in row[1:] if isinstance(v, str)],
                )
            )
    wb.close()
    conf = json.loads(get("https://api.crossref.org/works/" + DOI))["message"]
    data = dict(
        archive_objects=files,
        original_figure2_group_keys=blocks,
        survival_caption_O=end,
        source_xml_sha256=hashlib.sha256(xml).hexdigest(),
        cortical_abstract_doi=DOI,
        cortical_record_type=conf.get("type"),
        abstract_available=bool(conf.get("abstract")),
        cortical_baseline=baseline,
    )
    (dest / "public-key-inventory.json").write_text(json.dumps(data, indent=2) + "\n")
    print(
        "Saved native group labels, archive inventories and baseline coverage to", dest
    )
