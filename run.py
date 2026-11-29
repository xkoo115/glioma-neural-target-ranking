"""Run the public-data glioma target-ranking analyses in a local working directory."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="directory for public inputs downloaded from the providers",
    )
    parser.add_argument(
        "--work", type=Path, help="directory for all intermediate and output files"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in [
        "sources",
        "fit",
        "nominate",
        "outcomes",
        "human",
        "secondary",
        "reproduce",
        "key-audit",
    ]:
        sub.add_parser(name)
    shortlist = sub.add_parser(
        "shortlist", help="Lock candidate lists or evaluate measured source coverage"
    )
    shortlist.add_argument("phase", choices=["issue", "evaluate"])
    ft = sub.add_parser("fetch")
    ft.add_argument(
        "group",
        choices=[
            "core",
            "outcome",
            "templates",
            "supplement",
            "functional",
            "shortlist",
            "all-small",
        ],
    )
    fg = sub.add_parser("figures")
    fg.add_argument(
        "items", nargs="*", metavar="FIGURE", help="1–6, ED9, ED10, S1, or zh"
    )
    args = parser.parse_args()
    for flag, key in [
        (args.data, "NEURAL_TARGET_DATA"),
        (args.work, "NEURAL_TARGET_WORK"),
    ]:
        if flag is not None:
            os.environ[key] = str(flag.expanduser().resolve())
    package = Path(__file__).resolve().parent
    sys.path.insert(0, str(package / "analysis"))
    from paths import DATA, WORK

    if args.command == "sources":
        for r in json.loads((package / "config/public-sources.json").read_text()):
            print(r["name"], r["dataset"], ", ".join(r["processing"]), sep="\t")
        return
    if args.command == "fetch":
        from fetch import fetch

        fetch(args.group)
        return
    WORK.mkdir(exist_ok=True, parents=True)
    if args.command == "key-audit":
        from site_keys import main as audit_keys

        audit_keys()
        return
    if args.command == "shortlist":
        from review_budget import issue, evaluate as evaluate_lists

        (issue if args.phase == "issue" else evaluate_lists)()
        return
    if args.command in {"fit", "reproduce"}:
        import native_rank, diagnose, freeze, evaluate, ordinal, portability_audit

        native_rank.main()
        diagnose.main()
        freeze.build()
        evaluate.main()
        ordinal.main()
        portability_audit.main()
    if args.command in {"nominate", "reproduce"}:
        from issue_menus import main as issue

        issue()
    if args.command in {"outcomes", "reproduce"}:
        from paths import validate_receipt
        from specialist import acute_model, OUT as sp
        from outcomes import run

        validate_receipt(WORK / "challenge/case-menu-lock.json")
        sp.mkdir(parents=True, exist_ok=True)
        acute_model()
        run()
    if args.command == "human":
        from human_mri import main as masks

        masks()
    if args.command == "secondary":
        from clinical_volumes import main as cases
        from olfactory import run as bulbs
        from organoid import main as perturbations

        cases()
        bulbs()
        perturbations()
    if args.command == "figures":
        import target_plates as target
        import outcome_plates as outcome
        import display_inputs as geometry
        from resolution import Atlas

        from review_figure import external_plate

        requested = args.items or ["1", "2", "3", "4", "ED10"]
        if any(
            k not in {"1", "2", "3", "4", "5", "6", "ED9", "ED10", "S1", "zh"}
            for k in requested
        ):
            parser.error("Unknown figure selector")
        if any(k in requested for k in ["1", "2", "zh"]):
            geometry.mesh(Atlas())
        if "6" in requested:
            geometry.mri()
        for k in requested:
            if k == "5":
                status = json.loads(
                    (WORK / "challenge/endpoint-check.json").read_text()
                )["optional_chart_panels"]
                if "burden" not in status["QPP"] or not status["raphe"]:
                    raise ValueError(
                        "Fig. 5c,d requires locally digitized QPP S6D and raphe 1O. See DATASETS.md."
                    )
            action = {
                "1": target.framework,
                "2": target.diagnosis,
                "3": target.switches,
                "4": outcome.therapy,
                "5": outcome.comparisons,
                "6": outcome.patient,
                "ED9": outcome.cortical_source,
                "ED10": outcome.extra,
                "S1": external_plate,
                "zh": lambda: target.framework(True),
            }[k]
            action()


if __name__ == "__main__":
    main()
