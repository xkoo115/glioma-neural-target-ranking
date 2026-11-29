"""Local inputs and generated outputs, selected by the command-line entry point."""

import hashlib
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
PACKAGE = CODE.parent
DATA = (
    Path(os.environ.get("NEURAL_TARGET_DATA", PACKAGE / "work" / "inputs")).expanduser().resolve()
)
WORK = (
    Path(os.environ.get("NEURAL_TARGET_WORK", PACKAGE / "work" / "results")).expanduser().resolve()
)
TRACING = WORK / "tracing"


def projection_workbook(directory):
    """Select the numerical Allen projection matrix even on a volume with Finder sidecars."""
    directory = Path(directory)
    standard = directory / "Oh-41586_2014_BFnature13186_MOESM71_ESM.xlsx"
    if standard.is_file():
        return standard
    matches = sorted(p for p in directory.glob("*71_ESM.xlsx") if p.is_file() and not p.name.startswith((".", "~$")))
    if len(matches) != 1:
        raise ValueError("Expected one public Oh MOESM71 projection workbook in " + str(directory))
    return matches[0]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_id(path):
    path = Path(os.path.abspath(path))
    for name, directory in [("output", WORK), ("input", DATA), ("code", PACKAGE)]:
        if path.is_relative_to(directory):
            return name + "/" + path.relative_to(directory).as_posix()
    raise ValueError("Unrecognized input location")


def resolve_id(value):
    prefix, name = value.split("/", 1)
    return {"output": WORK, "input": DATA, "code": PACKAGE}[prefix] / name


def record_inputs(path, files, note):
    payload = {"purpose": note, "sha256": {file_id(item): sha256(item) for item in files}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")


def validate_receipt(path):
    receipt = json.loads(path.read_text())
    for name, expected in receipt["sha256"].items():
        if sha256(resolve_id(name)) != expected:
            raise ValueError("Different file from the one used to record the predictions: " + name)
