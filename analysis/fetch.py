"""Retrieve exactly the public assets selected in config/public-sources.json."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import os
import shutil
import time
import requests
from paths import DATA, PACKAGE, sha256


def retrieve(asset):
    target = DATA / asset["filename"]
    expected = asset["sha256"]
    if target.is_file() and sha256(target) == expected:
        return "verified"
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".fetch-") as scratch:
        raw = Path(scratch) / "download"
        output = Path(scratch) / "asset"
        failures = []
        for url in asset["urls"]:
            for attempt in range(2):
                try:
                    with requests.get(
                        url,
                        stream=True,
                        timeout=(10, 90),
                        headers={
                            "User-Agent": "neural-target-ranking/1.0 public-data reproduction"
                        },
                    ) as remote:
                        remote.raise_for_status()
                        with raw.open("wb") as f:
                            for chunk in remote.iter_content(1024 * 1024):
                                f.write(chunk)
                    if asset.get("member"):
                        with (
                            ZipFile(raw) as z,
                            z.open(asset["member"]) as member,
                            output.open("wb") as f,
                        ):
                            shutil.copyfileobj(member, f)
                    else:
                        os.replace(raw, output)
                    if sha256(output) != expected:
                        raise ValueError("downloaded bytes differ from the analysis version")
                    os.replace(output, target)
                    return "retrieved"
                except (requests.RequestException, ValueError, OSError, KeyError) as e:
                    failures.append(str(e))
                    if attempt == 0:
                        time.sleep(0.5)
        raise RuntimeError(
            f"{target.name}: obtain the version listed in DATASETS.md and verify its SHA-256. Last error: {failures[-1]}"
        )


def fetch(group):
    catalogue = json.loads((PACKAGE / "config/public-sources.json").read_text())
    assets = [
        a
        for s in catalogue
        for a in s.get("downloads", [])
        if group in a["groups"] or group == "all-small"
    ]
    if not assets:
        raise ValueError("No such public download group: " + group)
    for a in assets:
        print(retrieve(a), a["filename"], flush=True)
