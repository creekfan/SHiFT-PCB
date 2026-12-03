"""Locate the frozen weights, or install the matching GitHub Release atomically."""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from inference.weights import verify_weights


ASSET = "shift-pcb-seed43.zip"
TAG = "weights-v1"
ROOT = Path(__file__).resolve().parent


def release_url():
    try:
        remote = subprocess.check_output(
            ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().removesuffix("/").removesuffix(".git")
    except (OSError, subprocess.CalledProcessError):
        remote = ""
    match = re.fullmatch(
        r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
        r"([\w.-]+/[\w.-]+)", remote, flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(
            f"Place {ASSET} next to demo.py, or pass --weights /path/to/unpacked/weights. "
            "A GitHub clone can discover the release through its origin."
        )
    return f"https://github.com/{match[1]}/releases/download/{TAG}/{ASSET}"


def get_weights(directory=None):
    destination = Path(directory).resolve() if directory is not None else ROOT / "weights"
    if directory is not None or destination.exists():
        verify_weights(destination)
        return destination

    manifest = json.loads((ROOT / "inference/weights_manifest.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix=".shift-weights-", dir=ROOT) as work:
        temporary = Path(work)
        archive = ROOT / ASSET
        if not archive.is_file():
            url = release_url()
            print(f"Downloading frozen weights from {url}", flush=True)
            archive = temporary / ASSET
            try:
                with urlopen(url, timeout=90) as source, archive.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            except URLError as error:
                raise ValueError(f"Could not fetch {url}. Place {ASSET} next to demo.py and retry.") from error
        unpacked = temporary / "weights"
        with ZipFile(archive) as bundle:
            for name, spec in manifest.items():
                info = bundle.getinfo(name)
                if info.file_size != spec["bytes"]:
                    raise ValueError(f"Unexpected size for {name} in {archive.name}")
                target = unpacked / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
        verify_weights(unpacked)
        try:
            unpacked.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            verify_weights(destination)
    return destination
