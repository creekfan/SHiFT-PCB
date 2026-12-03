"""Integrity checks for the seed-43 inference assets."""

import hashlib
import json
from pathlib import Path


def verify_weights(folder: Path) -> None:
    """Verify every model and processor file against the frozen release hashes."""
    folder = Path(folder)
    manifest = json.loads(Path(__file__).with_name("weights_manifest.json").read_bytes())
    for name, entry in manifest.items():
        path = folder / name
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Incorrect file size: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Incorrect SHA-256: {name}")
