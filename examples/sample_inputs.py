"""Resolve three independent, checksum-pinned DeepPCB research examples."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen


REVISION = "08e98c4db5922613fb97176eb3d6497d48260cb1"
BASE_URL = (
    f"https://raw.githubusercontent.com/tangsanli5201/DeepPCB/{REVISION}"
    "/PCBData/group00041/00041"
)
SAMPLES = (
    ("00041176_test.jpg", 29744, "fbacaec340ea5a6c92ad5115b8f8a6065a1babb45595f7c4e43d77320bc8213c"),
    ("00041165_test.jpg", 21529, "882c7f5cab3b940594bbd072a2d8ff856709f077d7cfa2f0e7704fcf089fffe3"),
    ("00041001_temp.jpg", 28019, "9fc3f7f927db64bd875804a0a09f67b06510f86226bb3180a0e2f8f69a600ac8"),
)


def sample_paths(cache_dir=None):
    """Return example paths in display order, downloading only missing images."""
    cache = Path(cache_dir) if cache_dir is not None else Path(__file__).resolve().parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, size, digest in SAMPLES:
        path = cache / name
        if path.exists():
            if path.stat().st_size != size or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Invalid sample cache: {path}. Remove this file and retry.")
        else:
            url = f"{BASE_URL}/{name}"
            try:
                with urlopen(url, timeout=30) as response:
                    payload = response.read(size + 1)
            except (URLError, OSError) as err:
                raise RuntimeError(f"Could not fetch {url}. Place the original JPEG at {path} and retry.") from err
            if len(payload) != size or sha256(payload).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {url}.")
            tmp = NamedTemporaryFile(dir=cache, delete=False)
            tmp_path = Path(tmp.name)
            try:
                with tmp:
                    tmp.write(payload)
                tmp_path.replace(path)
            finally:
                tmp_path.unlink(missing_ok=True)
        paths.append(path)
    return paths
