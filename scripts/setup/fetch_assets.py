"""Download the files of a manifest at their pinned Hugging Face revision and check their hash.

    python scripts/setup/fetch_assets.py scripts/setup/psi0_assets.tsv

A file already there with the right hash is not downloaded again. Destinations are relative to the repository, except
"hub", the Hugging Face cache of HF_HOME. Files with unzip=1 are extracted next to themselves, once.
"""

import hashlib
import os
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]


def matches(path: Path, expected: str) -> bool:
    """expected is the etag of the hub: the SHA-256 of an LFS file, the git blob SHA-1 of any other one."""
    if not path.is_file():
        return False
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest() == expected


def main() -> None:
    lines = [l.split("\t") for l in Path(sys.argv[1]).read_text().splitlines() if l and not l.startswith("#")]
    for i, (repo, kind, revision, destination, name, expected, unzip) in enumerate(lines, 1):
        print(f"[{i}/{len(lines)}] {repo} {name}", flush=True)
        if destination == "hub":
            cache = Path(os.environ["HF_HOME"]) / "hub"
            path = Path(hf_hub_download(repo, name, repo_type=kind, revision=revision, cache_dir=cache))
            ref = cache / f"{kind}s--{repo.replace('/', '--')}" / "refs/main"  # the code asks for "main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(revision)
        else:
            path = ROOT / destination / name
        extracted = path.with_name(path.name + ".extracted")  # SIMPLE's zips can be removed once extracted
        if unzip == "1" and extracted.is_file() and extracted.read_text() == expected:
            continue
        if not matches(path, expected):
            if destination != "hub":
                hf_hub_download(repo, name, repo_type=kind, revision=revision, local_dir=ROOT / destination, force_download=True)
            if not matches(path, expected):
                raise SystemExit(f"{path}: hash differs from the manifest")
        if unzip == "1":
            with zipfile.ZipFile(path) as z:
                z.extractall(path.parent)
            extracted.write_text(expected)


if __name__ == "__main__":
    main()
