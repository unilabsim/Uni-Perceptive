"""Download the released MJWarp G1 navigation policy and its validated run contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ASSET_URL = (
    "https://github.com/unilabsim/Uni-Perceptive/releases/download/checkpoints-v1/"
    "g1_navigation_mjwarp_4999.tar.gz"
)
ARCHIVE_SHA256 = "c09151902c4d6e3afdbad52ea45209900fec6541478b99030f6f2193347c073d"
FILES = {"model_4999.pt", "run_config.json", "manifest.json"}
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024


def verify(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("checkpoint") != "model_4999.pt":
        raise ValueError("Unsupported navigation checkpoint manifest")
    if set(manifest.get("files", {})) != FILES - {"manifest.json"}:
        raise ValueError("Checkpoint manifest has unexpected files")
    for name, expected in manifest["files"].items():
        content = (directory / name).read_bytes()
        if (
            len(content) != expected["size"]
            or hashlib.sha256(content).hexdigest() != expected["sha256"]
        ):
            raise ValueError(f"Checkpoint integrity check failed for {name}")
    config = json.loads((directory / "run_config.json").read_text())
    if not isinstance(config.get("contract_snapshot"), dict):
        raise ValueError("Missing navigation policy contract snapshot")


def download(output: Path) -> Path:
    destination = output.expanduser().resolve()
    if destination.exists():
        verify(destination)
        print(f"Verified existing checkpoint in {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".navigation-download-", dir=destination.parent
    ) as temp:
        stage = Path(temp)
        archive_path = stage / "checkpoint.tar.gz"
        digest = hashlib.sha256()
        total = 0
        request = urllib.request.Request(ASSET_URL, headers={"User-Agent": "Uni-Perceptive"})
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            archive_path.open("wb") as archive,
        ):
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError("Checkpoint archive exceeds the expected size limit")
                digest.update(chunk)
                archive.write(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Downloaded checkpoint archive failed SHA256 verification")
        extracted = stage / "run"
        extracted.mkdir()
        with tarfile.open(archive_path, "r:gz") as archive:
            members = archive.getmembers()
            if len(members) != len(FILES) or {member.name for member in members} != FILES:
                raise ValueError("Checkpoint archive has unexpected members")
            for member in members:
                if not member.isfile() or member.size > MAX_ARCHIVE_BYTES:
                    raise ValueError("Invalid checkpoint archive member")
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Cannot read archive member {member.name}")
                (extracted / member.name).write_bytes(stream.read())
        verify(extracted)
        extracted.rename(destination)
    print(f"Downloaded and verified checkpoint in {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/g1_navigation_mjwarp"))
    args = parser.parse_args()
    directory = download(args.output)
    print(f"Evaluate with algo.load_run={directory} algo.checkpoint=4999")


if __name__ == "__main__":
    main()
