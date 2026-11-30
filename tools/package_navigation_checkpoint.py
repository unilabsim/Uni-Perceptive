"""Package a navigation checkpoint with its portable policy contract for release."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path


def package(run_dir: Path, output: Path) -> str:
    model = run_dir / "model_4999.pt"
    payload = json.loads((run_dir / "run_config.json").read_text())
    if not isinstance(payload.get("contract_snapshot"), dict):
        raise ValueError("A canonical policy contract snapshot is required")
    run = payload["run"]
    payload["run"] = {
        key: run[key] for key in ("algo", "task", "sim_backend", "start_time_utc", "effective_seed")
    }
    payload["run"]["git"] = {"commit": run["git"]["commit"]}
    # The configuration and contract retain the original policy semantics.
    # Host paths, user identity and tracking-account fields are release metadata.
    training = payload["config"]["training"]
    for key in ("log_dir", "log_root", "wandb_entity", "wandb_name", "wandb_group"):
        training[key] = None
    training["wandb_tags"] = []
    files = {
        model.name: model.read_bytes(),
        "run_config.json": (json.dumps(payload, indent=2) + "\n").encode(),
    }
    manifest = {
        "schema_version": 1,
        "task": "G1NavigationRayCastUnitree",
        "backend": "mjwarp",
        "checkpoint": model.name,
        "source_run": run_dir.name,
        "source_commit": run["git"]["commit"],
        "actor_input_dim": 524,
        "action_dim": 3,
        "files": {
            name: {"sha256": hashlib.sha256(content).hexdigest(), "size": len(content)}
            for name, content in files.items()
        },
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, content in files.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(content))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"{digest}  {output}")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.run_dir, args.output)


if __name__ == "__main__":
    main()
