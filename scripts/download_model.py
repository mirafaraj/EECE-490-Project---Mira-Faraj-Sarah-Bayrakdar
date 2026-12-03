"""Download and verify the exact immutable SatLens checkpoint snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from src.model import MODEL_ID, MODEL_REVISION, WEIGHTS_BYTES, WEIGHTS_SHA256, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("models/satlens-segformer"))
    args = parser.parse_args()
    path = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=args.output,
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors", "README.md"],
        )
    )
    weights = path / "model.safetensors"
    actual_hash = sha256_file(weights)
    if weights.stat().st_size != WEIGHTS_BYTES or actual_hash != WEIGHTS_SHA256:
        raise RuntimeError(f"Checkpoint verification failed: bytes={weights.stat().st_size}, sha256={actual_hash}")
    print(json.dumps({"path": str(path.resolve()), "revision": MODEL_REVISION, "weights_bytes": WEIGHTS_BYTES, "weights_sha256": actual_hash}, indent=2))


if __name__ == "__main__":
    main()

