"""Range-download a pinned, license-audited subset of the SatLens validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ARCHIVE_URL = "https://zenodo.org/api/records/7223446/files/OpenEarthMap.zip/content"
ARCHIVE_BYTES = 9_099_481_727
ARCHIVE_MD5 = "64155d1dc9d3b68536063f79878e1a67"
ZENODO_RECORD = "https://zenodo.org/records/7223446"
SATLENS_TRAIN_REVISION = "b96058915b2e151012b3fbc7ca0bb63a464722d7"
REGION_LICENSES = {
    "vegas": {"country": "USA", "source": "SpaceNet / Maxar", "license": "CC BY-SA 4.0"},
    "vienna": {"country": "Austria", "source": "Inria / Vienna", "license": "Public domain"},
    "western": {"country": "Ghana", "source": "OpenAerialMap / UMaT YouthMappers", "license": "CC BY 4.0"},
    "zanzibar": {"country": "Tanzania", "source": "Open Cities AI and OpenAerialMap", "license": "CC BY 4.0"},
    "warminsko-mazurskie": {"country": "Poland", "source": "Landcover.ai / Head Office of Geodesy and Cartography", "license": "CC BY-NC-SA 4.0"},
    "wielkopolskie": {"country": "Poland", "source": "Landcover.ai / Head Office of Geodesy and Cartography", "license": "CC BY-NC-SA 4.0"},
    "zachodniopomorskie": {"country": "Poland", "source": "Landcover.ai / Head Office of Geodesy and Cartography", "license": "CC BY-NC-SA 4.0"},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _evenly_spaced(items: list[tuple[str, str]], count: int) -> list[tuple[str, str]]:
    if len(items) < count:
        raise ValueError(f"Need {count} samples, only {len(items)} available")
    if count == 1:
        return [items[len(items) // 2]]
    indices = [round(index * (len(items) - 1) / (count - 1)) for index in range(count)]
    return [items[index] for index in indices]


def download(destination: Path, per_region: int = 4) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "images").mkdir(exist_ok=True)
    (destination / "labels").mkdir(exist_ok=True)
    retry = Retry(total=4, connect=4, read=4, status=4, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET", "HEAD"))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    with RemoteZip(ARCHIVE_URL, session=session, initial_buffer_size=1024 * 1024, timeout=30) as archive:
        names = archive.namelist()
        images = sorted(name for name in names if "/images/" in name and name.lower().endswith(".tif"))
        labels_by_name = {PurePosixPath(name).name: name for name in names if "/labels/" in name and name.lower().endswith(".tif")}
        pairs = [(image, labels_by_name[PurePosixPath(image).name]) for image in images if PurePosixPath(image).name in labels_by_name]
        split = int(len(pairs) * 0.9)
        validation = pairs[split:]
        selected: list[tuple[str, str]] = []
        for region in REGION_LICENSES:
            region_pairs = [pair for pair in validation if PurePosixPath(pair[0]).parts[-3] == region]
            selected.extend(_evenly_spaced(region_pairs, per_region))

        samples = []
        for image_member, label_member in selected:
            filename = PurePosixPath(image_member).name
            region = PurePosixPath(image_member).parts[-3]
            image_rel = Path("images") / filename
            label_rel = Path("labels") / filename
            image_path = destination / image_rel
            label_path = destination / label_rel
            image_data = image_path.read_bytes() if image_path.is_file() else archive.read(image_member)
            label_data = label_path.read_bytes() if label_path.is_file() else archive.read(label_member)
            if not image_path.is_file():
                image_path.write_bytes(image_data)
            if not label_path.is_file():
                label_path.write_bytes(label_data)
            samples.append(
                {
                    "id": Path(filename).stem,
                    "region": region,
                    "image": image_rel.as_posix(),
                    "label": label_rel.as_posix(),
                    "archive_image_member": image_member,
                    "archive_label_member": label_member,
                    "image_bytes": len(image_data),
                    "label_bytes": len(label_data),
                    "image_sha256": sha256_bytes(image_data),
                    "label_sha256": sha256_bytes(label_data),
                    **REGION_LICENSES[region],
                }
            )
    manifest = {
        "dataset": "OpenEarthMap v1",
        "zenodo_record": ZENODO_RECORD,
        "archive_url": ARCHIVE_URL,
        "archive_bytes": ARCHIVE_BYTES,
        "archive_md5_published": ARCHIVE_MD5,
        "archive_note": "The full archive is not downloaded; RemoteZip uses HTTP range requests, so the published whole-archive MD5 cannot be recomputed locally.",
        "satlens_training_repository_revision": SATLENS_TRAIN_REVISION,
        "split_reconstruction": "Sort every image path, pair by basename with available labels, use first floor(0.9*N) for train and the remainder for validation, exactly as the pinned SatLens notebook.",
        "full_matched_pairs": len(pairs),
        "satlens_validation_pairs": len(validation),
        "subset_rule": f"{per_region} evenly spaced validation pairs from each listed license-audited region",
        "sample_count": len(samples),
        "attribution_url": "https://open-earth-map.org/attribution.html",
        "samples": samples,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data/openearthmap_validation_subset"))
    parser.add_argument("--per-region", type=int, default=4)
    args = parser.parse_args()
    manifest = download(args.destination, args.per_region)
    print(json.dumps({"destination": str(args.destination), "sample_count": manifest["sample_count"]}, indent=2))


if __name__ == "__main__":
    main()
