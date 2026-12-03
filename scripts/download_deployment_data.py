"""Acquire the exact SatLens validation holdout and disjoint INT8 calibration images."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ARCHIVE_URL = "https://zenodo.org/api/records/7223446/files/OpenEarthMap.zip/content"
ARCHIVE_BYTES = 9_099_481_727
ARCHIVE_MD5 = "64155d1dc9d3b68536063f79878e1a67"
SATLENS_REVISION = "b96058915b2e151012b3fbc7ca0bb63a464722d7"
CALIBRATION_REGIONS = {
    "aachen": ("Germany", "GeoNRW", "DL-DE-BY-2.0"),
    "austin": ("USA", "Inria / USGS", "Public domain"),
    "chisinau": ("Moldova", "HTCD / Lightcyphers", "CC BY 4.0"),
    "kagera": ("Tanzania", "OpenAerialMap / WeRobotics", "CC BY 4.0"),
    "paris": ("France", "SpaceNet / Maxar", "CC BY-SA 4.0"),
    "rio": ("Brazil", "SpaceNet / Maxar", "CC BY-SA 4.0"),
    "rotterdam": ("Netherlands", "SpaceNet / Maxar", "CC BY-SA 4.0"),
    "shanghai": ("China", "SpaceNet / Maxar", "CC BY-SA 4.0"),
}


def _session() -> requests.Session:
    retry = Retry(total=5, connect=5, read=5, status=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET", "HEAD"))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verify_local_archive(path: Path) -> None:
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(f"Archive size mismatch: {path.stat().st_size} != {ARCHIVE_BYTES}")
    digest = hashlib.md5()  # Published Zenodo integrity field; not used as a security primitive.
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE_MD5:
        raise ValueError(f"Archive MD5 mismatch: {digest.hexdigest()} != {ARCHIVE_MD5}")


def _evenly_spaced(items: list[tuple[str, str]], count: int) -> list[tuple[str, str]]:
    if len(items) < count:
        raise ValueError(f"Requested {count} calibration samples from only {len(items)} pairs")
    indices = [round(index * (len(items) - 1) / (count - 1)) for index in range(count)]
    return [items[index] for index in indices]


def _write_member(archive, destination: Path, member: str) -> tuple[int, str]:
    if destination.is_file():
        data = destination.read_bytes()
    else:
        data = archive.read(member)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    return len(data), _sha256(data)


def acquire(validation_dir: Path, calibration_dir: Path, calibration_per_region: int = 4, archive_path: Path | None = None) -> tuple[dict, dict]:
    validation_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir.mkdir(parents=True, exist_ok=True)
    if archive_path:
        _verify_local_archive(archive_path)
    archive_context = zipfile.ZipFile(archive_path) if archive_path else RemoteZip(ARCHIVE_URL, session=_session(), initial_buffer_size=1024 * 1024, timeout=45)
    with archive_context as archive:
        names = archive.namelist()
        images = sorted(name for name in names if "/images/" in name and name.lower().endswith(".tif"))
        labels_by_name = {PurePosixPath(name).name: name for name in names if "/labels/" in name and name.lower().endswith(".tif")}
        pairs = [(image, labels_by_name[PurePosixPath(image).name]) for image in images if PurePosixPath(image).name in labels_by_name]
        split_index = int(len(pairs) * 0.9)
        train_pairs, validation_pairs = pairs[:split_index], pairs[split_index:]

        validation_samples = []
        for index, (image_member, label_member) in enumerate(validation_pairs, 1):
            filename = PurePosixPath(image_member).name
            region = PurePosixPath(image_member).parts[-3]
            image_rel, label_rel = Path("images") / filename, Path("labels") / filename
            image_bytes, image_hash = _write_member(archive, validation_dir / image_rel, image_member)
            label_bytes, label_hash = _write_member(archive, validation_dir / label_rel, label_member)
            validation_samples.append({"id": Path(filename).stem, "region": region, "split_role": "checkpoint_author_validation", "image": image_rel.as_posix(), "label": label_rel.as_posix(), "archive_image_member": image_member, "archive_label_member": label_member, "image_bytes": image_bytes, "label_bytes": label_bytes, "image_sha256": image_hash, "label_sha256": label_hash})
            print(f"validation {index}/{len(validation_pairs)} {filename}", flush=True)

        calibration_pairs: list[tuple[str, str]] = []
        for region in CALIBRATION_REGIONS:
            candidates = [pair for pair in train_pairs if PurePosixPath(pair[0]).parts[-3] == region]
            calibration_pairs.extend(_evenly_spaced(candidates, calibration_per_region))
        validation_names = {PurePosixPath(pair[0]).name for pair in validation_pairs}
        calibration_names = {PurePosixPath(pair[0]).name for pair in calibration_pairs}
        if validation_names & calibration_names:
            raise RuntimeError("Calibration and validation membership overlap")

        calibration_samples = []
        for index, (image_member, _) in enumerate(calibration_pairs, 1):
            filename = PurePosixPath(image_member).name
            region = PurePosixPath(image_member).parts[-3]
            country, source, license_name = CALIBRATION_REGIONS[region]
            image_rel = Path("images") / filename
            image_bytes, image_hash = _write_member(archive, calibration_dir / image_rel, image_member)
            calibration_samples.append({"id": Path(filename).stem, "region": region, "country": country, "source": source, "license": license_name, "split_role": "checkpoint_author_training_calibration_only", "image": image_rel.as_posix(), "archive_image_member": image_member, "image_bytes": image_bytes, "image_sha256": image_hash})
            print(f"calibration {index}/{len(calibration_pairs)} {filename}", flush=True)

    common = {"dataset": "OpenEarthMap v1", "zenodo_record": "https://zenodo.org/records/7223446", "archive_url": ARCHIVE_URL, "archive_bytes": ARCHIVE_BYTES, "archive_md5_published": ARCHIVE_MD5, "satlens_training_repository_revision": SATLENS_REVISION, "full_matched_pairs": len(pairs), "split_index": split_index, "split_rule": "sorted matched paths; first floor(0.9*N) train, remainder validation", "attribution_url": "https://open-earth-map.org/attribution.html"}
    validation_manifest = {**common, "role": "final unchanged-checkpoint evaluation only", "sample_count": len(validation_samples), "samples": validation_samples}
    calibration_manifest = {**common, "role": "static INT8 calibration only; forbidden from evaluation metrics", "selection": f"{calibration_per_region} evenly spaced training members from each of {len(CALIBRATION_REGIONS)} license-audited regions", "sample_count": len(calibration_samples), "disjoint_from_validation": True, "samples": calibration_samples}
    (validation_dir / "manifest.json").write_text(json.dumps(validation_manifest, indent=2), encoding="utf-8")
    (calibration_dir / "manifest.json").write_text(json.dumps(calibration_manifest, indent=2), encoding="utf-8")
    return validation_manifest, calibration_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, default=Path("data/openearthmap_validation_full"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("data/openearthmap_int8_calibration"))
    parser.add_argument("--calibration-per-region", type=int, default=4)
    parser.add_argument("--archive-path", type=Path, help="Optional existing OpenEarthMap.zip; otherwise use the published Zenodo archive")
    args = parser.parse_args()
    validation, calibration = acquire(args.validation_dir, args.calibration_dir, args.calibration_per_region, args.archive_path)
    print(json.dumps({"validation_samples": validation["sample_count"], "calibration_samples": calibration["sample_count"], "disjoint": calibration["disjoint_from_validation"]}, indent=2))


if __name__ == "__main__":
    main()
