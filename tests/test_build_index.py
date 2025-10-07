from __future__ import annotations

from pathlib import Path

from wilddoc.retrieval import (
    build_index_manifest,
    load_index_manifest,
    save_index_manifest,
)


def test_build_index_manifest_counts_existing_and_missing(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    # Create two existing files, one referenced missing file.
    (image_dir / "a.jpg").write_bytes(b"")
    (image_dir / "b.jpg").write_bytes(b"")

    rows = [
        {"image_name": "a.jpg"},
        {"image_name": "b.jpg"},
        {"image_name": "c.jpg"},
        {"image_name": "a.jpg"},
    ]

    manifest = build_index_manifest(rows, image_dir=image_dir)
    assert manifest["total_rows"] == 4
    assert manifest["unique_images"] == 3
    assert manifest["existing_images"] == 2
    assert manifest["missing_images"] == 1
    assert manifest["missing_image_names"] == ["c.jpg"]


def test_save_and_load_index_manifest_roundtrip(tmp_path):
    manifest = {
        "total_rows": 1,
        "unique_images": 1,
        "existing_images": 1,
        "missing_images": 0,
        "image_names": ["x.jpg"],
        "missing_image_names": [],
    }
    out = tmp_path / "index_manifest.json"
    save_index_manifest(manifest, out)
    loaded = load_index_manifest(out)
    assert loaded == manifest

