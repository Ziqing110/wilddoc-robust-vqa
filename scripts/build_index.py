from __future__ import annotations

import argparse

import pandas as pd

from wilddoc.retrieval import build_index_manifest, save_index_manifest


def main() -> None:
    """
    Build a simple retrieval index manifest from `questions.csv` and local images.
    """
    parser = argparse.ArgumentParser(description="Build retrieval index manifest.")
    parser.add_argument(
        "--questions-csv",
        required=True,
        help="Path to questions.csv containing an image_name column.",
    )
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Directory containing local document images.",
    )
    parser.add_argument(
        "--output-json",
        default="data/index_manifest.json",
        help="Where to write the index manifest JSON.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.questions_csv)
    manifest = build_index_manifest(
        rows=df.to_dict(orient="records"),
        image_dir=args.image_dir,
    )
    save_index_manifest(manifest, args.output_json)

    print(f"Total rows: {manifest['total_rows']}")
    print(f"Unique images referenced: {manifest['unique_images']}")
    print(f"Existing images: {manifest['existing_images']}")
    print(f"Missing images: {manifest['missing_images']}")
    print(f"Saved manifest: {args.output_json}")


if __name__ == "__main__":
    main()

