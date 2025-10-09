from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

from wilddoc.retrieval import run_retrieval_pipeline


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)

def _extract_embedding_tensor(obj):
    if isinstance(obj, torch.Tensor):
        return obj
    if hasattr(obj, "image_embeds"):
        return obj.image_embeds
    if hasattr(obj, "text_embeds"):
        return obj.text_embeds
    if hasattr(obj, "pooler_output"):
        return obj.pooler_output
    raise TypeError(f"Unsupported embedding output type: {type(obj)}")


def build_image_embeddings(
    image_names: list[str],
    image_dir: Path,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    embeddings: dict[str, torch.Tensor] = {}

    for i in range(0, len(image_names), batch_size):
        batch_names = image_names[i : i + batch_size]
        batch_images: list[Image.Image] = []
        valid_names: list[str] = []

        for name in batch_names:
            p = image_dir / name
            if not p.exists():
                continue
            batch_images.append(Image.open(p).convert("RGB"))
            valid_names.append(name)

        if not batch_images:
            continue

        inputs = processor(images=batch_images, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = _extract_embedding_tensor(model.get_image_features(**inputs))
            emb = _normalize(emb).cpu()

        for n, e in zip(valid_names, emb):
            embeddings[n] = e.unsqueeze(0)

    return embeddings


def build_text_encoder(model: CLIPModel, processor: CLIPProcessor, device: str):
    def encode_text(question: str) -> torch.Tensor:
        inputs = processor(text=[question], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            emb = _extract_embedding_tensor(model.get_text_features(**inputs))
        return _normalize(emb).cpu()

    return encode_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Test retrieval model end-to-end on questions CSV.")
    parser.add_argument("--questions-csv", required=True, help="Path to questions CSV.")
    parser.add_argument("--image-dir", required=True, help="Directory containing images.")
    parser.add_argument(
        "--model-name",
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name.",
    )
    parser.add_argument("--k", type=int, default=5, help="Top-k for retrieval evaluation.")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional cap on number of rows.")
    parser.add_argument("--batch-size", type=int, default=16, help="Image embedding batch size.")
    parser.add_argument(
        "--output-pred-csv",
        default="",
        help="Optional path to save per-row prediction CSV.",
    )
    parser.add_argument(
        "--output-metrics-json",
        default="",
        help="Optional path to save retrieval metrics JSON.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.questions_csv)
    if args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model_name).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_name)

    image_names = sorted(df["image_name"].astype(str).unique().tolist())
    image_embeddings = build_image_embeddings(
        image_names=image_names,
        image_dir=Path(args.image_dir),
        model=model,
        processor=processor,
        device=device,
        batch_size=args.batch_size,
    )

    encode_text = build_text_encoder(model=model, processor=processor, device=device)
    pred_rows, metrics = run_retrieval_pipeline(
        rows=df.to_dict(orient="records"),
        encode_text=encode_text,
        image_embeddings=image_embeddings,
        question_key="question",
        image_name_key="image_name",
        k=args.k,
    )

    print(f"Total questions: {int(metrics['total'])}")
    print(f"Top-1 Accuracy: {metrics['top1_acc']:.3f}")
    print(f"Top-{args.k} Accuracy: {metrics['topk_acc']:.3f}")
    print(f"Images embedded: {len(image_embeddings)}")

    if args.output_pred_csv:
        out_path = Path(args.output_pred_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pred_rows).to_csv(out_path, index=False)

    if args.output_metrics_json:
        out_json = Path(args.output_metrics_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

