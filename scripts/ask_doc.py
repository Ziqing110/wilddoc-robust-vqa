from __future__ import annotations

import argparse

from wilddoc.vqa import VQAModel


def ask_document(image_path: str, question: str, model_name: str = "gpt-4o-mini") -> str:
    """
    Run single-image VQA against an arbitrary document image.
    """
    model = VQAModel.from_env(model_name=model_name)
    return model.answer_image_path(image_path=image_path, question=question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about a document image.")
    parser.add_argument("--image", required=True, help="Path to a local document image.")
    parser.add_argument("--question", required=True, help="Question to ask about the image.")
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model name for VQA (default: gpt-4o-mini).",
    )
    args = parser.parse_args()

    answer = ask_document(image_path=args.image, question=args.question, model_name=args.model)
    print(answer)


if __name__ == "__main__":
    main()

