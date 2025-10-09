from __future__ import annotations

from dataclasses import dataclass
import ast
import base64
import mimetypes
import os
from pathlib import Path
from typing import Any, Iterable, Sequence


from .metrics import exact_match, f1_score

_DEFAULT_PROMPT_PREFIX = (
    "Role: You are a high-precision visual question answering (VQA) assistant for documents.\n"
    "Task: Read the provided image and return the best possible answer to the question.\n\n"
    "Output Contract (strict):\n"
    "- Return exactly ONE final answer string.\n"
    "- No explanations, no reasoning, no preface, no JSON, no markdown.\n"
    "- Do not repeat or paraphrase the question.\n"
    "- Keep the answer minimal and normalized.\n\n"
    "Grounding Rules:\n"
    "- Use evidence from the image only.\n"
    "- Do not use outside knowledge.\n"
    "- If evidence is insufficient, unreadable, or ambiguous, return exactly: Unknown\n\n"
    "Normalization Rules:\n"
    "- For numeric answers: output only the number (no extra words).\n"
    "- For years: output only 4 digits (e.g., 2021).\n"
    "- For yes/no questions: output exactly Yes or No.\n"
    "- Preserve key text values exactly when possible (names, labels, short phrases).\n"
    "- Avoid adding units unless they are explicitly part of the answer text in the image.\n\n"
)


def _image_path_to_data_url(image_path: str | os.PathLike) -> str:
    path = Path(image_path)
    img_bytes = path.read_bytes()
    b64_image = base64.b64encode(img_bytes).decode("utf-8")

    mime, _ = mimetypes.guess_type(str(path))
    if mime is None:
        mime = "image/jpeg"
    return f"data:{mime};base64,{b64_image}"


def _strip_common_prefixes(answer: str) -> str:
    a = answer.strip()
    for prefix in ["Answer:", "answer:", "The answer is", "the answer is"]:
        if a.startswith(prefix):
            a = a[len(prefix) :].strip()
    return a


@dataclass
class VQAModel:
    """
    OpenAI-backed VQA model wrapper (calls the API at runtime).

    Notes:
    - This wrapper expects the OpenAI python SDK to be installed.
    - API keys are read from the environment (OPENAI_API_KEY) unless a client is provided.
    """

    model_name: str = "gpt-4o-mini"
    client: Any | None = None

    @classmethod
    def from_env(cls, model_name: str = "gpt-4o-mini") -> "VQAModel":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in your environment (or local .env) "
                "before running VQA."
            )

        from openai import OpenAI  # local import

        client = OpenAI(api_key=api_key)
        return cls(model_name=model_name, client=client)

    def answer_image_path(self, image_path: str | os.PathLike, question: str) -> str:
        if self.client is None:
            raise RuntimeError("VQAModel.client is not set. Use VQAModel.from_env() or pass a client.")

        data_url = _image_path_to_data_url(image_path)
        prompt = f"{_DEFAULT_PROMPT_PREFIX}Question: {question}\nAnswer:"

        content = [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": data_url},
        ]

        response = self.client.responses.create(
            model=self.model_name,
            input=[{"role": "user", "content": content}],
        )

        # Notebook-style extraction:
        answer = response.output[0].content[0].text
        return _strip_common_prefixes(str(answer))

    def batch_answer_image_paths(
        self, image_paths: Sequence[str | os.PathLike], questions: Sequence[str]
    ) -> list[str]:
        if len(image_paths) != len(questions):
            raise ValueError("image_paths and questions must have the same length")
        return [self.answer_image_path(p, q) for p, q in zip(image_paths, questions)]


def _parse_possible_gold_answers(ans: Any) -> list[str]:
    """
    If ans looks like a Python list literal (string), parse it into a list.
    Otherwise return [stringified_ans].
    """
    if isinstance(ans, list):
        return [str(x) for x in ans]
    if not isinstance(ans, str):
        return [str(ans)]

    s = ans.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return [s]


def evaluate_vqa_predictions(
    rows: Iterable[dict[str, Any]],
    prediction_key: str = "pred_answer",
    answer_key: str = "answer",
) -> dict[str, float]:
    """
    Evaluate VQA predictions with EM/F1, supporting list-type gold answers.

    For each row:
    - pred is treated as a single string
    - gold may be a string or a list (or a list literal string)
    - score is max over all gold candidates
    """
    ems: list[float] = []
    f1s: list[float] = []

    for row in rows:
        pred = str(row.get(prediction_key, ""))
        gold_raw = row.get(answer_key, "")
        gold_list = _parse_possible_gold_answers(gold_raw)

        em_scores = [exact_match(pred, g) for g in gold_list]
        f1_scores = [f1_score(pred, g) for g in gold_list]

        ems.append(max(em_scores) if em_scores else 0.0)
        f1s.append(max(f1_scores) if f1_scores else 0.0)

    if not ems:
        return {"em": 0.0, "f1": 0.0}
    return {"em": float(sum(ems) / len(ems)), "f1": float(sum(f1s) / len(f1s))}


