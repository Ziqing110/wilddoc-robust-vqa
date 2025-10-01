from typing import Any, Sequence


class VQAModel:
    """
    Placeholder interface for a visual question answering model on WildDoc.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    @classmethod
    def from_pretrained(cls, model_name: str) -> "VQAModel":
        """
        Construct a VQA model from a pretrained multi-modal checkpoint.
        """
        return cls(model_name=model_name)

    def answer(self, image: Any, question: str) -> str:
        """
        Answer a single question about a single image.
        """
        raise NotImplementedError

    def batch_answer(self, images: Sequence[Any], questions: Sequence[str]) -> list[str]:
        """
        Answer a batch of questions about a batch of images.
        """
        raise NotImplementedError

