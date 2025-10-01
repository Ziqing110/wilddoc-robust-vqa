from typing import Any, Sequence


class Retriever:
    """
    Placeholder interface for a multi-modal retriever over WildDoc documents.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    @classmethod
    def from_pretrained(cls, model_name: str) -> "Retriever":
        """
        Construct a retriever from a pretrained multi-modal model.
        """
        return cls(model_name=model_name)

    def build_index(self, dataset: Any) -> None:
        """
        Build an index over a dataset of document images or regions.
        """
        raise NotImplementedError

    def save_index(self, path: str) -> None:
        """
        Persist the built index to disk.
        """
        raise NotImplementedError

    def load_index(self, path: str) -> None:
        """
        Load a previously built index from disk.
        """
        raise NotImplementedError

    def query(self, text: str, top_k: int = 5) -> Sequence[Any]:
        """
        Retrieve the top-k most relevant items for a textual query.
        """
        raise NotImplementedError

