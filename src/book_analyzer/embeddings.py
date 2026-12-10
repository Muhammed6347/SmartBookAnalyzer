"""Generate local CPU embeddings with multilingual E5."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
TOKEN_LIMIT = 512


class E5Embedder:
    """Load E5 on CPU and enforce its token budget before encoding."""

    def __init__(self, cache_dir: Path = Path("models/hub"), *, download: bool = False) -> None:
        try:
            self._model = SentenceTransformer(
                MODEL_NAME, device="cpu", cache_folder=str(cache_dir),
                local_files_only=not download,
            )
        except OSError as error:
            raise RuntimeError(f"E5 modeli yüklenemedi ({cache_dir}): {error}") from error

    def token_count(self, text: str) -> int:
        """Return the E5 passage token length for sentence-aware chunking."""
        return len(
            self._model.tokenizer(
                f"passage: {text}", add_special_tokens=True, truncation=False, verbose=False,
            )["input_ids"]
        )

    def encode(self, texts: Sequence[str], *, role: Literal["query", "passage"]) -> list[list[float]]:
        """Prefix inputs by role and return unit-length E5 vectors."""
        if role not in ("query", "passage"):
            raise ValueError("E5 rolü query veya passage olmalıdır.")
        if not texts:
            return []

        inputs = []
        limit = min(TOKEN_LIMIT, self._model.max_seq_length)
        for index, text in enumerate(texts, start=1):
            text = text.strip()
            if not text:
                raise ValueError(f"E5 metni boş ({role}, sıra {index}).")
            labeled = f"{role}: {text}"
            token_ids = self._model.tokenizer(
                labeled, add_special_tokens=True, truncation=False, verbose=False,
            )["input_ids"]
            if len(token_ids) > limit:
                raise ValueError(
                    f"E5 girdisi {limit} token sınırını aşıyor ({role}, sıra {index}, "
                    f"{len(token_ids)} token). Parça boyutunu veya sorguyu küçültün."
                )
            inputs.append(labeled)
        return self._model.encode(
            inputs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        ).tolist()
