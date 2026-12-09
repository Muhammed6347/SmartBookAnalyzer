"""Split individual pages into overlapping word windows."""

from dataclasses import dataclass
from collections.abc import Callable
import re

from .sentences import split_sentences


@dataclass(frozen=True)
class Chunk:
    """Text and its position within one source page."""

    text: str
    source: str
    page: int
    index: int


def chunk_page(
    text: str, source: str, page: int, *, size: int = 80, overlap: int = 15
) -> list[Chunk]:
    """Split one page into fixed-size word windows, keeping its source metadata."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Parça boyutu pozitif, örtüşme ise 0 ile boyut arasında olmalıdır.")
    source = source.strip()
    if not source or page < 1:
        raise ValueError("Kaynak adı boş olamaz ve sayfa numarası pozitif olmalıdır.")

    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        end = start + size
        chunks.append(Chunk(" ".join(words[start:end]), source, page, len(chunks)))
        if end >= len(words):
            break
    return chunks


@dataclass(frozen=True)
class SentenceChunk:
    """A normalized range, explicitly flagged when an oversized sentence was split."""

    text: str
    start: int
    end: int
    complete: bool


def chunk_sentences(
    text: str, token_count: Callable[[str], int], *, max_tokens: int = 128,
    overlap_sentences: int = 1,
) -> list[SentenceChunk]:
    """Pack full sentences and overlap only complete sentence units within a hard cap."""
    if max_tokens < 1 or overlap_sentences < 0:
        raise ValueError("Token bütçesi pozitif, örtüşme negatif olmayan bir sayı olmalıdır.")
    units = []
    offset = 0
    for sentence in split_sentences(text):
        start = text.index(sentence, offset)
        end = start + len(sentence)
        offset = end
        if token_count(sentence) <= max_tokens:
            complete = bool(re.search(r'[.!?][”"’\)]*$', sentence))
            units.append(SentenceChunk(sentence, start, end, complete))
            continue
        position = start
        while position < end:
            # Find a bounded prefix, retaining every character even for a huge word.
            low, high = position + 1, end
            if token_count(text[position:low]) > max_tokens:
                raise ValueError("Tek karakter token bütçesine sığmıyor.")
            while low < high:
                middle = (low + high + 1) // 2
                if token_count(text[position:middle]) <= max_tokens:
                    low = middle
                else:
                    high = middle - 1
            boundary = text.rfind(" ", position, low)
            stop = boundary + 1 if boundary > position else low
            piece = text[position:stop]
            if token_count(piece) > max_tokens:
                raise ValueError("Uzun cümle parçası token sınırını aşıyor.")
            units.append(SentenceChunk(piece, position, stop, False))
            position = stop
    results = []
    index = 0
    while index < len(units):
        end_index = index + 1
        while end_index < len(units) and token_count(
            text[units[index].start:units[end_index].end]
        ) <= max_tokens:
            end_index += 1
        start, end = units[index].start, units[end_index - 1].end
        results.append(SentenceChunk(text[start:end], start, end,
                                     all(item.complete for item in units[index:end_index])))
        next_index = end_index
        if overlap_sentences and end_index < len(units):
            candidate = max(index + 1, end_index - overlap_sentences)
            if all(item.complete for item in units[candidate:end_index]):
                next_index = candidate
        index = next_index
    return results
