"""Shared Turkish sentence boundaries and lossless oversized-input splitting."""

import re

_ABBREVIATIONS = {"dr", "prof", "doç", "av", "sn", "say", "bkz", "vb", "vs", "örn", "yy", "no"}


def split_sentences(text: str) -> list[str]:
    """Return unchanged Turkish sentence spans, protecting common abbreviations."""
    sentences = []
    start = 0
    for match in re.finditer(r'[.!?]+[”"’\)]*(?=\s+|$)', text):
        punctuation = match.group()
        prefix = text[start:match.start()]
        word = re.search(r"(\w+)$", prefix)
        token = word.group() if word else ""
        following = text[match.end():].lstrip()
        if punctuation == "." and following and (
            token.lower() in _ABBREVIATIONS
            or (len(token) == 1 and token.isupper())
            or (token.isdigit() and following[0].islower())
            or (token.isdigit() and re.match(
                r"(?:Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık|Bölüm)\b",
                following,
            ))
        ):
            continue
        sentence = text[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    if text[start:].strip():
        sentences.append(text[start:].strip())
    return sentences


def split_sentence_safely(sentence: str, max_bytes: int = 1200) -> list[str]:
    """Split oversized input at whitespace, preserving every source character."""
    if max_bytes < 4:
        raise ValueError("Parça bütçesi en az dört bayt olmalıdır.")
    parts = []
    remaining = sentence
    while len(remaining.encode("utf-8")) > max_bytes:
        prefix = remaining.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
        boundary = prefix.rfind(" ")
        end = boundary + 1 if boundary > 0 else len(prefix)
        parts.append(remaining[:end])
        remaining = remaining[end:]
    if remaining:
        parts.append(remaining)
    return parts


