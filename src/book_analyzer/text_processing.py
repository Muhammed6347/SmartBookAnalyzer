"""Conservative OCR normalization with reversible links to original character spans."""

import re
import unicodedata
from dataclasses import dataclass
from collections.abc import Collection


@dataclass(frozen=True)
class NormalizedText:
    """Search text and per-character half-open ranges into unchanged OCR input."""

    original: str
    text: str
    origins: tuple[tuple[int, int], ...]
    edits: tuple[str, ...]

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        """Resolve a nonempty normalized excerpt to its covering original range."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError("Normalleştirilmiş kaynak aralığı geçersiz.")
        return self.origins[start][0], self.origins[end - 1][1]


def normalize_ocr(text: str, *, approved_joins: Collection[str] = ()) -> NormalizedText:
    """Apply NFC and whitespace cleanup without guessing spelling or deleting repetition."""
    chars: list[str] = []
    origins: list[tuple[int, int]] = []
    edits = []
    for match in re.finditer(r".[\u0300-\u036f]*", text, re.DOTALL):
        value = unicodedata.normalize("NFC", match.group())
        chars.extend(value)
        origins.extend([match.span()] * len(value))
    nfc = "".join(chars)
    if nfc != text:
        edits.append("unicode_nfc")
    removals = set()
    approved = set(approved_joins)
    for match in re.finditer(
        r"(?<!\w)([A-ZÇĞİÖŞÜa-zçğıöşü]+)([-\u00ad])\s*\n\s*([a-zçğıöşü]+)", nfc,
    ):
        left, hyphen, right = match.groups()
        # Soft hyphen explicitly denotes a discretionary break. A hard hyphen
        # needs an independently reviewed joined spelling, never a guessed word.
        if hyphen == "\u00ad" or (left.islower() and left + right in approved):
            begin = match.start() + len(left)
            end = match.end() - len(right)
            removals.update(range(begin, end))
            edits.append("soft_hyphen_join" if hyphen == "\u00ad" else "approved_hyphen_join")
    kept = [(char, span) for index, (char, span) in enumerate(zip(chars, origins))
            if index not in removals]
    output, mapped = [], []
    for char, span in kept:
        if char.isspace():
            if output and output[-1] == " ":
                mapped[-1] = (mapped[-1][0], span[1])
            elif output:
                output.append(" ")
                mapped.append(span)
        else:
            output.append(char)
            mapped.append(span)
    if output and output[-1] == " ":
        output.pop()
        mapped.pop()
    normalized = "".join(output)
    if normalized != "".join(chars[index] for index in range(len(chars)) if index not in removals):
        edits.append("whitespace")
    return NormalizedText(text, normalized, tuple(mapped), tuple(edits))
