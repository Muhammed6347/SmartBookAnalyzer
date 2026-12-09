"""Selectable summaries retain full original evidence without a real model."""

import json
from unittest.mock import Mock
from uuid import uuid4

import pytest

from book_analyzer.grounded_summary import summarize_grounded
from book_analyzer.semantic_hierarchy import build_semantic_hierarchy
from book_analyzer.summarization import SummaryQualityError
from book_analyzer.llm import OllamaTimeout


def hierarchy(tmp_path, *, low=False):
    path = tmp_path / "layout.json"
    paragraphs = [
        [("Bölüm 1", True)], [("Yağmur başlayınca", False)],
        [("cihaz cam seraya taşındı.", False)],
        [("Ekip cihazı kuruttu. Ölçüm yeniden başladı.", False)],
    ]
    path.write_text(json.dumps({"blocks": [{"paragraphs": [
        {"lines": [{"text": text, "heading_candidate": heading, "confidence": 20 if low else 95}
                   for text, heading in lines]} for lines in paragraphs
    ]}]}, ensure_ascii=False), encoding="utf-8")
    return build_semantic_hierarchy("Gözlem", {2: path}, str(uuid4()), len, max_tokens=4000)


def test_normalized_generation_is_verified_against_unchanged_source(tmp_path):
    client = Mock()
    client.chat.side_effect = [
        '{"cumleler":[{"metin":"Yağmur nedeniyle cihaz seraya taşındı.","ids":[1]}]}',
        '{"destek":[true]}',
    ]
    result = summarize_grounded(hierarchy(tmp_path), client)
    assert result.overall.text == "Yağmur nedeniyle cihaz seraya taşındı."
    assert result.overall.excerpts[0].page == 2
    assert "\n" in result.overall.excerpts[0].text
    generate = json.loads(client.chat.call_args_list[0].args[1])
    verify = json.loads(client.chat.call_args_list[1].args[1])
    assert generate["kaynaklar"][0]["metin"] == "Yağmur başlayınca cihaz cam seraya taşındı."
    assert verify["denetimler"][0]["kanitlar"] == ["Yağmur başlayınca\ncihaz cam seraya taşındı."]
    assert client.chat.call_count == 2


@pytest.mark.parametrize("reply", [
    "bozuk", '{"cumleler":[{"metin":"Yarım cümle","ids":[1]}]}',
    '{"cumleler":[{"metin":"ve cihaz taşındı.","ids":[1]}]}',
    '{"cumleler":[{"metin":"Yeni olay oldu.","ids":[999]}]}',
])
def test_invalid_natural_summary_falls_back_to_full_source_sentences(tmp_path, reply):
    client = Mock()
    client.chat.return_value = reply
    result = summarize_grounded(hierarchy(tmp_path), client)
    assert result.overall.fallback
    assert all(item.text.rstrip().endswith(".") for item in result.overall.excerpts)
    assert "Yeni olay" not in result.overall.text


def test_detailed_fallback_adds_source_information_without_repetition(tmp_path):
    client = Mock()
    client.chat.return_value = "{}"
    data = hierarchy(tmp_path)
    short = summarize_grounded(data, client)
    detailed = summarize_grounded(data, client, mode="detailed")
    assert len(detailed.overall.excerpts) > len(short.overall.excerpts)
    assert len(set(detailed.overall.excerpts)) == len(detailed.overall.excerpts)


def test_low_quality_and_timeout_are_explicit(tmp_path):
    client = Mock()
    with pytest.raises(SummaryQualityError):
        summarize_grounded(hierarchy(tmp_path, low=True), client)
    client.chat.assert_not_called()
    client.chat.side_effect = OllamaTimeout("Zaman aşımı")
    with pytest.raises(OllamaTimeout):
        summarize_grounded(hierarchy(tmp_path), client)


def test_unsupported_claim_is_replaced_by_original_evidence(tmp_path):
    client = Mock()
    client.chat.side_effect = [
        '{"cumleler":[{"metin":"Cihaz 2020 yılında taşındı.","ids":[1]}]}',
        '{"destek":[false]}',
    ]
    result = summarize_grounded(hierarchy(tmp_path), client)
    assert result.overall.fallback and "2020" not in result.overall.text


def test_overview_copies_are_removed_from_chapter_when_extra_context_exists(tmp_path):
    client = Mock()
    client.chat.side_effect = [
        '{"cumleler":[{"metin":"Yağmur başlayınca cihaz cam seraya taşındı.","ids":[1]}]}',
        '{"destek":[true]}',
    ]
    result = summarize_grounded(hierarchy(tmp_path), client)
    assert "Yağmur" not in result.chapters[0][1].text
    assert result.chapters[0][1].excerpts


def test_oversized_book_triggers_map_reduce_without_exceeding_byte_budget(tmp_path):
    layouts = {}
    for page in range(1, 11):
        path = tmp_path / f"p{page:02}.json"
        lines = [("Bölüm 1" if page == 1 else f"Başlık {page}", True)]
        for s in range(1, 7):
            lines.append((
                f"Sayfa {page} cümle {s} ölçüm istasyonunda ayrıntılı gözlem kayıtları dikkatle incelendi ve deftere işlendi.",
                False,
            ))
        path.write_text(
            json.dumps(
                {"blocks": [{"paragraphs": [{"lines": [
                    {"text": text, "heading_candidate": heading, "confidence": 95}
                    for text, heading in lines
                ]}]}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        layouts[page] = path

    sem = build_semantic_hierarchy("Uzun Kitap", layouts, str(uuid4()), len, max_tokens=4000, overlap_sentences=0)

    def fake_chat(system, prompt, *, schema):
        data = json.loads(prompt)
        if "denetimler" in data:
            return json.dumps({"destek": [True] * len(data["denetimler"])})
        first = data["kaynaklar"][0]
        return json.dumps({
            "cumleler": [{"metin": first["metin"], "ids": [first["id"]]}]
        }, ensure_ascii=False)

    client = Mock()
    client.chat.side_effect = fake_chat
    result = summarize_grounded(sem, client, mode="short")
    assert result.overall.fallback is False
    # Map-reduce requires more than the single-stage 2 calls because 60 sentences exceed 8192 bytes.
    assert client.chat.call_count > 2
    assert result.overall.excerpts[0].page == 1

