"""Loading, chunking and embedding math: the parts that need no vector DB."""
import pytest

from app.chunking import chunk_sections, split_text
from app.embeddings import cosine_similarity
from app.loaders import load_file


def test_markdown_splits_at_headings_and_labels_sections():
    md = b"# Shipping\nIntro line.\n\n## Delivery charges\nDhaka: 70 BDT\n\n## Couriers\nPathao"
    sections = load_file("shipping.md", md)
    assert [s.metadata["section"] for s in sections] == ["Shipping", "Shipping > Delivery charges", "Shipping > Couriers"]
    # The heading path is part of the text, so the embedding "knows" the topic.
    assert sections[1].text.startswith("Shipping > Delivery charges:")


def test_json_list_becomes_one_readable_section_per_record():
    sections = load_file("p.json", b'[{"name": "Mug", "price_bdt": 1100, "in_stock": true, "colours": ["red", "blue"]}]')
    assert len(sections) == 1
    assert "Name: Mug" in sections[0].text
    assert "In stock: yes" in sections[0].text
    assert "Colours: red, blue" in sections[0].text
    assert sections[0].metadata["price_bdt"] == 1100


def test_csv_rows_become_sections():
    sections = load_file("p.csv", b"name,price\nLamp,2450\nMug,1100\n")
    assert [s.text for s in sections] == ["Name: Lamp\nPrice: 2450", "Name: Mug\nPrice: 1100"]


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        load_file("bad.json", b"{not json")
    with pytest.raises(ValueError):
        load_file("image.png", b"...")


def test_short_text_is_one_chunk():
    assert split_text("Hello there.", size=100, overlap=10) == ["Hello there."]


def test_long_text_is_split_with_overlap_and_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    pieces = split_text(text, size=200, overlap=40)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)
    # Overlap: the start of each chunk repeats text from the end of the previous one.
    for prev, nxt in zip(pieces, pieces[1:]):
        assert nxt.split()[1] in prev


def test_chunk_ids_are_stable():
    sections = load_file("a.md", b"# A\none\n## B\ntwo")
    assert [c.id for c in chunk_sections("a.md", sections)] == ["a.md::0", "a.md::1"]


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([1, 1], [2, 2]) == pytest.approx(1.0)  # length doesn't matter, only direction
