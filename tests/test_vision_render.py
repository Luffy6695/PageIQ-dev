"""Unit tests for the vision page renderer (backend.classify.render).

The renderer must return a PIL image for a good page and ``None`` (never raise) for
every failure mode, so a bad page degrades to the fallback classifier and the batch
keeps moving.
"""
from __future__ import annotations

from PIL import Image

from backend.classify.render import render_page_image
from tests.test_extract_documents import _blank_pdf, _valid_text_pdf


def test_renders_valid_page_to_pil_image(tmp_path):
    pdf = _valid_text_pdf(tmp_path / "doc.pdf", "Retirement Application")
    img = render_page_image(str(pdf), 1, scale=1.5)
    assert isinstance(img, Image.Image)
    assert img.width > 0 and img.height > 0


def test_renders_blank_page(tmp_path):
    pdf = _blank_pdf(tmp_path / "blank.pdf")
    img = render_page_image(str(pdf), 1)
    assert isinstance(img, Image.Image)


def test_missing_file_returns_none(tmp_path):
    assert render_page_image(str(tmp_path / "nope.pdf"), 1) is None


def test_empty_path_returns_none():
    assert render_page_image("", 1) is None


def test_corrupt_pdf_returns_none(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.7 this is not a real pdf body")
    assert render_page_image(str(bad), 1) is None


def test_page_number_out_of_range_returns_none(tmp_path):
    pdf = _valid_text_pdf(tmp_path / "one.pdf", "single page")
    assert render_page_image(str(pdf), 99) is None


def test_page_number_below_one_returns_none(tmp_path):
    pdf = _valid_text_pdf(tmp_path / "one.pdf", "single page")
    assert render_page_image(str(pdf), 0) is None


def test_render_scale_changes_output_size(tmp_path):
    pdf = _valid_text_pdf(tmp_path / "doc.pdf", "scaled")
    small = render_page_image(str(pdf), 1, scale=1.0)
    large = render_page_image(str(pdf), 1, scale=2.0)
    assert small is not None and large is not None
    assert large.width > small.width
