from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

import config
import document_processor


def make_uploaded_file(name="test.pdf"):
    uploaded_file = BytesIO(b"PDF test content")
    uploaded_file.name = name
    return uploaded_file


def test_save_uploaded_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPLOAD_TEMP_DIR", str(tmp_path))

    uploaded_file = make_uploaded_file()

    path = document_processor._save_uploaded_file(uploaded_file)

    assert Path(path).exists()
    assert Path(path).read_bytes() == b"PDF test content"


def test_load_and_split_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPLOAD_TEMP_DIR", str(tmp_path))

    fake_loader = Mock()
    fake_loader.load.return_value = [
        Document(
            page_content="Nova Atlas compte 87 collaborateurs.",
            metadata={"source": "temporary.pdf", "page": 0},
        )
    ]

    monkeypatch.setattr(
        document_processor,
        "PyPDFLoader",
        Mock(return_value=fake_loader),
    )

    chunks = document_processor.load_and_split_pdf(make_uploaded_file())

    assert len(chunks) == 1
    assert "87 collaborateurs" in chunks[0].page_content
    assert chunks[0].metadata["source"] == "test.pdf"
    assert chunks[0].metadata["page"] == 1
    assert not (tmp_path / "test.pdf").exists()


def test_process_multiple_files(monkeypatch):
    fake_chunk = Document(page_content="Test content")

    monkeypatch.setattr(
        document_processor,
        "load_and_split_pdf",
        Mock(return_value=[fake_chunk]),
    )

    files = [
        make_uploaded_file("first.pdf"),
        make_uploaded_file("second.pdf"),
    ]

    result = document_processor.process_uploaded_files(files)

    assert len(result) == 2


def test_process_empty_files():
    result = document_processor.process_uploaded_files([])

    assert result == []


def test_document_processing_error(monkeypatch):
    monkeypatch.setattr(
        document_processor,
        "load_and_split_pdf",
        Mock(side_effect=ValueError("Invalid PDF")),
    )

    with pytest.raises(RuntimeError, match="Failed to process"):
        document_processor.process_uploaded_files([make_uploaded_file()])
