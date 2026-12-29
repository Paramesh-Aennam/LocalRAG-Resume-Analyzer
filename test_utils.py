import os
import pytest
from fpdf import FPDF
from utils import extract_text_from_pdf, chunk_text, build_faiss_index

@pytest.fixture
def temp_pdf_path(tmp_path):
    # Create a temporary PDF file using FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="John Doe Software Engineer", ln=True, align='L')
    pdf.cell(200, 10, txt="Python, FastAPI, Streamlit, FAISS", ln=True, align='L')
    
    file_path = tmp_path / "test_resume.pdf"
    pdf.output(str(file_path))
    return str(file_path)

def test_extract_text_from_pdf(temp_pdf_path):
    extracted_text = extract_text_from_pdf(temp_pdf_path)
    assert "John Doe Software Engineer" in extracted_text
    assert "Python, FastAPI, Streamlit, FAISS" in extracted_text

def test_chunk_text():
    text = "word " * 250  # 250 words
    chunks = chunk_text(text, chunk_size=100)
    assert len(chunks) == 3
    assert len(chunks[0].split()) == 100
    assert len(chunks[1].split()) == 100
    assert len(chunks[2].split()) == 50

def test_build_faiss_index():
    chunks = [
        "Experienced software engineer with Python and machine learning background.",
        "Proficient in building RAG applications using FAISS and local LLMs."
    ]
    index, embeddings = build_faiss_index(chunks)
    assert index is not None
    assert embeddings is not None
    assert embeddings.shape[0] == 2
    assert index.ntotal == 2
