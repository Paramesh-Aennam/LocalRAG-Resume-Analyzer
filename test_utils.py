import pytest
from fpdf import FPDF
from streamlit.testing.v1 import AppTest

from utils import (
    analyze_jd_match,
    build_faiss_index,
    chunk_text,
    extract_text_from_pdf,
    generate_jd_feedback,
    generate_linkedin_summary,
    retrieve_top_chunks,
    retrieve_top_chunks_with_scores,
)


@pytest.fixture
def temp_pdf_path(tmp_path):
    """Create a temporary PDF file using FPDF."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="John Doe Software Engineer", ln=True, align="L")
    pdf.cell(200, 10, txt="Python, FastAPI, Streamlit, FAISS", ln=True, align="L")

    file_path = tmp_path / "test_resume.pdf"
    pdf.output(str(file_path))
    return str(file_path)


def test_extract_text_from_pdf(temp_pdf_path):
    extracted_text = extract_text_from_pdf(temp_pdf_path)
    assert "John Doe Software Engineer" in extracted_text
    assert "Python, FastAPI, Streamlit, FAISS" in extracted_text


def test_extract_text_from_pdf_resets_file_cursor(temp_pdf_path):
    with open(temp_pdf_path, "rb") as fh:
        fh.read()  # Move cursor to EOF before passing file object.
        extracted = extract_text_from_pdf(fh)
    assert "John Doe Software Engineer" in extracted


def test_chunk_text():
    text = "word " * 250  # 250 words
    chunks = chunk_text(text, chunk_size=100)
    assert len(chunks) == 3
    assert len(chunks[0].split()) == 100
    assert len(chunks[1].split()) == 100
    assert len(chunks[2].split()) == 50


def test_chunk_text_with_overlap_and_validation():
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_text(" ".join(words), chunk_size=4, overlap=2)
    assert chunks == [
        "w0 w1 w2 w3",
        "w2 w3 w4 w5",
        "w4 w5 w6 w7",
        "w6 w7 w8 w9",
    ]
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=4, overlap=4)


def test_build_faiss_index():
    chunks = [
        "Experienced software engineer with Python and machine learning background.",
        "Proficient in building RAG applications using FAISS and local LLMs.",
    ]
    index, embeddings = build_faiss_index(chunks)
    assert index is not None
    assert embeddings is not None
    assert embeddings.shape[0] == 2
    assert index.ntotal == 2


def test_build_faiss_index_empty_raises():
    with pytest.raises(ValueError):
        build_faiss_index([])


def test_retrieve_top_chunks_short_resume_and_ranking():
    chunks = [
        "Built RAG search pipelines using Python, FAISS, and Sentence Transformers.",
        "Managed classical piano recitals and bakery inventory schedules.",
    ]
    index, _ = build_faiss_index(chunks)

    # Requesting top_k=3 on a 2-chunk resume should clamp cleanly without invalid indices.
    top = retrieve_top_chunks("Python FAISS RAG experience", chunks, index, top_k=3)
    assert len(top) == 2
    assert "FAISS" in top[0]

    scored = retrieve_top_chunks_with_scores("Python FAISS RAG experience", chunks, index, top_k=2)
    assert len(scored) == 2
    assert scored[0][1] >= scored[1][1]
    assert 0.0 <= scored[0][1] <= 1.0


def test_generate_linkedin_summary_handles_unicode_and_exports_pdf(tmp_path):
    output_pdf = tmp_path / "linkedin_summary.pdf"
    sample_reply = (
        "Results-driven engineer \u2014 focused on AI & Python\u2026\n"
        "\u2022 Built \u201cLocalRAG Resume Analyzer\u201d with FAISS \U0001f680"
    )
    summary, path = generate_linkedin_summary(
        "Python developer with FAISS and Streamlit experience.",
        lambda _prompt: sample_reply,
        output_path=str(output_pdf),
    )
    assert summary == sample_reply
    assert path == str(output_pdf)
    assert output_pdf.exists()
    extracted = extract_text_from_pdf(str(output_pdf))
    assert "LinkedIn Profile Summary" in extracted
    assert "LocalRAG Resume Analyzer" in extracted


def test_analyze_jd_match_and_feedback():
    resume = "Software Engineer skilled in Python, FastAPI, Streamlit, FAISS, and Docker."
    jd = "Seeking a Backend Engineer with Python, FastAPI, Kubernetes, and PostgreSQL."
    report = analyze_jd_match(resume, jd)

    assert 0.0 <= report["semantic_score"] <= 100.0
    assert 0.0 <= report["keyword_coverage"] <= 100.0
    assert "python" in report["matched_terms"]
    assert "fastapi" in report["matched_terms"]
    assert "kubernetes" in report["missing_terms"]
    assert "postgresql" in report["missing_terms"]

    feedback = generate_jd_feedback(resume, jd, report, lambda prompt: f"Advice based on: {len(prompt)}")
    assert feedback.startswith("Advice based on:")

    with pytest.raises(ValueError):
        analyze_jd_match("", jd)


def test_app_renders_cleanly():
    at = AppTest.from_file("app.py", default_timeout=15).run()
    assert not at.exception
    assert len(at.title) == 1
