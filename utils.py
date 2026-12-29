"""Utility functions for PDF parsing, chunking, FAISS indexing, and summary export."""

from __future__ import annotations

import os
from functools import lru_cache
import re
from typing import Callable

# Prevent OpenMP / tokenizer thread contention between PyTorch and FAISS on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np
import pdfplumber
from fpdf import FPDF
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": "*",
        "\u2026": "...",
        "\u00a0": " ",
    }
)

_STOPWORDS = frozenset(
    {
        "about",
        "ability",
        "across",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "building",
        "but",
        "by",
        "can",
        "collaborate",
        "communication",
        "company",
        "degree",
        "develop",
        "developing",
        "development",
        "driven",
        "education",
        "engineering",
        "environment",
        "etc",
        "experience",
        "for",
        "from",
        "good",
        "great",
        "hands",
        "have",
        "help",
        "high",
        "in",
        "including",
        "into",
        "is",
        "it",
        "its",
        "job",
        "join",
        "knowledge",
        "looking",
        "make",
        "may",
        "more",
        "must",
        "new",
        "nice",
        "not",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "own",
        "plus",
        "preferred",
        "problem",
        "problems",
        "proficiency",
        "proficient",
        "project",
        "projects",
        "qualifications",
        "related",
        "required",
        "requirements",
        "responsibilities",
        "role",
        "seeking",
        "should",
        "skills",
        "software",
        "solid",
        "solving",
        "strong",
        "support",
        "system",
        "systems",
        "team",
        "teams",
        "technical",
        "technologies",
        "that",
        "the",
        "their",
        "them",
        "this",
        "through",
        "to",
        "understanding",
        "up",
        "use",
        "using",
        "well",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "work",
        "working",
        "would",
        "written",
        "year",
        "years",
        "you",
        "your",
    }
)


@lru_cache(maxsize=2)
def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the sentence-transformer model, preferring the local cache first."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name)


def extract_text_from_pdf(pdf_file) -> str:
    """Extract readable text from all pages of a PDF file path or file-like object."""
    if hasattr(pdf_file, "seek"):
        pdf_file.seek(0)
    with pdfplumber.open(pdf_file) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages).strip()


def chunk_text(text: str, chunk_size: int = 100, overlap: int = 0) -> list[str]:
    """Split text into word chunks with optional overlap between consecutive chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def encode_texts(texts: list[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    """Encode strings into L2-normalized float32 embeddings."""
    if not texts:
        raise ValueError("texts must not be empty")
    embedder = get_embedder(model_name)
    embeddings = embedder.encode(texts, show_progress_bar=False)
    vectors = np.asarray(embeddings, dtype="float32")
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    faiss.normalize_L2(vectors)
    return vectors


def build_faiss_index(chunks: list[str]):
    """Build a FAISS flat L2 index over normalized chunk embeddings."""
    if not chunks:
        raise ValueError("Cannot build FAISS index from empty chunks")
    embeddings = encode_texts(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings


def retrieve_top_chunks_with_scores(
    query: str,
    chunks: list[str],
    index,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Return top-k matching chunks paired with cosine similarity scores in [0, 1]."""
    if not query.strip() or not chunks or index is None or index.ntotal == 0 or top_k <= 0:
        return []

    k = min(top_k, len(chunks), index.ntotal)
    query_embedding = encode_texts([query])
    distances, indices = index.search(query_embedding, k=k)

    results: list[tuple[str, float]] = []
    for dist, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(chunks):
            # Because vectors are unit-normalized, L2^2 = 2 * (1 - cos_sim).
            similarity = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
            results.append((chunks[idx], similarity))
    return results


def retrieve_top_chunks(query: str, chunks: list[str], index, top_k: int = 3) -> list[str]:
    """Return the top-k matching chunks for a query."""
    return [chunk for chunk, _ in retrieve_top_chunks_with_scores(query, chunks, index, top_k=top_k)]


def call_ollama(prompt: str, model: str = "llama3", system_prompt: str | None = None) -> str:
    """Send a prompt to a local Ollama model and return its response text."""
    import ollama

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(model=model, messages=messages)
    return response["message"]["content"]


def sanitize_pdf_text(text: str) -> str:
    """Normalize punctuation and strip characters unsupported by FPDF's Latin-1 fonts."""
    normalized = text.translate(_UNICODE_REPLACEMENTS)
    return normalized.encode("latin-1", "replace").decode("latin-1")


def generate_linkedin_summary(
    resume_text: str,
    llm_callback: Callable[[str], str],
    output_path: str | None = None,
) -> tuple[str, str]:
    """Generate a LinkedIn-style summary from resume text and save it as a PDF."""
    prompt = (
        "You are a professional career advisor. Based on the following resume content, "
        "generate a concise, compelling LinkedIn-style summary (2-3 short paragraphs, "
        "highlighting key skills, experience, and impact):\n\n"
        f"{resume_text}"
    )

    summary = llm_callback(prompt)
    target_path = output_path or os.path.join("outputs", "linkedin_summary.pdf")
    parent_dir = os.path.dirname(target_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", "B", size=14)
    pdf.cell(0, 10, "LinkedIn Profile Summary", ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 7, sanitize_pdf_text(summary))
    pdf.output(target_path)

    return summary, target_path


def extract_keywords(text: str) -> set[str]:
    """Extract normalized candidate skill and domain keywords from free text."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#./-]*", text)
    keywords: set[str] = set()
    for raw in tokens:
        cleaned = raw.lower().strip("./-")
        if len(cleaned) < 2 or cleaned.isdigit() or cleaned in _STOPWORDS:
            continue
        keywords.add(cleaned)
    return keywords


def analyze_jd_match(resume_text: str, jd_text: str) -> dict:
    """Compute chunk-aware semantic similarity and keyword gap between resume and JD."""
    if not resume_text.strip() or not jd_text.strip():
        raise ValueError("Both resume_text and jd_text must be non-empty")

    resume_chunks = chunk_text(resume_text, chunk_size=120, overlap=25) or [resume_text]
    jd_chunks = chunk_text(jd_text, chunk_size=150, overlap=25) or [jd_text]

    resume_vecs = encode_texts(resume_chunks)
    jd_vecs = encode_texts(jd_chunks)

    # Mean-pool normalized JD chunk vectors and re-normalize to represent the full JD.
    jd_vec = jd_vecs.mean(axis=0, keepdims=True).astype("float32")
    faiss.normalize_L2(jd_vec)

    similarities = (resume_vecs @ jd_vec.T).ravel()
    top_count = min(3, len(similarities))
    top_sims = np.sort(similarities)[-top_count:]
    semantic_score = max(0.0, min(100.0, float(np.mean(top_sims)) * 100.0))

    resume_terms = extract_keywords(resume_text)
    jd_terms = extract_keywords(jd_text)
    matched_terms = sorted(resume_terms & jd_terms)
    missing_terms = sorted(jd_terms - resume_terms)
    keyword_coverage = (len(matched_terms) / len(jd_terms) * 100.0) if jd_terms else 0.0

    return {
        "semantic_score": round(semantic_score, 1),
        "keyword_coverage": round(keyword_coverage, 1),
        "matched_terms": matched_terms,
        "missing_terms": missing_terms,
    }


def generate_jd_feedback(
    resume_text: str,
    jd_text: str,
    match_report: dict,
    llm_callback: Callable[[str], str],
) -> str:
    """Generate actionable tailoring recommendations based on JD gap analysis."""
    matched_preview = ", ".join(match_report.get("matched_terms", [])[:20]) or "None detected"
    missing_preview = ", ".join(match_report.get("missing_terms", [])[:20]) or "None detected"
    prompt = (
        "You are a technical recruiter and resume coach. Compare the candidate resume "
        "against the job description and give 4-5 concise, practical bullet points on how "
        "to tailor the resume honestly (without inventing fake experience).\n\n"
        f"Semantic Alignment: {match_report.get('semantic_score', 0)}%\n"
        f"Keyword Coverage: {match_report.get('keyword_coverage', 0)}%\n"
        f"Matched Terms: {matched_preview}\n"
        f"Missing Terms from JD: {missing_preview}\n\n"
        f"Job Description:\n{jd_text[:2500]}\n\n"
        f"Resume:\n{resume_text[:3000]}"
    )
    return llm_callback(prompt)
