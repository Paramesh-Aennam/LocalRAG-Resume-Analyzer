"""Utility functions for PDF parsing, chunking, FAISS indexing, and summary export."""

from __future__ import annotations

import os
from functools import lru_cache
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
