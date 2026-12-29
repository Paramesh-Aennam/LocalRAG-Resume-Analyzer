"""Streamlit application for chatting with an uploaded PDF resume via local RAG + Ollama."""

from __future__ import annotations

import hashlib
import os

os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import ollama
import streamlit as st

from utils import (
    analyze_jd_match,
    build_faiss_index,
    call_ollama,
    chunk_text,
    extract_text_from_pdf,
    generate_jd_feedback,
    generate_linkedin_summary,
    retrieve_top_chunks_with_scores,
)

DEFAULT_MODELS = ["llama3", "llama3.2", "mistral", "gemma2"]
SAMPLE_QUESTIONS = [
    "What are the candidate's core technical skills?",
    "Summarize internships, projects, and measurable impact.",
    "Generate 5 mock interview questions tailored to this resume.",
]


def get_available_ollama_models() -> tuple[list[str], bool]:
    """Fetch locally pulled Ollama models, falling back cleanly if Ollama is offline."""
    try:
        response = ollama.list()
        models: list[str] = []
        for item in getattr(response, "models", []) or []:
            name = getattr(item, "model", None)
            if not name and isinstance(item, dict):
                name = item.get("model") or item.get("name")
            if name:
                models.append(name)
        if models:
            return models, True
        return DEFAULT_MODELS, True
    except Exception:
        return DEFAULT_MODELS, False


def init_session_state() -> None:
    """Ensure all expected keys exist in Streamlit session state."""
    defaults = {
        "chat_history": [],
        "index": None,
        "chunks": None,
        "resume_text": "",
        "resume_signature": None,
        "linkedin_summary": None,
        "linkedin_pdf_path": None,
        "pending_query": None,
        "jd_text": "",
        "jd_match_report": None,
        "jd_ai_feedback": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_resume_state() -> None:
    """Reset chat, index, and generated outputs when a new resume is indexed."""
    st.session_state.chat_history = []
    st.session_state.linkedin_summary = None
    st.session_state.linkedin_pdf_path = None
    st.session_state.pending_query = None
    st.session_state.jd_match_report = None
    st.session_state.jd_ai_feedback = None


def build_grounded_prompt(
    query: str,
    retrieved: list[tuple[str, float]],
    chat_history: list[dict],
) -> str:
    """Construct a RAG prompt with retrieved excerpts and recent conversation turns."""
    context_blocks = [
        f"[Excerpt {idx} | similarity {score:.0%}]\n{chunk}"
        for idx, (chunk, score) in enumerate(retrieved, start=1)
    ]
    context_text = "\n\n".join(context_blocks)

    recent_turns = chat_history[-3:]
    history_lines = []
    for turn in recent_turns:
        history_lines.append(f"User: {turn['query']}\nAssistant: {turn['answer']}")
    history_section = "\n\n".join(history_lines)

    prompt_parts = [f"Resume Excerpts:\n{context_text}"]
    if history_section:
        prompt_parts.append(f"Recent Conversation:\n{history_section}")
    prompt_parts.append(f"Current Question: {query}")
    return "\n\n---\n\n".join(prompt_parts)


def answer_resume_query(query: str, model_name: str, top_k: int) -> None:
    """Run retrieval + Ollama generation for a user query and append to chat history."""
    retrieved = retrieve_top_chunks_with_scores(
        query,
        st.session_state.chunks,
        st.session_state.index,
        top_k=top_k,
    )
    prompt = build_grounded_prompt(query, retrieved, st.session_state.chat_history)
    system_prompt = (
        "You are a helpful career and resume assistant. Answer strictly using the provided "
        "resume excerpts. If a detail is missing from the resume, clearly state that it is "
        "not mentioned rather than guessing."
    )
    answer = call_ollama(prompt, model=model_name, system_prompt=system_prompt)
    st.session_state.chat_history.append(
        {"query": query, "answer": answer, "sources": retrieved}
    )


def main() -> None:
    st.set_page_config(page_title="LocalRAG Resume Analyzer", page_icon="📄", layout="centered")
    init_session_state()

    st.title("📄 LocalRAG Resume Analyzer")
    st.caption("Local RAG resume assistant powered by FAISS, Sentence Transformers, and Ollama")

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Settings")
        available_models, ollama_online = get_available_ollama_models()
        if ollama_online:
            st.success("Ollama connected")
        else:
            st.warning("Ollama not reachable locally — start `ollama serve` before chatting.")

        selected_model = st.selectbox("Ollama Model", options=available_models, index=0)
        custom_model = st.text_input(
            "Or custom model tag",
            value="",
            placeholder="e.g. llama3.2:3b",
        ).strip()
        active_model = custom_model or selected_model

        chunk_size = st.slider("Chunk Size (words)", min_value=60, max_value=240, value=120, step=20)
        max_overlap = min(60, chunk_size - 20)
        overlap = st.slider("Chunk Overlap (words)", min_value=0, max_value=max_overlap, value=min(25, max_overlap), step=5)
        top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=6, value=3)

        if st.session_state.resume_text:
            st.divider()
            word_count = len(st.session_state.resume_text.split())
            chunk_count = len(st.session_state.chunks or [])
            col1, col2 = st.columns(2)
            col1.metric("Words", word_count)
            col2.metric("Chunks", chunk_count)

            if st.button("Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

    # Upload and index resume
    uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
        signature = (uploaded_file.name, file_hash, chunk_size, overlap)

        if st.session_state.resume_signature != signature:
            with st.spinner("🔍 Extracting and indexing your resume..."):
                text = extract_text_from_pdf(uploaded_file)
                if not text:
                    st.error("No readable text found in this PDF. Try a text-based PDF rather than a scanned image.")
                    st.stop()

                chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
                index, _ = build_faiss_index(chunks)

                is_new_file = (
                    st.session_state.resume_signature is None
                    or st.session_state.resume_signature[:2] != signature[:2]
                )
                if is_new_file:
                    reset_resume_state()

                st.session_state.resume_text = text
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.resume_signature = signature
                st.success(f"✅ Indexed `{uploaded_file.name}` into {len(chunks)} searchable chunks.")

    if st.session_state.index is None:
        st.info("Upload a PDF resume above to unlock Q&A chat and LinkedIn summary generation.")
        return

    chat_tab, summary_tab, match_tab = st.tabs(
        ["💬 Chat with Resume", "✨ LinkedIn Summary", "🎯 JD Match & Gap"]
    )

    with chat_tab:
        st.markdown("**Quick prompts:**")
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for col, sample_q in zip(cols, SAMPLE_QUESTIONS):
            if col.button(sample_q, use_container_width=True):
                st.session_state.pending_query = sample_q

        for turn in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(turn["query"])
            with st.chat_message("assistant"):
                st.markdown(turn["answer"])
                sources = turn.get("sources") or []
                if sources:
                    with st.expander("🔍 Retrieved Resume Excerpts"):
                        for idx, (chunk, score) in enumerate(sources, start=1):
                            st.markdown(f"**Excerpt {idx}** *(relevance: {score:.0%})*")
                            st.caption(chunk)

        typed_query = st.chat_input("💬 Ask something about your resume")
        active_query = typed_query or st.session_state.pop("pending_query", None)
        if active_query:
            with st.chat_message("user"):
                st.markdown(active_query)
            with st.spinner(f"🤖 Generating answer with `{active_model}`..."):
                try:
                    answer_resume_query(active_query, active_model, top_k)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not query Ollama (`{active_model}`): {exc}")

    with summary_tab:
        st.subheader("Generate a LinkedIn-Style Summary")
        tone = st.selectbox(
            "Summary Tone",
            options=["Professional & Impact-Driven", "Student / Entry-Level", "Concise Executive"],
        )
        if st.button("Generate LinkedIn Summary", type="primary"):
            with st.spinner(f"✍️ Writing summary with `{active_model}`..."):
                try:
                    def _llm(prompt: str) -> str:
                        toned_prompt = f"Tone: {tone}.\n\n{prompt}"
                        return call_ollama(toned_prompt, model=active_model)

                    summary, pdf_path = generate_linkedin_summary(
                        st.session_state.resume_text,
                        _llm,
                    )
                    st.session_state.linkedin_summary = summary
                    st.session_state.linkedin_pdf_path = pdf_path
                except Exception as exc:
                    st.error(f"Failed to generate summary with Ollama (`{active_model}`): {exc}")

        if st.session_state.linkedin_summary:
            st.text_area(
                "Generated Summary",
                value=st.session_state.linkedin_summary,
                height=220,
            )
            pdf_path = st.session_state.linkedin_pdf_path
            if pdf_path and os.path.exists(pdf_path):
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label="⬇️ Download Summary PDF",
                        data=pdf_file.read(),
                        file_name="linkedin_summary.pdf",
                        mime="application/pdf",
                    )

    with match_tab:
        st.subheader("Job Description Match & Skill Gap Analyzer")
        jd_input = st.text_area(
            "Paste a target Job Description",
            value=st.session_state.jd_text,
            height=180,
            placeholder="Paste role responsibilities, required skills, and tools...",
        )
        st.session_state.jd_text = jd_input

        if st.button("Analyze Resume vs. JD", type="primary"):
            if not jd_input.strip():
                st.warning("Paste a job description first to run the analysis.")
            else:
                with st.spinner("🔎 Computing semantic alignment and keyword overlap..."):
                    st.session_state.jd_match_report = analyze_jd_match(
                        st.session_state.resume_text,
                        jd_input,
                    )
                    st.session_state.jd_ai_feedback = None

        report = st.session_state.jd_match_report
        if report:
            m1, m2, m3 = st.columns(3)
            m1.metric("Semantic Alignment", f"{report['semantic_score']}%")
            m2.metric("Keyword Coverage", f"{report['keyword_coverage']}%")
            m3.metric("Matched Keywords", len(report["matched_terms"]))

            col_match, col_gap = st.columns(2)
            with col_match:
                st.markdown("**✅ Matched Terms**")
                matched_display = ", ".join(report["matched_terms"][:30]) or "None"
                st.caption(matched_display)
            with col_gap:
                st.markdown("**⚠️ Missing JD Terms**")
                missing_display = ", ".join(report["missing_terms"][:30]) or "None"
                st.caption(missing_display)

            if st.button("Get AI Tailoring Suggestions"):
                with st.spinner(f"🤖 Generating tailoring advice with `{active_model}`..."):
                    try:
                        st.session_state.jd_ai_feedback = generate_jd_feedback(
                            st.session_state.resume_text,
                            jd_input,
                            report,
                            lambda p: call_ollama(p, model=active_model),
                        )
                    except Exception as exc:
                        st.error(f"Could not generate AI feedback with Ollama (`{active_model}`): {exc}")

            if st.session_state.jd_ai_feedback:
                st.markdown("**💡 Tailoring Recommendations**")
                st.markdown(st.session_state.jd_ai_feedback)


if __name__ == "__main__":
    main()
