# LocalRAG Resume Analyzer

**LocalRAG Resume Analyzer** is an AI-powered local RAG web application that turns a static PDF resume into an interactive Q&A assistant, LinkedIn summary generator, and Job Description (JD) match analyzer — built with **Streamlit**, **FAISS**, **Sentence Transformers**, and **Ollama**.

---

## ✨ Features

- **PDF Resume Q&A (RAG):** Upload any text-based `.pdf` resume, automatically re-index when uploading a new file, and chat with conversation context.
  <p align='center'>
    <img src="images/Interface_Resume.png" alt="upload" width="600">
  </p>
- **Configurable Chunking & Source Citations:** Customize chunk size, overlapping word windows, and top-K retrieval in the sidebar, and inspect the exact retrieved resume excerpts with similarity scores beneath each answer.
  <p align='center'>
    <img src="images/Upload_Resume.png" alt="chunking" width="600">
  </p>
- **Dynamic Ollama Model Selection:** Automatically discovers locally installed Ollama models (with custom tag override and graceful offline fallback).
- **LinkedIn Summary Generator + PDF Export:** Generate tailored LinkedIn-style summaries by tone and download them directly as a formatted PDF (`outputs/linkedin_summary.pdf`).
- **Job Description Match & Skill Gap Analyzer:** Paste a target JD to compute chunk-aware semantic alignment, keyword coverage, matched vs. missing terms, and optional AI tailoring advice.
- **Quick Career Prompts:** One-click prompts for technical skills, measurable impact, and tailored mock interview questions.

  <p align='center'>
    <img src="images/Thinking.png" alt="thinking" width="600">
  </p>
  <p align='center'>
    <img src="images/Reply.png" alt="response1" width="600">
  </p>
  <p align='center'>
    <img src="images/reply2.png" alt="response2" width="600">
  </p>

---

## 🧠 How It Works

1. **Upload Resume:** Extracts text from each page using `pdfplumber` and detects file changes automatically.
2. **Overlapping Chunking & Embeddings:** Splits resume text into overlapping word chunks and embeds them locally with `all-MiniLM-L6-v2` (`sentence-transformers`).
3. **FAISS Vector Search:** Stores L2-normalized embeddings in FAISS (`IndexFlatL2`) to retrieve top-K excerpts with cosine similarity scores.
4. **Grounded Generation:** Combines retrieved resume excerpts + recent chat turns and queries a local LLM via `ollama`.
5. **JD Match & Export:** Compares resume chunks against pasted Job Descriptions for skill-gap analysis and exports LinkedIn summaries to PDF via `fpdf`.

---

## 📦 Tech Stack

- **Frontend:** Streamlit
- **Local LLM Runtime:** Ollama (e.g., `llama3`, `llama3.2`, `mistral`)
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Index:** FAISS (`faiss-cpu`)
- **PDF Parsing & Export:** `pdfplumber`, `fpdf`
- **Testing:** `pytest` + Streamlit `AppTest`

---

## 📁 Project Structure

```text
localrag-resume-analyzer/
├── app.py              # Streamlit UI (Chat, LinkedIn Summary, JD Match tabs)
├── utils.py            # PDF parsing, chunking, FAISS RAG, JD analyzer & PDF export
├── test_utils.py       # Unit and UI smoke tests (pytest)
├── requirements.txt    # Python dependencies
├── images/             # UI screenshots
└── README.md
```

---

## 🛠 Installation & Setup

### Step 1: Clone the repository
```bash
git clone https://github.com/<your-username>/localrag-resume-analyzer.git
cd localrag-resume-analyzer
```

### Step 2: Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
```

### Step 3: Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Install Ollama and pull a model
1. Download Ollama from [ollama.com](https://ollama.com) (or `brew install ollama` on macOS).
2. Start the Ollama server and pull a model:
   ```bash
   ollama serve
   ollama pull llama3
   ```

### Step 5: Run the app
```bash
streamlit run app.py
```

---

## 🧪 Running Tests

Run the unit and Streamlit UI test suite with:
```bash
pytest -v test_utils.py
```

---

## 🙌 Acknowledgements

Built upon the initial starter concept from [DIVYANSH-TEJA-09/Ask-Your-Resume](https://github.com/DIVYANSH-TEJA-09/Ask-Your-Resume), extended with macOS OpenMP/FAISS stability fixes, overlapping chunk retrieval, citation scores, dynamic model & re-upload handling, LinkedIn PDF export, Job Description gap analysis, and automated tests.
