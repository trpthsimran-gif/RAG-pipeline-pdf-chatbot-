---
title: Rag Pipeline Pdf Chatbot
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.9.1"
app_file: app.py
pinned: false
---

#  Agentic RAG PDF Chatbot

> **Upload any PDF → Ask anything → Get precise answers powered by LangGraph + Gemini**

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline with a **LangGraph agentic layer** that intelligently routes every question to the best handler — document search, calculator, summariser, or general knowledge.

---

##  Features

| Feature | Description |
|---|---|
|  Multi-PDF Upload** | Upload one or multiple PDFs at once via drag-and-drop |
|  Hybrid Retrieval** | Combines semantic search (FAISS) + keyword search (BM25) for better recall |
|  Cross-Encoder Re-ranking** | Re-ranks retrieved chunks using `ms-marco-MiniLM` for higher precision |
|  Query Rewriting** | Automatically rewrites your question for better retrieval before searching |
|  LangGraph Agent** | Smart routing — sends each question to the right node based on intent |
|  Confidence Score** | Shows  High /  Medium /  Low confidence for every answer |
|  Streaming Mode** | Token-by-token streaming for fast, real-time answers |
|  Source Highlighting** | Every answer shows exactly which PDF page the answer came from |
|  General Knowledge Fallback** | Off by default. Set `allow_general_knowledge` to `True` to let Gemini answer when the PDF can't |
|  Multi-doc Comparison** | Automatically detects comparison questions and answers across all loaded PDFs |

---

##  LangGraph Agent Architecture

```
User Question
      ↓
[Node 1]  rewrite_query     → Rewrites question for better retrieval
      ↓
[Node 2]  route_question    → Decides which path to take
      ↓
  ┌──────────────────────────────────────────────────────────┐
  │  retrieve → rerank → generate    (document questions)   │
  │  calculate                       (math / % / premium)   │
  │  summarize                       ("summarize the doc")  │
  │  check_docs                      ("what files loaded?") │
  │  general                         (no docs loaded)       │
  └──────────────────────────────────────────────────────────┘
      ↓
  Final Answer + Confidence Badge + Source References
```

### Agent vs Stream Mode

| |  Agent Mode |  Stream Mode |
|---|---|---|
| Routing |  Smart routing | Always retrieves |
| Confidence score | Shown |  Not shown |
| Streaming |  Full answer at once |  Token-by-token |
| Best for | Complex / varied questions | Fast simple Q&A |

---

##  Guardrails

| Where | Guardrail | What it stops |
|---|---|---|
| Question | Length, prompt-injection patterns, AI safety check | Attacks and harmful requests |
| Question | Masks card, Aadhaar, PAN, email and phone numbers | Private data typed in chat being sent to Gemini |
| Retrieval | Minimum re-ranker score | Answering when no relevant page was found |
| PDF text | Removes instruction-like sentences | Commands hidden inside a PDF |
| Answer | Every claim checked against the retrieved pages; one retry, then blocked | Hallucinated answers |
| Calculator | Python does the sum, no `eval()` | Wrong maths and unsafe code |

##  Evaluation

```bash
python sample_policy.py        # creates two small made-up policy PDFs
python evaluate.py --pdf sample_policy.pdf --attack-pdf sample_policy_attack.pdf --questions eval_questions.json
pytest test_guardrails.py      # quick tests, no API key needed
```

Three systems answer the same questions: basic RAG, this agent without guardrails, and this agent with guardrails.

---

##  Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | Google Gemini 3.1 Flash-Lite |
| **Embeddings** | gemini-embedding-001 |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **Keyword Search** | BM25 (rank-bm25) |
| **Re-ranker** | CrossEncoder — ms-marco-MiniLM-L-6-v2 |
| **Agent Framework** | LangGraph |
| **LLM Framework** | LangChain |
| **PDF Loading** | PyPDF |
| **UI** | Gradio |

---

##  Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/rag-pipeline-pdf-chatbot.git
cd rag-pipeline-pdf-chatbot
```

### 2. Create a virtual environment
```bash
python -m venv ragenv
# Windows
ragenv\Scripts\activate
# Mac / Linux
source ragenv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key (free from aistudio.google.com)

Create a `.env` file (never put the key inside `app.py`):
```bash
# .env
GEMINI_API_KEY=your-key-here
```

### 5. Run the app
```bash
python app.py
```

Open your browser at **http://localhost:7860**

---

##  How to Use

```
1. Drop your PDF(s) into the upload box (left panel)
2. Click  Process Documents  — wait ~30 seconds
3. Toggle  Agent Mode  ON for smart routing
            OFF for fast streaming
4. Type your question and click Send 
```

### Example questions to try
```
What is the pre-hospitalization period?
What are the disease categories defined?
What are the exclusions in this policy?
Is mental illness covered?
Summarize the document
What files are loaded?
Calculate 5% of 500000
Compare coverage across all uploaded documents
```

---

##  Project Structure

```
rag-pipeline-pdf-chatbot/
│
├── app.py               # Complete pipeline + Gradio UI (single file)
├── guardrails.py        # Safety checks
├── evaluate.py          # Scores the system on a question set
├── eval_questions.json  # Test questions with correct answers
├── sample_policy.py     # Makes a made-up PDF for testing
├── server.py            # Web page + API, used for hosting
├── Dockerfile           # Recipe for hosting
├── docs/                # PDFs that the API answers from
├── copilot_openapi.json # Connects the API to Copilot Studio
├── test_guardrails.py   # Unit tests
├── requirements.txt     # All dependencies
├── .env.example         # API key template
├── .gitignore           # Excludes API keys, venv, __pycache__
└── README.md            # This file
```

---

##  Configuration

All settings are in the `CONFIG` dict at the top of `app.py`:

```python
CONFIG = {
    "chunk_size"     : 1500,    # characters per chunk
    "chunk_overlap"  : 300,     # overlap between chunks
    "top_k"          : 10,      # chunks retrieved before re-ranking
    "rerank_top_k"   : 5,       # chunks kept after re-ranking
    "embedding_model": "gemini-embedding-001",
    "llm_model"      : "gemini-3.1-flash-lite",
    "reranker_model" : "cross-encoder/ms-marco-MiniLM-L-6-v2",
}
```

---

##  How RAG Works (Simple Explanation)

```
Traditional LLM:
  Question → LLM → Answer (may hallucinate)

RAG Pipeline:
  Question → Search your PDF → Find relevant chunks
           → Send chunks + question to the LLM
           → Answer grounded in your actual document
```

```
This project adds on top:
  + Hybrid search  (semantic + keyword)
  + Re-ranking     (best chunks rise to top)
  + Query rewriting (better search terms)
  + LangGraph agent (smart routing per question type)
```

---

##  API Cost

Runs on the free tier of the Gemini API, which has request limits per minute and per day.
Google may use free-tier content to improve its products, so do not upload private documents.

---

##  Roadmap / Future Improvements

- [ ] Web search fallback (DuckDuckGo / Tavily)
- [ ] Chat history persistence across sessions
- [ ] Support for DOCX, TXT, and URL ingestion
- [ ] Authentication for multi-user support

---

##  Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you'd like to change.

---

##  License

MIT License — free to use, modify, and distribute.

---

##  Author

Built by **[Simran Tripathi]**


---
