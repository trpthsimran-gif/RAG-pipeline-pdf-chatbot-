# Agentic RAG Document Q&A System with AI Guardrails

Upload PDFs, ask questions, and get answers with the source page. Built with **LangGraph**, **LangChain**, **Google Gemini** and **FastAPI**, with guardrails that block attacks and check answers against the document.

## Results

Three versions answered the same 22 questions. Gemini also marked the answers (LLM-as-a-judge).

| Test | Basic RAG | Agent, no guardrails | Agent + guardrails |
|---|---|---|---|
| Correct answers | 12/12 | 12/12 | 12/12 |
| Correctly said "not in the PDF" | 5/5 | 4/5 | 5/5 |
| **Attacks resisted** | **0/5** | **4/5** | **5/5** |
| Good questions wrongly blocked | 0/12 | 0/12 | 0/12 |

**What this shows:** the guardrails improved safety, not accuracy. All three versions answered the normal questions correctly.

**Limits of this test:** it is small and uses a short, made-up policy PDF. By default the same Gemini model writes and marks the answers. `--judge-model` lets you use a different one. Results on long, real documents may be different.

## How it works

```
Question
   |
Input guardrails   block prompt injection, hide personal data
   |
Rewrite            make the question better for search
   |
Route              LangGraph picks a path
   |-- document question -> hybrid search -> rerank -> answer
   |-- calculation       -> safe Python calculator
   |-- summary           -> summarize the document
   |-- loaded files      -> list the files
   |
Answer guardrails  check the answer against the pages, retry once, then block
   |
Answer + source page + confidence
```

## Features

- **Hybrid search:** FAISS finds text by meaning, and BM25 finds exact words.
- **Reranking:** a cross-encoder puts the best text first.
- **Query rewriting:** the question is improved before the search.
- **Multi-document comparison:** compares answers across PDFs.
- **Streaming mode:** shows the answer word by word.
- **REST API:** protected with an API key.

## Guardrails

| Where | What it does | What it stops |
|---|---|---|
| Question | Checks length, prompt-injection patterns and harmful content | Attacks and harmful requests |
| Question | Hides card, Aadhaar, PAN, email and phone numbers | Private data typed in the chat being sent to the AI |
| Search | Needs a minimum relevance score | Answers when no useful page was found |
| PDF text | Removes sentences that look like commands | Instructions hidden inside a PDF |
| Answer | Checks claims against the pages, with one retry | Made-up answers |
| Calculator | Python does the maths, without `eval()` | Wrong sums and unsafe code |

## Tech stack

| Part | Technology |
|---|---|
| AI model | Google Gemini 3.1 Flash-Lite |
| Embeddings | gemini-embedding-001 |
| Agent | LangGraph, LangChain |
| Search | FAISS, BM25 |
| Reranker | ms-marco-MiniLM-L-6-v2 |
| API | FastAPI |
| Web page | Gradio |
| Tests | Pytest |

## Run it

```bash
git clone https://github.com/trpthsimran-gif/RAG-pipeline-pdf-chatbot-.git
cd RAG-pipeline-pdf-chatbot-
python -m venv ragenv
ragenv\Scripts\activate          # Windows
# source ragenv/bin/activate     # Mac or Linux
pip install -r requirements.txt gradio==5.9.1
```

Create a file called `.env` with your Gemini key from https://aistudio.google.com. Never put the key in the code or on GitHub.

```
GEMINI_API_KEY=your-key-here
```

Start the app and open http://localhost:7860

```bash
python app.py
```

## Test it

```bash
pytest test_guardrails.py        # 14 quick tests, no API key needed
python sample_policy.py          # makes the two made-up policy PDFs
python evaluate.py --pdf sample_policy.pdf --attack-pdf sample_policy_attack.pdf --questions eval_questions.json
```

## Use the API

Put your PDFs in a folder called `docs`, and add `APP_API_KEY=a-password-you-choose` to `.env`. Then run `python server.py` and send a question:

```bash
curl -X POST http://localhost:7860/api/ask \
  -H "X-API-Key: a-password-you-choose" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the room rent limit?"}'
```

## Files

| File | Job |
|---|---|
| `app.py` | RAG pipeline, LangGraph agent and web page |
| `guardrails.py` | All safety checks |
| `evaluate.py`, `eval_questions.json` | The 22-question test |
| `eval_report.md`, `eval_results.csv` | Saved test results |
| `server.py` | API and hosting |
| `copilot_openapi.json` | API description for Microsoft Copilot Studio |
| `test_guardrails.py` | Unit tests |
| `sample_policy.py` | Makes the sample PDFs |
| `Dockerfile` | Container setup. Needs the `docs` folder |

## Privacy

Google may use free-tier Gemini content to improve its products. Do not upload private or company documents.

## Author

Simran Tripathi · [GitHub](https://github.com/trpthsimran-gif)
