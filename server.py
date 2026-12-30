# ============================================================
# SERVER - used when the app is online. It runs two things:
#   /           the chat web page (from app.py)
#   /api/ask    an address that Copilot can send questions to
#
# Copilot answers come from the PDFs inside the "docs" folder.
# Run on your computer:  python server.py
# ============================================================
import glob, os, secrets, threading

import gradio as gr
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import app
import guardrails as gd

API_KEY = os.getenv("APP_API_KEY", "").strip()   # a password that you choose for Copilot
api = FastAPI(title="Policy Assistant")

_docs, _lock = None, threading.Lock()

def shared_docs():
    """Load the PDFs in the docs folder once, when the first question arrives."""
    global _docs
    with _lock:
        if _docs is None:
            message, pipe = app.build_pipeline(sorted(glob.glob("docs/*.pdf")))
            if pipe is None:
                raise RuntimeError(message)
            _docs = pipe
        return _docs

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

@api.get("/api/health")
def health():
    return {"status": "ok"}

@api.post("/api/ask")
def ask(body: Question, x_api_key: str = Header(default="")):
    if not API_KEY:
        raise HTTPException(503, "APP_API_KEY is not set on the server.")
    if not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "Wrong or missing X-API-Key.")
    try:
        result = app.ask(body.question, shared_docs())
    except Exception as e:
        print(f" api error: {e}")
        if gd.is_quota_error(e):
            raise HTTPException(429, "Gemini's free limit is used up for now. Try again later.")
        raise HTTPException(500, "Something went wrong. Check the server log.")
    pages = [] if result["blocked"] or not result["sources_text"] else [
        f"{d.metadata['source_file']}, page {d.metadata['page'] + 1}"
        for d in result["reranked_docs"]]
    return {"answer": result["answer"], "blocked": result["blocked"],
            "sources": list(dict.fromkeys(pages))}

server = gr.mount_gradio_app(api, app.demo, path="/", max_file_size="20mb")

if __name__ == "__main__":
    # On the internet the host sets PORT. On your computer only you can open it.
    online = "PORT" in os.environ
    uvicorn.run(server, host="0.0.0.0" if online else "127.0.0.1",
                port=int(os.getenv("PORT", 7860)),
                proxy_headers=True, forwarded_allow_ips="*")
