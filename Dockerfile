FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/hf

# Small CPU-only version of torch, then everything else
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gradio==5.9.1

# Save the ranking model inside the image so the app starts faster
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1

COPY app.py guardrails.py server.py ./
COPY docs ./docs
ENV PORT=8080
CMD ["python", "server.py"]
