# All-in-one image: Ollama (embeddings/LLM local) + the RAG app in ONE container.
#
#   docker build -t pl-ragas .
#   docker run -d --name pl-ragas -p 8765:8765 \
#     -v "$PWD/data:/app/data" -v ollama-models:/root/.ollama \
#     --env-file .env pl-ragas
#
# First run downloads bge-m3 (~1.2GB) into the ollama-models volume, then the
# map server comes up at http://localhost:8765. Any other project command runs
# in the same image (the entrypoint always boots Ollama first), e.g.:
#   docker run --rm -v "$PWD/data:/app/data" -v ollama-models:/root/.ollama \
#     pl-ragas python sync_corpus.py

# Ollama comes from the official Docker Hub image (multi-stage copy) instead of
# the install.sh download: GitHub CDN downloads kept aborting on the VPS
# (HTTP/2 PROTOCOL_ERROR), while Docker Hub pulls are layer-cached on the server
# and resume/retry natively — after the first build it costs nothing. The GPU
# runners (CUDA/ROCm, several GB) are stripped: the deploy targets are CPU-only.
FROM ollama/ollama:latest AS ollama-src
RUN rm -rf /usr/lib/ollama/cuda* /usr/lib/ollama/rocm*

FROM python:3.11-slim

COPY --from=ollama-src /usr/bin/ollama /usr/local/bin/ollama
COPY --from=ollama-src /usr/lib/ollama /usr/local/lib/ollama

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag.py run_eval.py sync_corpus.py fetch_corpus.py ollama_embeddings.py \
     visualize_store.py store_map_template.html test_webllm.html ./
COPY experiments/ experiments/
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# data/ (Chroma store + corpus + question log) and the Ollama models are
# volumes: the store built on the host is reused as-is, nothing re-embeds
VOLUME ["/app/data", "/root/.ollama"]
EXPOSE 8765

ENV EMBED_MODEL_PULL=bge-m3

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "visualize_store.py", "--serve", "--host", "0.0.0.0"]
