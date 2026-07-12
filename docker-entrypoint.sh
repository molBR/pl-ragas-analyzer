#!/bin/sh
# Boots the in-container Ollama, guarantees the embedding model is pulled,
# then execs whatever command was given (default: the map server).
set -e

ollama serve >/tmp/ollama.log 2>&1 &

python - <<'PY'
import json
import os
import time
import urllib.request

url = os.getenv("OLLAMA_URL", "http://localhost:11434")
for _ in range(120):
    try:
        urllib.request.urlopen(f"{url}/api/tags", timeout=3)
        break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("ollama did not come up — see /tmp/ollama.log")

# EMBED_MODEL_PULL can be a comma-separated list, e.g. "bge-m3,mistral"
wanted = [m.strip() for m in os.getenv("EMBED_MODEL_PULL", "bge-m3").split(",") if m.strip()]
tags = json.load(urllib.request.urlopen(f"{url}/api/tags"))["models"]
have = [t["name"] for t in tags]
for model in wanted:
    if any(name.startswith(model) for name in have):
        continue
    print(f"pulling {model} (primeira execução; pode demorar)...", flush=True)
    req = urllib.request.Request(
        f"{url}/api/pull",
        data=json.dumps({"name": model}).encode(),
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req).read()  # blocks until the pull finishes
    print(f"{model} pronto", flush=True)
PY

exec "$@"
