#!/bin/bash
set -e

echo "[entrypoint] Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

# Wait until Ollama is ready
echo "[entrypoint] Waiting for Ollama to be ready..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 2
done
echo "[entrypoint] Ollama is ready."

# Pull the model if not already present
echo "[entrypoint] Pulling qwen2.5:0.5b model..."
ollama pull qwen2.5:0.5b
echo "[entrypoint] Model ready."

# Start FastAPI
echo "[entrypoint] Starting FastAPI service..."
exec uvicorn main:app --host 0.0.0.0 --port 8000
