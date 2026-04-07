"""FastAPI service wrapping Ollama LLM for SMS spam detection."""

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:0.5b"

app = FastAPI(
    title="SMS Spam Detection LLM Service",
    description="Proof-of-concept LLM service for SMS spam classification using Qwen2.5:0.5B via Ollama.",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    """Request body for the /chat endpoint."""

    prompt: str
    system: str = ""
    temperature: float = 0.0


class ChatResponse(BaseModel):
    """Response body from the /chat endpoint."""

    response: str
    model: str
    done: bool


@app.get("/health")
async def health() -> dict:
    """Health check endpoint.

    Returns:
        dict: Service status and Ollama reachability flag.
    """
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False
    return {"status": "ok", "ollama_reachable": ollama_ok}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a prompt to the Ollama LLM and return its response.

    Args:
        request: ChatRequest containing the user prompt, optional system prompt,
                 and temperature setting.

    Returns:
        ChatResponse with the model's text response.

    Raises:
        HTTPException: If the Ollama server is unreachable or returns an error.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": request.prompt,
        "stream": False,
        "options": {"temperature": request.temperature},
    }
    if request.system:
        payload["system"] = request.system

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Ollama error: {exc.response.text}")
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {exc}")

    data = r.json()
    return ChatResponse(
        response=data.get("response", ""),
        model=data.get("model", MODEL_NAME),
        done=data.get("done", True),
    )
