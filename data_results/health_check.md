# Health Check — сервис работает

## GET /health

```bash
curl http://localhost:8000/health
```

```json
{
    "status": "ok",
    "ollama_reachable": true
}
```

Сервис запущен, Ollama доступна.

---

## POST /chat — пример: спам

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "You won £1000! Call 09061743811 now to claim your prize!", ...}'
```

```json
{
    "response": "{\"reasoning\": \"This message is clearly a call for action, asking recipients to contact the sender via phone. It does not contain any spammy language...\", \"verdict\": 0}",
    "model": "qwen2.5:0.5b",
    "done": true
}
```

> Zero-shot модель ошиблась на явном спаме — именно поэтому CoT+few-shot даёт лучший F1.

---

## POST /chat — пример: не-спам (ham)

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hey, are we still meeting for lunch tomorrow?", ...}'
```

```json
{
    "response": "{\"reasoning\": \"The message is asking about a future event and not providing any information that would indicate it's spam. Therefore, I classify this as ham (0).\"}",
    "model": "qwen2.5:0.5b",
    "done": true
}
```

Ham распознан корректно.
