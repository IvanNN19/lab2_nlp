# Lab 2 NLP — SMS Spam Detection

Классификация SMS-спама с помощью **Qwen2.5:0.5B** и четырёх техник промптинга.
Климов Иван, М8О-412б-22

## Стек

- Docker + Colima, Ollama, FastAPI
- Датасет: [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (5 572 SMS)

## Запуск

```bash
# Сборка
DOCKER_HOST=unix://$HOME/.colima/default/docker.sock docker build -t sms-spam-llm .

# Запуск (модель скачается автоматически, ~10 мин)
DOCKER_HOST=unix://$HOME/.colima/default/docker.sock docker run -d \
  --name sms-spam -p 8000:8000 -p 11434:11434 sms-spam-llm

# Проверка
curl http://localhost:8000/health

# Оценка
docker exec sms-spam python3 /app/evaluate.py --data /app/spam.csv --samples 100
```

## Результаты

| Техника | Accuracy | F1 |
|---------|----------|----|
| Zero-shot | 0.64 | 0.40 |
| CoT | 0.78 | 0.31 |
| Few-shot | 0.76 | 0.40 |
| **CoT + few-shot** | **0.76** | **0.52** |

Подробнее — в [evaluation_report.md](evaluation_report.md).
