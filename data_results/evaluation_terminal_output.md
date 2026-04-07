# Вывод evaluate.py — терминал

```
Loading dataset from /app/spam.csv (100 samples)...
Loaded 100 samples — spam: 20, ham: 80

── zero-shot ──
  10/100 done
  20/100 done
  30/100 done
  40/100 done
  50/100 done
  60/100 done
  70/100 done
  80/100 done
  90/100 done
  100/100 done
  accuracy=0.64  precision=0.3  recall=0.6  f1=0.4

── CoT ──
  10/100 done
  20/100 done
  30/100 done
  40/100 done
  50/100 done
  60/100 done
  70/100 done
  80/100 done
  90/100 done
  100/100 done
  accuracy=0.78  precision=0.4167  recall=0.25  f1=0.3125

── few-shot ──
  10/100 done
  20/100 done
  30/100 done
  40/100 done
  50/100 done
  60/100 done
  70/100 done
  80/100 done
  90/100 done
  100/100 done
  accuracy=0.76  precision=0.4  recall=0.4  f1=0.4

── CoT+few-shot ──
  10/100 done
  20/100 done
  30/100 done
  40/100 done
  50/100 done
  60/100 done
  70/100 done
  80/100 done
  90/100 done
  100/100 done
  accuracy=0.76  precision=0.4333  recall=0.65  f1=0.52

Evaluation report saved to evaluation_report.md
```

## Итоговая таблица

| Техника | Accuracy | Precision | Recall | F1 |
|---------|----------|-----------|--------|----|
| Zero-shot | 0.64 | 0.30 | 0.60 | 0.40 |
| CoT | 0.78 | 0.42 | 0.25 | 0.31 |
| Few-shot | 0.76 | 0.40 | 0.40 | 0.40 |
| **CoT + few-shot** | **0.76** | **0.43** | **0.65** | **0.52** |

Модель: `qwen2.5:0.5b` · Датасет: SMS Spam Collection · Выборка: 100 сообщений
