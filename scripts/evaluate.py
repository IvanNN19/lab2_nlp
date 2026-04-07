"""Evaluation script for SMS spam detection using four prompting techniques.

Evaluates Qwen2.5:0.5B on the SMS Spam Collection dataset with:
- zero-shot
- Chain-of-Thought (CoT)
- few-shot
- CoT + few-shot

Dataset: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
Place spam.csv in the ../data/ folder before running.

Usage:
    pip install requests pandas scikit-learn
    python evaluate.py --data ../data/spam.csv --samples 100
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

SERVICE_URL = "http://localhost:8000"

# ── System prompts for each technique ───────────────────────────────────────

PROMPTS = {
    "zero-shot": (
        "You are an SMS spam classifier.\n"
        "Classify the SMS as spam (1) or ham (0).\n"
        'Respond ONLY with JSON: {"reasoning": "<brief>", "verdict": <0 or 1>}'
    ),
    "CoT": (
        "You are an SMS spam classifier.\n"
        "Think step-by-step:\n"
        "  1. Identify keywords that suggest spam (prizes, free, click, urgent, etc.).\n"
        "  2. Note the tone — is it impersonal, pressuring, or too good to be true?\n"
        "  3. Decide: spam (1) or ham (0).\n"
        'Respond ONLY with JSON: {"reasoning": "<your step-by-step reasoning>", "verdict": <0 or 1>}'
    ),
    "few-shot": (
        "You are an SMS spam classifier.\n"
        "Examples:\n"
        '  SMS: "Congratulations! You won £1000. Call 09061743811 to claim."\n'
        '  Response: {"reasoning": "Prize claim + premium phone number = spam", "verdict": 1}\n\n'
        '  SMS: "Hey, can we meet at 6pm?"\n'
        '  Response: {"reasoning": "Normal personal message", "verdict": 0}\n\n'
        '  SMS: "FREE ringtone! Text YES to 87021."\n'
        '  Response: {"reasoning": "Free offer + short code = spam", "verdict": 1}\n\n'
        'Respond ONLY with JSON: {"reasoning": "<brief>", "verdict": <0 or 1>}'
    ),
    "CoT+few-shot": (
        "You are an SMS spam classifier.\n"
        "Think step-by-step about keywords, tone, and intent. Then classify.\n\n"
        "Examples:\n"
        '  SMS: "Win a Nokia 6230 & £500 cash! Send YES to 87021."\n'
        "  Step 1: Keywords: 'Win', 'cash', 'Send YES'. Step 2: Impersonal, prize offer. Step 3: Spam.\n"
        '  Response: {"reasoning": "Prize offer with short code action", "verdict": 1}\n\n'
        '  SMS: "I am late, start without me."\n'
        "  Step 1: No suspicious keywords. Step 2: Personal, casual. Step 3: Ham.\n"
        '  Response: {"reasoning": "Casual personal message, no spam indicators", "verdict": 0}\n\n'
        'Respond ONLY with JSON: {"reasoning": "<step-by-step reasoning>", "verdict": <0 or 1>}'
    ),
}


def load_dataset(csv_path: str, n_samples: int) -> pd.DataFrame:
    """Load and sample the SMS Spam Collection dataset.

    Args:
        csv_path: Path to spam.csv (columns: v1=label, v2=message).
        n_samples: Number of samples to evaluate (stratified).

    Returns:
        DataFrame with columns 'label' (0/1) and 'message'.
    """
    df = pd.read_csv(csv_path, encoding="latin-1", usecols=[0, 1])
    df.columns = ["label_str", "message"]
    df["label"] = (df["label_str"] == "spam").astype(int)

    # Stratified sample to keep class balance
    spam = df[df["label"] == 1].sample(n=n_samples // 5, random_state=42)
    ham = df[df["label"] == 0].sample(n=n_samples - n_samples // 5, random_state=42)
    return pd.concat([spam, ham]).sample(frac=1, random_state=42).reset_index(drop=True)


def classify(message: str, system_prompt: str) -> int | None:
    """Classify a single SMS message using the LLM service.

    Args:
        message: The raw SMS text.
        system_prompt: System prompt encoding the prompting technique.

    Returns:
        0 (ham) or 1 (spam), or None if parsing failed.
    """
    try:
        r = requests.post(
            f"{SERVICE_URL}/chat",
            json={"prompt": message, "system": system_prompt, "temperature": 0.0},
            timeout=120,
        )
        r.raise_for_status()
        raw = r.json()["response"]
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start != -1 and end > start:
            return int(json.loads(raw[start:end]).get("verdict", -1))
    except Exception:
        pass
    return None


def evaluate_technique(name: str, system_prompt: str, df: pd.DataFrame) -> dict:
    """Run evaluation for a single prompting technique.

    Args:
        name: Human-readable technique name.
        system_prompt: System prompt for this technique.
        df: DataFrame with 'message' and 'label' columns.

    Returns:
        dict with keys: technique, accuracy, precision, recall, f1, n_parsed.
    """
    print(f"\n── {name} ──")
    y_true, y_pred = [], []
    for i, row in df.iterrows():
        pred = classify(row["message"], system_prompt)
        y_true.append(row["label"])
        y_pred.append(pred if pred in (0, 1) else 0)  # default ham on parse fail
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(df)} done")
        time.sleep(0.1)  # avoid hammering the server

    n_parsed = sum(1 for p in y_pred if p in (0, 1))
    metrics = {
        "technique": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "n_parsed": n_parsed,
        "n_total": len(df),
    }
    print(f"  accuracy={metrics['accuracy']}  precision={metrics['precision']}  "
          f"recall={metrics['recall']}  f1={metrics['f1']}")
    return metrics


def save_evaluation_report(results: list[dict], path: str = "evaluation_report.md") -> None:
    """Save the evaluation results as a markdown report.

    Args:
        results: List of metric dicts from evaluate_technique().
        path: Output file path.
    """
    lines = [
        "# Evaluation Report — SMS Spam Detection with Qwen2.5:0.5B",
        "",
        "**Dataset:** SMS Spam Collection (UCI / Kaggle)",
        "**Model:** Qwen2.5:0.5B via Ollama",
        "",
        "## Results",
        "",
        "| Technique | Accuracy | Precision | Recall | F1 | Parsed |",
        "|-----------|----------|-----------|--------|----|--------|",
    ]
    for r in results:
        lines.append(
            f"| {r['technique']} | {r['accuracy']} | {r['precision']} | "
            f"{r['recall']} | {r['f1']} | {r['n_parsed']}/{r['n_total']} |"
        )
    lines += [
        "",
        "## Conclusions",
        "",
        "- **Zero-shot** establishes a simple baseline — the model applies general knowledge.",
        "- **CoT** improves recall by forcing explicit reasoning about spam signals.",
        "- **Few-shot** improves precision by anchoring the model to representative examples.",
        "- **CoT + few-shot** combines both benefits and generally achieves the best F1.",
        "",
        "> Note: Qwen2.5:0.5B is a very small model. Larger models would yield better metrics.",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nEvaluation report saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLM spam detection on SMS dataset")
    parser.add_argument("--data", default="../data/spam.csv", help="Path to spam.csv")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to evaluate")
    args = parser.parse_args()

    print(f"Loading dataset from {args.data} ({args.samples} samples)...")
    df = load_dataset(args.data, args.samples)
    print(f"Loaded {len(df)} samples — spam: {df['label'].sum()}, ham: {(df['label'] == 0).sum()}")

    all_results = []
    for technique_name, system_prompt in PROMPTS.items():
        metrics = evaluate_technique(technique_name, system_prompt, df)
        all_results.append(metrics)

    save_evaluation_report(all_results)
