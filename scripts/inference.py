"""Inference script for the SMS spam detection LLM service.

Sends 10 sample SMS messages to the deployed FastAPI service and prints results.
Saves an inference report to inference_report.md.
"""

import json
import requests

SERVICE_URL = "http://localhost:8000"

SYSTEM_PROMPT = """You are an SMS spam classifier.
Analyze the given SMS message and determine if it is spam or legitimate (ham).
Respond ONLY with a JSON object in this exact format:
{"reasoning": "<brief explanation>", "verdict": <0 or 1>}
Where verdict=1 means SPAM and verdict=0 means HAM (legitimate)."""

SAMPLE_MESSAGES = [
    "Congratulations! You've won a £1000 Tesco gift card. Click here to claim now!",
    "Hey, are we still on for dinner tonight at 7?",
    "FREE entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005.",
    "I'll be home late, don't wait up for me.",
    "URGENT! Your mobile number has been awarded a £2000 prize! Call 09061743811 to claim.",
    "Can you pick up some milk on your way home?",
    "You have been selected to receive a free ringtone! Text YES to 80488.",
    "Meeting is rescheduled to 3pm tomorrow. Please confirm attendance.",
    "Win a Nokia 6230 & £500 cash! Send YES to 87021 now! T&C apply.",
    "Happy birthday! Hope you have a wonderful day!",
]


def send_request(prompt: str, system: str = SYSTEM_PROMPT) -> dict:
    """Send a single message to the LLM service and return the parsed response.

    Args:
        prompt: The SMS text to classify.
        system: System prompt to guide the model's behavior.

    Returns:
        dict with 'response' (raw text), 'verdict' (0/1 or None), 'reasoning' (str or None).

    Raises:
        requests.exceptions.RequestException: If the service is unreachable.
    """
    payload = {"prompt": prompt, "system": system, "temperature": 0.0}
    r = requests.post(f"{SERVICE_URL}/chat", json=payload, timeout=120)
    r.raise_for_status()
    raw = r.json()["response"]

    verdict = None
    reasoning = None
    try:
        # Extract JSON from response (model may wrap it in markdown)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(raw[start:end])
            verdict = int(parsed.get("verdict", -1))
            reasoning = parsed.get("reasoning", "")
    except (json.JSONDecodeError, ValueError):
        pass

    return {"response": raw, "verdict": verdict, "reasoning": reasoning}


def check_health() -> bool:
    """Check if the LLM service is healthy.

    Returns:
        True if the service responds with status ok, False otherwise.
    """
    try:
        r = requests.get(f"{SERVICE_URL}/health", timeout=10)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except requests.exceptions.RequestException:
        return False


def run_inference(messages: list[str]) -> list[dict]:
    """Run inference on a list of SMS messages.

    Args:
        messages: List of SMS text strings to classify.

    Returns:
        List of dicts with keys: 'message', 'verdict', 'reasoning', 'raw_response'.
    """
    results = []
    for i, msg in enumerate(messages, 1):
        print(f"[{i}/{len(messages)}] Classifying: {msg[:60]}...")
        try:
            out = send_request(msg)
            result = {
                "message": msg,
                "verdict": out["verdict"],
                "reasoning": out["reasoning"],
                "raw_response": out["response"],
            }
            label = "SPAM" if out["verdict"] == 1 else "HAM" if out["verdict"] == 0 else "UNKNOWN"
            print(f"         → {label}: {out['reasoning']}\n")
        except Exception as e:
            result = {
                "message": msg,
                "verdict": None,
                "reasoning": None,
                "raw_response": str(e),
            }
            print(f"         → ERROR: {e}\n")
        results.append(result)
    return results


def save_report(results: list[dict], path: str = "inference_report.md") -> None:
    """Save inference results as a markdown report with two columns.

    Args:
        results: List of result dicts from run_inference().
        path: Output file path for the markdown report.
    """
    lines = [
        "# Inference Report — SMS Spam Detection",
        "",
        "| # | SMS Message | Verdict | Reasoning |",
        "|---|-------------|---------|-----------|",
    ]
    for i, r in enumerate(results, 1):
        msg = r["message"].replace("|", "\\|")
        verdict = "SPAM" if r["verdict"] == 1 else "HAM" if r["verdict"] == 0 else "UNKNOWN"
        reasoning = (r["reasoning"] or r["raw_response"] or "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {i} | {msg} | **{verdict}** | {reasoning} |")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Report saved to {path}")


if __name__ == "__main__":
    print("=== SMS Spam Detection Inference ===\n")

    if not check_health():
        print("ERROR: LLM service is not reachable at", SERVICE_URL)
        print("Make sure the Docker container is running: docker compose up -d")
        raise SystemExit(1)

    print("Service is healthy. Running inference on 10 sample messages...\n")
    results = run_inference(SAMPLE_MESSAGES)
    save_report(results)
