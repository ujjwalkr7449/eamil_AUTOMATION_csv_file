from dotenv import load_dotenv
import pandas as pd
import requests
import time
import logging
import os

load_dotenv()

logging.basicConfig(
    filename="automation.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

INPUT_CSV = "emails.csv"
OUTPUT_CSV = "classified_emails.csv"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def call_llm(prompt, max_tokens=150):
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found")

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama3-8b-8192",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0
    }

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()

def build_classify_prompt(body):
    return (
        "Classify the following email into exactly one category: "
        "Complaint, Payment, or Query. Respond with only the category.\n\n"
        f"Email:\n{body}"
    )

def build_reply_prompt(category, body):
    return (
        f"You are a customer support assistant.\n"
        f"Category: {category}\n\n"
        f"Write a short professional reply:\n{body}"
    )

def main():
    df = pd.read_csv(INPUT_CSV)
    results = []

    for _, row in df.iterrows():
        try:
            category = call_llm(build_classify_prompt(row["body"]), 10)
            reply = call_llm(build_reply_prompt(category, row["body"]), 200)

            results.append({
                "id": row["id"],
                "sender": row["sender"],
                "subject": row["subject"],
                "body": row["body"],
                "category": category,
                "auto_reply": reply
            })

            logging.info(f"Processed email {row['id']}")
            time.sleep(0.5)

        except Exception as e:
            logging.error(e)

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print("Automation completed successfully.")

if __name__ == "__main__":
    main()
