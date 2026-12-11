"""
Gemini API Diagnostic (2 calls only, 10s pause, no retries)
------------------------------------------------------------
a. Tiny call with no tools: "Reply with the word ok"
b. Tiny call with google_search grounding tool:
   "What is the registered office address of Wakefit Innovations?"

Usage:
    ./venv/bin/python check_gemini.py
"""

import time
from google import genai
from google.genai import types as genai_types

from config import GEMINI_API_KEY, GEMINI_MODEL


def main() -> None:
    print(f"Model: {GEMINI_MODEL}")
    if not GEMINI_API_KEY:
        print("ERROR: GEMINI_API_KEY is not set.")
        return

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=genai_types.HttpOptions(api_version="v1beta"),
    )

    print("\n--- Call A (no tools) ---")
    try:
        r1 = client.models.generate_content(
            model=GEMINI_MODEL,
            contents="Reply with the word ok",
        )
        print(f"SUCCESS | Model: {GEMINI_MODEL} | Response: {(r1.text or '').strip()}")
    except Exception as exc:
        print(f"FAILED | Model: {GEMINI_MODEL} | Full error:\n{type(exc).__name__}: {exc}")

    print("\nWaiting 10 seconds before Call B...")
    time.sleep(10)

    print("\n--- Call B (with google_search grounding) ---")
    try:
        r2 = client.models.generate_content(
            model=GEMINI_MODEL,
            contents="What is the registered office address of Wakefit Innovations?",
            config=genai_types.GenerateContentConfig(
                tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
                temperature=0.0,
            ),
        )
        print(f"SUCCESS | Model: {GEMINI_MODEL} | Response: {(r2.text or '').strip()}")
    except Exception as exc:
        print(f"FAILED | Model: {GEMINI_MODEL} | Full error:\n{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
