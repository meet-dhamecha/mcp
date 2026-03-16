import os
import sys
import json
import requests
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the same directory as this script (override system env vars)
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Get API key from environment
api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
if not api_key:
    print("Error: ANTHROPIC_API_KEY not found in .env file")
    sys.exit(1)

# Anthropic API configuration
API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-4-5"  # Update to the latest model as needed
MAX_TOKENS = 1024

HEADERS = {
    "x-api-key": api_key,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

# File to persist conversation history across sessions
HISTORY_FILE = Path(__file__).resolve().parent / "chat_history.json"

# Conversation history to maintain context across messages
conversation_history: list[dict[str, str]] = []

SYSTEM_PROMPT = "You are a helpful assistant. Use the conversation history to maintain context and provide relevant follow-up responses."


def load_history():
    """Load conversation history from disk."""
    global conversation_history
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                conversation_history = json.load(f)
            print(f"Loaded {len(conversation_history)} messages from previous session.")
        except (json.JSONDecodeError, IOError):
            conversation_history = []


def save_history():
    """Save conversation history to disk."""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(conversation_history, f, ensure_ascii=False, indent=2)
    except IOError as e:
        print(f"Warning: Could not save history: {e}")


def ask_claude(question: str) -> str:
    """Send a question to Claude with full conversation history and return the response."""
    # Add the new user message to history
    conversation_history.append({"role": "user", "content": question})

    try:
        payload = {
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": conversation_history,
        }

        response = requests.post(API_URL, headers=HEADERS, json=payload)
        response.raise_for_status()

        data = response.json()
        # Anthropic returns content as a list of blocks
        assistant_reply = data["content"][0]["text"]

        # Save assistant response to history
        conversation_history.append({"role": "assistant", "content": assistant_reply})
        save_history()
        return assistant_reply
    except requests.exceptions.HTTPError as e:
        # Remove the failed user message from history
        conversation_history.pop()
        error_body = e.response.text if e.response else str(e)
        return f"API Error ({e.response.status_code}): {error_body}"
    except Exception as e:
        conversation_history.pop()
        return f"Error: {e}"


def clear_history():
    """Clear the conversation history and remove the saved file."""
    conversation_history.clear()
    save_history()
    print("Conversation history cleared.")


def show_history():
    """Display the current conversation history."""
    if not conversation_history:
        print("No conversation history yet.")
        return
    print("\n--- Conversation History ---")
    for msg in conversation_history:
        role = "You" if msg["role"] == "user" else "Claude"
        print(f"  {role}: {msg['content'][:100]}{'...' if len(msg['content']) > 100 else ''}")
    print(f"--- {len(conversation_history)} messages ---\n")


def main():
    # Load previous conversation history from disk
    load_history()

    if len(sys.argv) > 1:
        # Question provided as command line argument
        question = " ".join(sys.argv[1:])
        answer = ask_claude(question)
        print(answer)
    else:
        # Interactive mode
        print("Claude Chat (with memory) - Type 'exit' to quit")
        print("Commands: 'clear' = reset history, 'history' = show history")
        print("-" * 50)
        while True:
            try:
                question = input("\nYou: ").strip()
                if question.lower() in ['exit', 'quit', 'q']:
                    print("Goodbye!")
                    break
                if question.lower() == 'clear':
                    clear_history()
                    continue
                if question.lower() == 'history':
                    show_history()
                    continue
                if not question:
                    continue
                answer = ask_claude(question)
                print(f"\nClaude: {answer}")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


if __name__ == "__main__":
    main()
