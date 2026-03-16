import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load .env from the same directory as this script (override system env vars)
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Get API key from environment
api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    print("Error: GEMINI_API_KEY not found in .env file")
    sys.exit(1)

# Initialize OpenAI client with Gemini's OpenAI-compatible endpoint
client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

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


def ask_gemini(question: str) -> str:
    """Send a question to Gemini with full conversation history and return the response."""
    # Add the new user message to history
    conversation_history.append({"role": "user", "content": question})

    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history
        response = client.chat.completions.create(
            model="gemini-2.5-flash",
            messages=messages
        )
        assistant_reply = response.choices[0].message.content
        # Save assistant response to history
        conversation_history.append({"role": "assistant", "content": assistant_reply})
        save_history()
        return assistant_reply
    except Exception as e:
        # Remove the failed user message from history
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
        role = "You" if msg["role"] == "user" else "Gemini"
        print(f"  {role}: {msg['content'][:100]}{'...' if len(msg['content']) > 100 else ''}")
    print(f"--- {len(conversation_history)} messages ---\n")


def main():
    # Load previous conversation history from disk
    load_history()

    if len(sys.argv) > 1:
        # Question provided as command line argument
        question = " ".join(sys.argv[1:])
        answer = ask_gemini(question)
        print(answer)
    else:
        # Interactive mode
        print("Gemini Chat (with memory) - Type 'exit' to quit")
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
                answer = ask_gemini(question)
                print(f"\nGemini: {answer}")    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break

if __name__ == "__main__":
    main()
