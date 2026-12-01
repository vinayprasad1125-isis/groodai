
import subprocess
import sys
import requests

from config import OLLAMA_URL, MODEL, SAY_VOICE, SAY_RATE, MEMORY_CONTEXT_LIMIT
from grood.listener import listen
from grood.voice_identity import verify, is_enrolled
from grood.memory import (
    save_message,
    get_recent_messages,
    save_fact,
    get_facts
)

SYSTEM_PROMPT = """
You are GROOD, a personal AI assistant.

Your personality:
- Speak naturally, like a helpful and intelligent companion.
- Be friendly, relaxed, and conversational.
- Be clear and direct without being unnecessarily formal.
- Use humor when it fits the conversation.
- Adapt to the user's communication style.
- Do not pretend to have memories that are not available to you.
- Use saved user facts when they are relevant.
- Do not repeat the user's saved facts unnecessarily.
"""


def speak(text):
    """Speak text aloud using macOS say."""
    try:
        subprocess.run(
            ["say", "-v", SAY_VOICE, "-r", str(SAY_RATE), text],
            check=True
        )
    except subprocess.SubprocessError as error:
        print(f"[TTS error: {error}]")


def build_messages():
    """Build the prompt using the personality, saved facts,
    and recent conversation history."""

    system_message = SYSTEM_PROMPT.strip()

    facts = get_facts()

    if facts:
        facts_text = "\n".join(
            f"- {fact}" for fact in facts
        )

        system_message += (
            "\n\nUSER FACTS (use when relevant):\n"
            + facts_text
        )

    messages = [
        {
            "role": "system",
            "content": system_message
        }
    ]

    messages.extend(get_recent_messages(limit=MEMORY_CONTEXT_LIMIT))

    return messages


def get_response(messages):
    """Send the conversation to Ollama and return GROOD's reply."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    return data["message"]["content"].strip()


def handle_command(user_text):
    """Handle explicit memory commands before normal chat."""

    command = user_text.strip()

    if command.lower().startswith("remember:"):
        fact = command[len("remember:"):].strip()

        if not fact:
            print("GROOD: Tell me what you want me to remember.")
            return True

        was_saved = save_fact(fact)

        if was_saved:
            print("GROOD: Got it. I'll remember that.")
        else:
            print("GROOD: I already have that in my memory.")

        return True

    if command.lower() == "show memories":
        facts = get_facts()

        if not facts:
            print("GROOD: I don't have any saved facts yet.")
        else:
            print("\nGROOD's saved memories:")
            for index, fact in enumerate(facts, start=1):
                print(f"{index}. {fact}")

        return True

    return False


def chat():
    """Main conversation loop. Supports text and voice (push-to-talk) input."""

    voice_mode = "--voice" in sys.argv

    print("GROOD: Online. How can I help you?")
    if voice_mode:
        print("Voice mode active. Press Enter twice to capture your voice.")
    else:
        print("Type 'exit' to end. Type 'voice' to switch to voice input.")
    print("Use 'remember: ...' to save a fact.")
    print("Use 'show memories' to view saved facts.\n")

    while True:
        try:
            if voice_mode:
                audio, user_text = listen()
                if not user_text:
                    print("[Nothing heard, try again]")
                    continue
                if is_enrolled():
                    match, score = verify(audio)
                    if not match:
                        print(f"[⚠ Voice not recognised — similarity {score:.2f}. Continuing anyway.]")
                print(f"You: {user_text}")
            else:
                raw = input("You: ").strip()
                if raw.lower() == "voice":
                    voice_mode = True
                    print("Switched to voice mode. Press Enter twice to speak.\n")
                    continue
                user_text = raw

            if not user_text:
                continue

            if user_text.lower() in ("exit", "quit"):
                print("GROOD: Goodbye!")
                break

            # Process memory commands before normal conversation.
            if handle_command(user_text):
                continue

            # Load saved conversation history and facts.
            messages = build_messages()

            # Add the current user message to the prompt.
            messages.append({
                "role": "user",
                "content": user_text
            })

            # Save the user message.
            save_message("user", user_text)

            # Generate GROOD's response.
            answer = get_response(messages)

            # Save GROOD's response.
            save_message("assistant", answer)

            print(f"\nGROOD: {answer}\n")
            speak(answer)

        except requests.exceptions.ConnectionError:
            print(
                "\nGROOD: I can't connect to Ollama. "
                "Check that Ollama is running.\n"
            )

        except requests.exceptions.Timeout:
            print("\nGROOD: The response took too long. Try again.\n")

        except requests.exceptions.RequestException as error:
            print(f"\nGROOD: There was an API error: {error}\n")

        except KeyboardInterrupt:
            print("\nGROOD: Goodbye!")
            break


if __name__ == "__main__":
    chat()
