"""Utility helpers for action parsing."""

from __future__ import annotations

import re


def is_click_action(action: str) -> bool:
    return "click" in action.lower()


def is_keyboard_action(action: str) -> bool:
    a = action.lower()
    return "key_press" in a or "keypress" in a or "key." in a


def is_scroll_action(action: str) -> bool:
    return "scroll" in action.lower()


# %% Keyboard Input
def get_key_input(action: str) -> str:
    """Parse the key input from the action."""
    if "(" in action and ")" in action:
        kin = action.split("(")[1].split(")")[0]
    else:
        kin = action
    kin = kin.replace("'", "").strip()

    if kin == "Key.space":
        return " "
    elif kin == "Key.shift":
        return ""  # upper/lower case already applied to characters
    elif kin == "Key.backspace":
        return kin
    elif kin.startswith("Key."):  # shift/ctrl/alt/cmd
        return kin + "+"
    else:
        return kin


def _is_special_token(token: str) -> bool:
    """Return True if the token represents a special key/hotkey (e.g., Key.enter, cmd+v)."""
    if not token:
        return False
    if token.startswith("Key."):
        return True
    if "+" in token:
        return True
    special_names = {"enter", "esc", "tab"}
    return token.lower() in special_names


def compose_key_input(input_list: list[str]) -> str:
    """Compose the key input from the actions, ensuring special keys are separated."""
    segments: list[dict] = []
    current_text: list[str] = []

    def flush_text():
        nonlocal current_text
        if not current_text:
            return
        text_value = "".join(current_text)
        if segments and segments[-1]["type"] == "text":
            segments[-1]["value"] += text_value
        else:
            segments.append({"type": "text", "value": text_value})
        current_text = []

    def remove_last_character():
        """Remove the last character from current text or previous text segments."""
        nonlocal current_text
        if current_text:
            current_text.pop()
            return
        for idx in range(len(segments) - 1, -1, -1):
            if segments[idx]["type"] == "text" and segments[idx]["value"]:
                segments[idx]["value"] = segments[idx]["value"][:-1]
                if not segments[idx]["value"]:
                    segments.pop(idx)
                return
            elif segments[idx]["type"] == "text":
                segments.pop(idx)

    for token in input_list:
        if token == "Key.backspace":
            remove_last_character()
            continue

        if _is_special_token(token):
            flush_text()
            segments.append({"type": "special", "value": token})
        else:
            current_text.append(token)

    flush_text()

    final_values = [segment["value"] for segment in segments if segment["value"]]
    if not final_values:
        return ""
    return " ".join(final_values)


# %% LLM
import os
import openai
from openai import OpenAI

def call_openai(prompt: str, content = None, model_name: str = "gpt-4o") -> str:
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    # print(f"[MODEL]Calling {model_name} with prompt: {prompt} and content: {content}")
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ],
            temperature=0.0,
        )
        print(f"[MODEL]Response: {response.choices[0].message.content}")
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error calling {model_name}: {type(e)}")
        print(f"Error: {e}")
        return ""

import anthropic
from anthropic import Anthropic

def call_claude(prompt: str, *, content = None, model_name: str = "claude-sonnet-4-20250514") -> str:
    # print(f"[MODEL]Calling {model_name} with prompt: {prompt} and content: {content}")
    client = Anthropic(api_key=os.environ.get("CLAUDE_API_KEY"))
    try:
        response = client.messages.create(
            model=model_name,
            max_tokens=4096,
            system=prompt,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
        )
        print(f"[MODEL]Response: {response.content[0].text}")
        return response.content[0].text

    except Exception as e:
        print(f"Error calling {model_name}: {type(e)}")
        print(f"Error: {e}")
        return ""
        
import re

def call_gemini(prompt: str, *, content = None, model_name: str = "gemini-1.5-pro") -> str:
    # print(f"[MODEL]Calling {model_name} with prompt: {prompt} and content: {content}")
    try:
        import google.generativeai as genai
    except ImportError:
        print("Error: google-generativeai package not installed. Install with: pip install google-generativeai")
        return ""
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set")
        return ""
    
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=prompt,
        )
        response = model.generate_content(
            content or "",
            generation_config={"temperature": 0.0, "max_output_tokens": 4096},
        )
        result_text = response.text
        print(f"[MODEL]Response: {result_text}")
        return result_text
    except Exception as e:
        print(f"Error calling {model_name}: {type(e)}")
        print(f"Error: {e}")
        return ""

