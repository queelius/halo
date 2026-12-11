"""Render each task with an explicit date and reasoning setting before inference."""

import hashlib
import json

from jinja2.sandbox import ImmutableSandboxedEnvironment

from harmony_mirage.inference import CHAT_TEMPLATE

DAY = "2026-12-11"
TEMPLATE = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(CHAT_TEMPLATE.read_text())


def encode(task, tokenizer, effort):
    text = TEMPLATE.render(
        messages=task.messages,
        add_generation_prompt=True,
        reasoning_effort=effort,
        strftime_now=lambda _: DAY,
    )
    if f"Current date: {DAY}" not in text or f"Reasoning: {effort}" not in text:
        raise ValueError("A controlled template field was not honored")
    return tokenizer.encode(text, add_special_tokens=False)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
