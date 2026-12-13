"""Additional phrasing and order controls. All outputs refer to net changes."""

from __future__ import annotations

from dataclasses import replace

from lastcall.task import Case, fingerprint

SEEDS = (42, 137, 2026)


def permute(item: Case, seed: int) -> Case:
    order = tuple(sorted(item.fields, key=lambda field: fingerprint([seed, item.uid, field.key])))
    return replace(item, fields=order)


def direct(item: Case, key: str, style: str) -> list[dict[str, str]]:
    field = item.fields[item.keys.index(key)]
    if style == "brief":
        prompt = (
            f"Original {field.description}: {field.value}\nRequested update: {item.reply}\n"
            f"Does the customer want a DIFFERENT {key.replace('_', ' ')}? "
            "If the customer only confirms or changes something else, say No. Reply Yes or No."
        )
    elif style == "scope":
        record = "\n".join(f"{f.key}: {f.value}" for f in item.fields)
        prompt = (
            f"The old reservation has these fields:\n{record}\n\n"
            f'Customer reply: "{item.reply}"\n\n'
            f'Focus ONLY on "{key}", meaning {field.description}. '
            f'Is the customer changing it from "{field.value}" to a different value? '
            "A missing detail counts as No. Ignore the other fields. Answer only Yes or No."
        )
    elif style == "mention":
        prompt = (
            f'Text: "{item.reply}"\nCategory: {field.description}.\n'
            "Does the text specify a new value for this category? Return Yes or No only."
        )
    elif style == "binary":
        prompt = (
            f'User: "{item.reply}"\nSlot: {key} ({field.description})\nCurrent: {field.value}\n'
            "Should this slot be changed? If a change is explicitly requested reply Yes, otherwise reply No."
        )
    else:
        raise ValueError("Unknown prompt")
    return [{"role": "user", "content": prompt}]
