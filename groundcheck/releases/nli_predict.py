"""Score public premise-hypothesis pairs with the two frozen local encoders."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


def encode_all(pairs: dict[str, list[str]], ref: dict, batch: int) -> dict:
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    path = snapshot_download(
        ref["repo"],
        revision=ref["revision"],
        token=False,
        allow_patterns=["*.json", "spm.model", "model.safetensors"],
        ignore_patterns=["*/*"],
    )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    net = (
        AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .to("cuda")
        .float()
        .eval()
    )
    labels = {str(i): label.lower() for i, label in net.config.id2label.items()}
    if labels != ref["labels"] or sorted(labels.values()) != [
        "contradiction",
        "entailment",
        "neutral",
    ]:
        raise ValueError("Encoder labels changed")
    with torch.inference_mode():
        keys = list(pairs)
        prem, hyp = zip(*(pairs[k] for k in keys), strict=True)
        tokens = tokenizer(list(prem), list(hyp), padding=False, truncation=False)
        order = sorted(range(len(keys)), key=lambda i: len(tokens["input_ids"][i]))
        limit = len(tokens["input_ids"][order[-1]])
        if limit > 512:
            raise ValueError("Unplanned truncation")
        probs = {}
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            batch_inputs = tokenizer.pad(
                {k: [v[i] for i in idx] for k, v in tokens.items()},
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            scores = net(**batch_inputs).logits.float().softmax(-1).cpu().tolist()
            for i, row in zip(idx, scores, strict=True):
                probs[keys[i]] = {labels[str(j)]: p for j, p in enumerate(row)}
            if s % (batch * 20) == 0 or len(probs) == len(keys):
                print("::clab::progress", f"{len(probs)}/{len(keys)}", flush=True)  # noqa: T201
    return {"outputs": probs, "reference": ref, "max_length": limit}


def main() -> None:
    import torch  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--expected", required=True)
    opts = parser.parse_args()
    raw = Path("pairs.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != opts.expected:
        raise ValueError("Changed pairs")
    pairs = json.loads(raw)
    models = json.loads(Path(__file__).with_name("nli_refs.json").read_bytes())
    meta = {
        "device": torch.cuda.get_device_name(),
        "sha256": opts.expected,
        "versions": {p: version(p) for p in ["torch", "transformers", "tokenizers", "safetensors"]},
    }
    out = Path("readers")
    out.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    for key, ref in models.items():
        print("Reader", key, flush=True)  # noqa: T201
        result = encode_all(pairs, ref, opts.batch)
        (out / (key + ".json")).write_text(json.dumps(dict(meta=meta, **result)) + "\n")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
