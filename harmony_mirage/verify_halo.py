"""Exercise the four recipes, the SFT loss mask and offline row rendering in the Halo image."""

import argparse
from pathlib import Path

from datasets import Dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from trl import SFTConfig

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from harmony_mirage.inference import CHAT_TEMPLATE, MODEL_ID, MODEL_REVISION
from scripts.training.grpo.offline import render_offline_grpo_row

CONFIGS = Path(__file__).parent / "configs"


def verify(tokenizer_path: str = MODEL_ID) -> None:
    revision = MODEL_REVISION if tokenizer_path == MODEL_ID else None
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, revision=revision)
    tokenizer.chat_template = CHAT_TEMPLATE.read_text()
    eos = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(tokenizer_path, revision=revision),
        GenerationConfig.from_pretrained(tokenizer_path, revision=revision),
    )
    prompt = [{"role": "system", "content": "Use Python."}, {"role": "user", "content": "Print five."}]
    for path in sorted(CONFIGS.glob("*.yaml")):
        sft = path.name.startswith("sft_")
        classes = (SFTScriptArguments, SFTConfig) if sft else (OfflineGRPOScriptArguments, OfflineGRPOConfig)
        parser = HaloArgumentParser((*classes, ModelArguments, ParallelismArguments))
        values = parser.load_values([str(path), "--use_cpu=true"])
        args, cfg, model, _ = parser.parse_dict(values)
        assert model.model_revision == MODEL_REVISION
        if sft:
            collator = DataCollatorForCompletionOnlyLM(
                args.assistant_message_template, tokenizer=tokenizer, eos_token_ids=eos
            )
            for thinking in ("Test analysis.", ""):
                assistant = {"role": "assistant", "thinking": thinking, "content": "print(5)"}
                row = Dataset.from_list([{"messages": [*prompt, assistant]}])[0]
                ids = tokenize_training_row(row, tokenizer, eos, conversation_field=args.conversation_field)[
                    "input_ids"
                ]
                labels = collator([{"input_ids": ids}])["labels"][0].tolist()
                trained = tokenizer.decode([label for label in labels if label != -100])
                analysis = "<|start|>assistant<|channel|>analysis<|message|>Test analysis.<|end|>"
                final = "<|start|>assistant<|channel|>final<|message|>print(5)<|return|>"
                expected = (analysis if thinking else "") + final
                assert tokenizer.decode(ids).endswith(expected)
                assert trained == expected, "SFT loss mask differs from the intended assistant channels"
        else:
            raw = "<|channel|>analysis<|message|>" + " x" * (
                3072 - len(tokenizer.encode("<|channel|>analysis<|message|>", add_special_tokens=False))
            )
            complete = "<|channel|>final<|message|>print(5)<|return|>"
            suffixes = [raw, complete, raw, complete]
            row = {
                "prompt": prompt,
                "completions": [[{"role": "assistant", "content": "", "raw_completion": s}] for s in suffixes],
                "rewards": [0.0, 1.0, 0.0, 1.0],
            }
            rendered = render_offline_grpo_row(row, tokenizer, None, None)
            tokens = tokenize_offline_grpo_rows(
                {k: [v] for k, v in rendered.items()},
                [0],
                processing_class=tokenizer,
                max_prompt_length=cfg.max_prompt_length,
                max_completion_length=cfg.max_completion_length,
                advantage_method=cfg.advantage_method,
                best_completion_emphasis=cfg.best_completion_emphasis,
                drop_degenerate_groups=cfg.drop_degenerate_groups,
                eos_token_ids=eos,
            )
            expected_ids = [tokenizer.encode("<|start|>assistant" + s, add_special_tokens=False) for s in suffixes]
            assert tokens["completion_input_ids"] == expected_ids, "GRPO changed the sampled completion"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer", default=MODEL_ID)
    verify(cli.parse_args().tokenizer)
