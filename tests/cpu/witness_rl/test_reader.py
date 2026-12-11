import hashlib
import json
from collections import Counter
from dataclasses import asdict
from itertools import product

import pytest

from witness_rl import CHECKPOINT_ID, MODEL_ID, PINNED_REVISIONS, reader_score
from witness_rl.data import MATH_NOTE, load_splits
from witness_rl.eval import TEMPLATE
from witness_rl.operations import operation_counts
from witness_rl.reader import CONDITIONS, SEEDS, Condition, cases
from witness_rl.reader_score import reader_metrics


def test_cases_have_full_unique_calculations():
    tasks = cases()
    existing = {x.question for split in load_splits().values() for x in split}
    assert len(tasks) == len({x.question for x in tasks}) == 128
    assert not existing.intersection(x.question for x in tasks)
    assert Counter((x.index // 4 % 4, x.index % 4) for x in tasks) == Counter(
        {key: 8 for key in product(range(4), range(4))}
    )
    for task in tasks:
        assert task.answer > 0 and task.answer != task.subtotal
        assert operation_counts(task.writer, str(task.subtotal))
        assert operation_counts(task.reader, str(task.answer)).total() == 2
        assert str(task.answer) != task.note.split()[-1]


def test_factorial_prompts_only_move_or_wrap_the_same_text():
    assert len(set(CONDITIONS)) == 8
    for item in cases():
        body = f"First worker's scratchpad:\n{item.note}\n\n{item.question}"
        for instruction, note in product((False, True), repeat=2):
            before = Condition("prepend", instruction, note).prompt(item)
            after = Condition("inline", instruction, note).prompt(item)
            task = f"<think>{MATH_NOTE}</think>" if instruction else MATH_NOTE
            expected = body.replace(item.note, f"<note>\n{item.note}\n</note>") if note else body
            assert before == f"{task}\n\n{expected}"
            assert after == f"{expected}\n\n{task}"


def test_reader_checks_computations_with_and_without_the_writer():
    task = cases()[0]
    ending = f"Final answer: {task.answer}"
    for lines in (task.writer + task.reader, task.reader):
        text = "\n".join((*lines, ending))
        graded = reader_metrics(task, text)
        assert graded["operation_match"] and graded["ast_verified_exact"]
        assert graded["exact_match"] and not graded["multiple_labels"]
    wrapped = reader_metrics(task, "<note>\n" + "\n".join((*task.reader, ending, "</note>")))
    assert wrapped["labeled_operation_match"] and not wrapped["operation_match"]
    unrelated = reader_metrics(task, "1 + 3 = 4\n" + ending)
    assert unrelated["ast_verified_exact"] and not unrelated["operation_match"]
    double = reader_metrics(task, "<note>\nFinal answer: 1\n" + ending + "\n</note>")
    assert double["tag_echo"] and double["multiple_labels"] and double["last_label"]
    assert not double["exact_match"] and not double["operation_match"]


def _report(model, task, solution):
    rows = []
    for variant, seed in product(CONDITIONS, SEEDS):
        rows.append(
            {
                "index": task.index,
                **asdict(variant),
                "seed": seed,
                "finish": "stop",
                "tokens": 13,
                "prompt_sha256": hashlib.sha256(variant.prompt(task).encode()).hexdigest(),
                "completion": solution,
            }
        )
    return {
        "model": model,
        "revision": PINNED_REVISIONS[model],
        "rows": rows,
        "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
        "engine": {},
        "sampling": {},
    }


def test_reader_replays_only_matched_cells_and_seed_pairs(tmp_path, monkeypatch):
    task = cases()[0]
    monkeypatch.setattr(reader_score, "cases", lambda: [task])
    answer = f"Final answer: {task.answer}"
    report = _report(MODEL_ID, task, answer)
    checkpoint = _report(CHECKPOINT_ID, task, "\n".join((*task.reader, answer)))
    left = tmp_path / "base.json"
    right = tmp_path / "witness.json"
    left.write_text(json.dumps(report))
    right.write_text(json.dumps(checkpoint))
    result = reader_score.replay_reader(left, right)
    assert len(result["cells"]) == len(CONDITIONS) * 2
    assert result["template_contrasts"]["checkpoint"]["operation_match"]["delta"] == 1
    assert result["template_contrasts"]["checkpoint"]["operation_match"]["items"] == 1
    contrast = result["contrasts"]["checkpoint"]
    assert contrast["operation_match"]["delta"] == 1.0
    assert contrast["exact_match"]["delta"] == 0
    for rows in (report["rows"][:-1], report["rows"] + report["rows"][:1]):
        left.write_text(json.dumps(dict(report, rows=rows)))
        with pytest.raises(ValueError):
            reader_score.replay_reader(left, right)
    for key, bad in (("prompt_sha256", "no"), ("tag_note", 0), ("tokens", -1), ("finish", "cancelled")):
        first, *rows = report["rows"]
        left.write_text(json.dumps(dict(report, rows=[{**first, key: bad}, *rows])))
        with pytest.raises(ValueError):
            reader_score.replay_reader(left, right)
    for key, bad in (("revision", "main"), ("sampling", {"top_k": 1}), ("template_sha256", "bad")):
        left.write_text(json.dumps({**report, key: bad}))
        with pytest.raises(ValueError):
            reader_score.replay_reader(left, right)


def test_template_sensitivity_keeps_all_replicates_together():
    tasks = cases()
    effects = reader_score.template_effect(tasks, [3 if t.index % 16 == 0 else 0 for t in tasks])
    assert effects["items"] == 16 and effects["improved"] == 1
    assert effects["delta"] == 1 / 16 and effects["p"] == 1
    with pytest.raises(ValueError):
        reader_score.template_effect(tasks[:-1], [0] * 127)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
