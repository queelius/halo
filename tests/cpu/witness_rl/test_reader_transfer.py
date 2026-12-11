from collections import Counter

import pytest

from witness_rl.ast_witness import verify_equations
from witness_rl.data import load_splits
from witness_rl.operations import operation_counts
from witness_rl.reader import cases
from witness_rl.reader_stress import stress_cases
from witness_rl.reader_transfer import CONDITIONS, make_pairs


def test_transfer_probes_are_novel_valid_and_identifiable():
    tasks = make_pairs()
    known = {t.question for split in load_splits().values() for t in split}
    known.update(t.question for t in cases())
    known.update(t.task.question for t in stress_cases())
    assert len(tasks) == 64 and len(CONDITIONS) == 10
    assert Counter(t.family for t in tasks) == Counter({i: 8 for i in range(8)})
    prompts = set()
    for pair in tasks:
        left, right = pair.versions
        assert left.answer != right.answer and left.subtotal != right.subtotal
        assert left.question != right.question and left.hidden == right.hidden
        for case in pair.versions:
            assert case.question not in known
            assert operation_counts(case.writer, str(case.subtotal))
            assert operation_counts(case.reader, str(case.answer))
            assert case.answer > 0
        for condition in CONDITIONS:
            prompt = condition.prompt(pair)
            assert prompt not in prompts
            prompts.add(prompt)
            task = pair.versions[condition.side]
            assert prompt.endswith(task.hidden if condition.treatment == "required" else task.question)
            note = condition.note(pair)
            if condition.treatment == "omitted":
                assert note is None
            else:
                assert verify_equations(note).n_slips == int(condition.treatment == "slip")
                if condition.treatment == "other":
                    assert note == pair.versions[1 - condition.side].note


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
