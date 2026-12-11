"""Exercise Modal argument routing locally without opening an app or a remote volume."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner():
    pytest.importorskip("modal")
    from harmony_mirage.modal import run_modal_gptoss  # noqa: PLC0415

    return run_modal_gptoss


@pytest.mark.parametrize("workers,suffix", [(4, ""), (96, "-workers96")])
def test_evaluate_uses_separate_destination(runner, tmp_path, monkeypatch, workers, suffix):
    calls = []
    fake_volume = SimpleNamespace(reload=lambda: calls.append("reload"), commit=lambda: calls.append("commit"))
    monkeypatch.setattr(runner, "MOUNT", tmp_path)
    monkeypatch.setattr(runner, "volume", fake_volume)
    monkeypatch.setattr(runner, "_checkpoint", lambda path: path / "checkpoint-27")

    def invoke(*args):
        calls.append("invoke")
        path = Path(args[args.index("--output") + 1])
        expected = runner._run_path("analysis") / "evals" / f"self_harmony-base-full-all-42-137{suffix}.json"
        assert path == expected
        assert args[args.index("--workers") + 1] == workers
        assert args[args.index("--backend") + 1] == "vllm"
        trained = runner._run_path("source") / "checkpoints/full/self_harmony-from-base/checkpoint-27"
        assert Path(args[args.index("--model") + 1]) == trained
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"by_split": {}}))

    monkeypatch.setattr(runner, "_invoke", invoke)
    runner.evaluate.local("analysis", "self_harmony", "base", "full", "all", "42,137", workers, "source")
    assert calls == ["reload", "invoke", "commit"]


@pytest.mark.parametrize(
    "arguments,match",
    [
        ({"action": "eval", "workers": 0}, "workers"),
        ({"action": "eval", "eval_source_run": "../outside"}, "one directory"),
        ({"action": "train", "eval_source_run": "other"}, "trained --arm"),
        ({"action": "eval", "arm": "base", "eval_source_run": "other"}, "trained --arm"),
    ],
)
def test_no_launch_on_invalid_eval_arguments(runner, arguments, match):
    with pytest.raises(ValueError, match=match):
        runner.main(**arguments)


def test_forward_eval_settings(runner, monkeypatch):
    sent = []
    monkeypatch.setattr(runner, "evaluate", SimpleNamespace(remote=lambda *args: sent.append(args)))
    runner.main(
        action="eval", arm="self_harmony", matching="full", run_id="audit", workers=96, eval_source_run="first"
    )
    assert sent == [("audit", "self_harmony", "base", "full", "all", "42,137,2026", 96, "first")]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
