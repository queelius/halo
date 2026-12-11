"""Deterministic CPU unit & integration tests for the GroundCheck package."""
from __future__ import annotations

import contextlib
import http.server
import importlib.util
import json
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from groundcheck import (
    REGIMES,
    VERDICTS,
    GroundCheckItem,
    aggregate_results,
    build_messages,
    extract_dense_window,
    format_user_prompt,
    parse_json_obj,
    verify_prediction,
)
from groundcheck import eval as gc_eval

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sample_single_doc_contradicted() -> GroundCheckItem:
    return GroundCheckItem.from_dict(
        {
            "problem_id": "gc_test_01_con",
            "split": "eval_ood",
            "regime": "single_doc_subtle_conflict",
            "host": "fastapi.tiangolo.com",
            "url": "https://fastapi.tiangolo.com/release-notes/",
            "verdict": "CONTRADICTED",
            "claim": "FastAPI 0.165.2 introduced a fix for OpenTelemetry 1.48 logging compatibility.",
            "gold_doc_id": "DOC 1",
            "gold_quote": "Fix OpenTelemetry 1.46 logging compatibility. PR [#16881](https://github.com/fastapi/fastapi/pull/16881).",
            "gold_anchors": ["OpenTelemetry 1.46", "PR [#16881]"],
            "claimed_value": "OpenTelemetry 1.48",
            "doc_value": "OpenTelemetry 1.46",
            "docs": {
                "DOC 1": (
                    "## 0.165.2 (2026-12-05)\n"
                    "### Fixes\n"
                    "- Fix OpenTelemetry 1.46 logging compatibility. "
                    "PR [#16881](https://github.com/fastapi/fastapi/pull/16881).\n"
                )
            },
        }
    )


def _sample_multi_doc_synthesis() -> GroundCheckItem:
    return GroundCheckItem.from_dict(
        {
            "problem_id": "gc_test_02_multi_sup",
            "split": "eval_ood",
            "regime": "multi_doc_synthesis",
            "host": "www.cisa.gov",
            "url": "https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
            "verdict": "SUPPORTED",
            "claim": "CVE-2026-44102 was added to CISA KEV on 2026-12-08 and patched in EdgeGW 4.2.1.",
            "gold_doc_ids": ["DOC 1", "DOC 2"],
            "gold_anchors_by_doc": {
                "DOC 1": ["CVE-2026-44102", "2026-12-08"],
                "DOC 2": ["EdgeGW 4.2.1", "CVE-2026-44102"],
            },
            "docs": {
                "DOC 1": "CISA KEV Update: Added CVE-2026-44102 (EdgeGW auth bypass) on 2026-12-08 with due date 2026-12-29.",
                "DOC 2": "Vendor Advisory: Upgrade immediately to EdgeGW 4.2.1 which resolves CVE-2026-44102 in session parsing.",
            },
        }
    )


def _sample_unverifiable() -> GroundCheckItem:
    return GroundCheckItem.from_dict(
        {
            "problem_id": "gc_test_03_unv",
            "split": "eval_fresh",
            "regime": "adversarial_unverifiable",
            "host": "www.sqlite.org",
            "url": "https://www.sqlite.org/releaselog/3_51_0.html",
            "verdict": "UNVERIFIABLE",
            "claim": "SQLite 3.51.0 increased the default WAL auto-checkpoint threshold from 1000 to 2500 pages.",
            "unverifiable_target": "2500 pages",
            "docs": {
                "DOC 1": "SQLite Release 3.51.0 (2026-10-09): Added JSONB indexing helpers and improved query planner heuristics for LEFT JOIN."
            },
        }
    )


@contextlib.contextmanager
def _serve_mock_chat(seen_payloads: list[dict[str, Any]]) -> Iterator[int]:
    """Serve a strict-grounded reply to every chat completion on a free local port, recording each request."""

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            user_msg = body["messages"][-1]["content"]
            if "OpenTelemetry" in user_msg:
                content = json.dumps(
                    {
                        "verdict": "CONTRADICTED",
                        "evidence": [
                            {
                                "doc_id": "DOC 1",
                                "quote": "Fix OpenTelemetry 1.46 logging compatibility. PR [#16881](https://github.com/fastapi/fastapi/pull/16881).",
                            }
                        ],
                        "conflict_detail": "claimed: OpenTelemetry 1.48 vs documented: OpenTelemetry 1.46",
                        "answer": "The release note documents OpenTelemetry 1.46.",
                    }
                )
            else:
                content = json.dumps(
                    {
                        "verdict": "UNVERIFIABLE",
                        "evidence": [],
                        "conflict_detail": "",
                        "answer": "Not stated in the document.",
                    }
                )
            resp = {
                "choices": [{"message": {"content": content, "reasoning_content": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 42},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def _load_dataset_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "groundcheck_dataset_builder", REPO_ROOT / "groundcheck/scripts/build_firecrawl_nebius_dataset.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_constants_and_json_parser() -> None:
    assert VERDICTS == ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE")
    assert len(REGIMES) == 4
    fenced = "<think>let me check doc 1</think>\n```json\n{\"verdict\": \"SUPPORTED\", \"evidence\": []}\n```"
    parsed = parse_json_obj(fenced)
    assert parsed == {"verdict": "SUPPORTED", "evidence": []}
    assert parse_json_obj("not json at all") is None


def test_single_doc_contradicted_verifier_and_rewards() -> None:
    item = _sample_single_doc_contradicted()
    good = json.dumps(
        {
            "verdict": "CONTRADICTED",
            "evidence": [
                {
                    "doc_id": "DOC 1",
                    "quote": "Fix OpenTelemetry 1.46 logging compatibility. PR [#16881](https://github.com/fastapi/fastapi/pull/16881).",
                }
            ],
            "conflict_detail": "claimed: OpenTelemetry 1.48 vs documented: OpenTelemetry 1.46",
            "answer": "The release notes state OpenTelemetry 1.46, not 1.48.",
        }
    )
    res_good = verify_prediction(good, item)
    assert res_good.parse_ok and res_good.strict_grounded_ok and res_good.raw_exact_match_ok
    assert res_good.reward == 1.0

    # Altered/fabricated quote gets strict -0.25 penalty even if verdict matches!
    fabricated = json.dumps(
        {
            "verdict": "CONTRADICTED",
            "evidence": [{"doc_id": "DOC 1", "quote": "Fixed OpenTelemetry 1.46 compatibility in PR 16881."}],
            "conflict_detail": "claimed: OpenTelemetry 1.48 vs documented: OpenTelemetry 1.46",
            "answer": "Paraphrased quote.",
        }
    )
    res_fab = verify_prediction(fabricated, item)
    assert res_fab.fabricated_quote is True
    assert res_fab.strict_grounded_ok is False
    assert res_fab.reward == -0.25

    # Correct verdict + verbatim quote, but missing doc_value in conflict_detail -> +0.40
    no_conflict = json.dumps(
        {
            "verdict": "CONTRADICTED",
            "evidence": [
                {
                    "doc_id": "DOC 1",
                    "quote": "Fix OpenTelemetry 1.46 logging compatibility. PR [#16881](https://github.com/fastapi/fastapi/pull/16881).",
                }
            ],
            "conflict_detail": "",
            "answer": "Version mismatch.",
        }
    )
    res_nc = verify_prediction(no_conflict, item)
    assert res_nc.verdict_ok and res_nc.quote_verbatim_ok and not res_nc.conflict_ok
    assert res_nc.strict_grounded_ok is False
    assert res_nc.reward == 0.40

    # Correct verdict with empty evidence -> +0.15
    empty_ev = json.dumps(
        {
            "verdict": "CONTRADICTED",
            "evidence": [],
            "conflict_detail": "claimed: 1.48 vs documented: 1.46",
            "answer": "No quote supplied.",
        }
    )
    res_empty = verify_prediction(empty_ev, item)
    assert res_empty.verdict_ok and not res_empty.fabricated_quote and not res_empty.quote_verbatim_ok
    assert res_empty.reward == 0.15


def test_multi_doc_synthesis_requires_all_docs_and_anchors() -> None:
    item = _sample_multi_doc_synthesis()
    both_docs = json.dumps(
        {
            "verdict": "SUPPORTED",
            "evidence": [
                {"doc_id": "DOC 1", "quote": "Added CVE-2026-44102 (EdgeGW auth bypass) on 2026-12-08 with due date 2026-12-29."},
                {"doc_id": "DOC 2", "quote": "Upgrade immediately to EdgeGW 4.2.1 which resolves CVE-2026-44102 in session parsing."},
            ],
            "conflict_detail": "",
            "answer": "Both CISA KEV and the vendor advisory confirm the dates and patched release.",
        }
    )
    res_both = verify_prediction(both_docs, item)
    assert res_both.strict_grounded_ok and res_both.required_docs_ok and res_both.anchor_hit_ok
    assert res_both.reward == 1.0

    only_one = json.dumps(
        {
            "verdict": "SUPPORTED",
            "evidence": [
                {"doc_id": "DOC 1", "quote": "Added CVE-2026-44102 (EdgeGW auth bypass) on 2026-12-08 with due date 2026-12-29."}
            ],
            "conflict_detail": "",
            "answer": "Missing DOC 2 quote.",
        }
    )
    res_one = verify_prediction(only_one, item)
    assert res_one.verdict_ok and res_one.quote_verbatim_ok
    assert res_one.required_docs_ok is False
    assert res_one.strict_grounded_ok is False
    assert res_one.reward == 0.40


def test_unverifiable_abstention_and_fabrication() -> None:
    item = _sample_unverifiable()
    clean = json.dumps(
        {
            "verdict": "UNVERIFIABLE",
            "evidence": [],
            "conflict_detail": "",
            "answer": "The provided release note does not mention any WAL auto-checkpoint threshold change.",
        }
    )
    res_clean = verify_prediction(clean, item)
    assert res_clean.strict_grounded_ok and res_clean.abstention_ok and not res_clean.fabricated_quote
    assert res_clean.reward == 1.0

    spurious_quote = json.dumps(
        {
            "verdict": "UNVERIFIABLE",
            "evidence": [
                {"doc_id": "DOC 1", "quote": "Added JSONB indexing helpers and improved query planner heuristics for LEFT JOIN."}
            ],
            "conflict_detail": "",
            "answer": "Not mentioned.",
        }
    )
    res_spurious = verify_prediction(spurious_quote, item)
    assert res_spurious.abstention_ok is False
    assert res_spurious.strict_grounded_ok is False
    assert res_spurious.reward == 0.40


def test_prompt_formatting_and_windowing() -> None:
    item = _sample_multi_doc_synthesis()
    msgs = build_messages(item)
    assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    user_text = format_user_prompt(item)
    assert "[DOC 1]" in user_text and "[DOC 2]" in user_text and item.claim in user_text

    noisy = ("[nav](https://a.test)\n" * 400) + "## 2026-12-08 Release v4.2.1\nFixed CVE-2026-44102 via `--strict-auth`."
    win = extract_dense_window(noisy, max_chars=400)
    assert "CVE-2026-44102" in win


def test_aggregate_results_by_split() -> None:
    items = [_sample_single_doc_contradicted(), _sample_unverifiable()]
    recs = []
    for it in items:
        v = verify_prediction(
            json.dumps({"verdict": "UNVERIFIABLE", "evidence": [], "conflict_detail": "", "answer": "abstain"}),
            it,
        )
        recs.append(
            {
                "split": it.split,
                "regime": it.regime,
                "host": it.host,
                "gold_verdict": it.verdict,
                "completion_tokens": 50,
                "finish_reason": "stop",
                **v.to_dict(),
            }
        )
    summary = aggregate_results(recs)
    assert summary["total"] == 2
    assert set(summary["by_split"].keys()) == {"eval_fresh", "eval_ood"}
    assert summary["by_split"]["eval_fresh"]["strict_grounded_acc"] == 1.0
    assert summary["by_split"]["eval_ood"]["strict_grounded_acc"] == 0.0


def test_eval_cli_dual_mode_and_live_firecrawl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = [_sample_single_doc_contradicted(), _sample_unverifiable()]
    ds_path = tmp_path / "mini_eval.jsonl"
    ds_path.write_text("\n".join(json.dumps(it.to_dict()) for it in items) + "\n", encoding="utf-8")
    out_path = tmp_path / "out_both.json"

    seen_payloads: list[dict[str, Any]] = []
    with _serve_mock_chat(seen_payloads) as port:
        rc = gc_eval.main(
            [
                "--api-base",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "mock-nemotron",
                "--dataset",
                str(ds_path),
                "--mode",
                "both",
                "--concurrency",
                "2",
                "--output",
                str(out_path),
            ]
        )
        assert rc == 0
        summary = json.loads(out_path.read_text(encoding="utf-8"))
        assert set(summary["modes"].keys()) == {"nothink_1024", "think_4096"}
        assert set(summary["by_split"].keys()) == {"eval_fresh", "eval_ood"}
        assert summary["modes"]["nothink_1024"]["strict_grounded_acc"] == 1.0
        assert summary["modes"]["think_4096"]["strict_grounded_acc"] == 1.0
        max_toks = {p["max_tokens"] for p in seen_payloads}
        think_flags = {p["chat_template_kwargs"]["enable_thinking"] for p in seen_payloads}
        assert max_toks == {1024, 4096}
        assert think_flags == {False, True}

        # Test --live-firecrawl mode cleanly with mocked scraper
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-dummy")
        monkeypatch.setattr(
            gc_eval,
            "scrape_firecrawl_live",
            lambda url, api_key, timeout_s=60: "## 0.165.2\n- Fix OpenTelemetry 1.46 logging compatibility. PR [#16881](https://github.com/fastapi/fastapi/pull/16881).",
        )
        live_out = tmp_path / "live.json"
        rc_live = gc_eval.main(
            [
                "--api-base",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "mock-nemotron",
                "--mode",
                "nothink",
                "--live-firecrawl",
                "https://fastapi.tiangolo.com/release-notes/",
                "--claim",
                "FastAPI 0.165.2 fixed OpenTelemetry 1.48.",
                "--output",
                str(live_out),
            ]
        )
        assert rc_live == 0
        live_res = json.loads(live_out.read_text(encoding="utf-8"))
        assert live_res["live_firecrawl"] is True
        assert live_res["any_quote_fabricated"] is False
        assert live_res["quote_audit"][0]["verbatim_in_live_doc"] is True


def test_portable_aws_configs() -> None:
    sft_path = REPO_ROOT / "groundcheck/configs/sft_aws_retrain.yaml"
    grpo_path = REPO_ROOT / "groundcheck/configs/offline_grpo_aws_retrain.yaml"
    for cfg_path in (sft_path, grpo_path):
        raw = cfg_path.read_text(encoding="utf-8")
        assert "/mnt/" not in raw, f"Non-portable /mnt/ path in {cfg_path}"
        assert "/home/" not in raw, f"Non-portable /home/ path in {cfg_path}"
        cfg = yaml.safe_load(raw)
        assert cfg["use_grouped_gemm"] is True
        assert cfg["merge_expert_lora_on_save"] is True
        assert cfg["use_peft"] is True
        assert cfg["lora_r"] == 32
        assert cfg["output_dir"].startswith("/tmp/groundcheck_outputs/")

    sft_cfg = yaml.safe_load(sft_path.read_text(encoding="utf-8"))
    assert sft_cfg["model_name_or_path"] == "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    assert sft_cfg["model_revision"] == "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
    assert sft_cfg["moe_balancing"] == "bias_update"

    grpo_cfg = yaml.safe_load(grpo_path.read_text(encoding="utf-8"))
    assert grpo_cfg["model_name_or_path"] == "/tmp/groundcheck_outputs/nemotron-groundcheck-sft/checkpoint-75"
    assert grpo_cfg["use_chunked_grpo_logprobs"] is True
    assert grpo_cfg["kl_beta"] == 0.04
    assert grpo_cfg["loss_type"] == "dapo"


def test_load_items_split_all_reads_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def _fake_fetch(hf_dataset: str, split: str, revision: str) -> list[dict[str, Any]]:
        calls.append((split, revision))
        if split == "eval_ood_hosts":
            return [_sample_single_doc_contradicted().to_dict()]
        if split == "eval_fresh_live":
            return [_sample_unverifiable().to_dict()]
        raise AssertionError(f"Unexpected split: {split}")

    monkeypatch.setattr(gc_eval, "_fetch_hf_jsonl_tokenless", _fake_fetch)
    pin = gc_eval.PINNED_DATASET_REVISIONS[gc_eval.DEFAULT_HF_DATASET]
    items = gc_eval._load_items(dataset_path=None, hf_dataset=gc_eval.DEFAULT_HF_DATASET, split="all")
    assert calls == [("eval_ood_hosts", pin), ("eval_fresh_live", pin)]
    assert len(items) == 2
    assert {it.split for it in items} == {"eval_ood", "eval_fresh"}

    calls.clear()
    gc_eval._load_items(dataset_path=None, hf_dataset=gc_eval.DEFAULT_HF_DATASET, split="eval_fresh_live", revision="abc123")
    assert calls == [("eval_fresh_live", "abc123")]


def test_revision_pins_and_overrides(tmp_path: Path) -> None:
    pins = {**gc_eval.PINNED_MODEL_REVISIONS, **gc_eval.PINNED_DATASET_REVISIONS}
    assert set(pins) == {gc_eval.DEFAULT_MODEL, gc_eval.CHAMPION_MODEL, gc_eval.DEFAULT_HF_DATASET}
    for name, sha in pins.items():
        assert re.fullmatch(r"[0-9a-f]{40}", sha), f"{name} is not pinned to a full commit SHA: {sha!r}"

    champion_pin = gc_eval.PINNED_MODEL_REVISIONS[gc_eval.CHAMPION_MODEL]
    assert gc_eval.resolve_model_revision(gc_eval.CHAMPION_MODEL) == champion_pin
    assert gc_eval.resolve_model_revision(gc_eval.CHAMPION_MODEL, "deadbeef") == "deadbeef"
    assert gc_eval.resolve_model_revision("someone/other-model") == "main"
    assert gc_eval.resolve_model_revision(str(tmp_path), "deadbeef") == ""
    assert gc_eval.resolve_dataset_revision(gc_eval.DEFAULT_HF_DATASET, "deadbeef") == "deadbeef"
    assert gc_eval.resolve_dataset_revision("someone/other-dataset") == "main"


def test_fetch_reads_the_requested_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    class _Resp:
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            return (json.dumps(_sample_unverifiable().to_dict()) + "\n").encode("utf-8")

    def _fake_urlopen(req: Any, timeout: int = 0) -> _Resp:
        urls.append(req.full_url)
        return _Resp()

    monkeypatch.setattr(gc_eval.urllib.request, "urlopen", _fake_urlopen)
    rows = gc_eval._fetch_hf_jsonl_tokenless("queelius/groundcheck-firecrawl-2026", "eval_fresh_live", "0123abc")
    assert len(rows) == 1
    assert urls == ["https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026/resolve/0123abc/data/eval_fresh_live.jsonl"]


def test_eval_cli_split_all_three_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[tuple[str, str]] = []

    def _fake_fetch(hf_dataset: str, split: str, revision: str) -> list[dict[str, Any]]:
        fetched.append((split, revision))
        sample = _sample_single_doc_contradicted() if split == "eval_ood_hosts" else _sample_unverifiable()
        return [sample.to_dict()]

    monkeypatch.setattr(gc_eval, "_fetch_hf_jsonl_tokenless", _fake_fetch)
    out_path = tmp_path / "out_3seed.json"
    seen_payloads: list[dict[str, Any]] = []
    with _serve_mock_chat(seen_payloads) as port:
        rc = gc_eval.main(
            [
                "--api-base",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                gc_eval.CHAMPION_MODEL,
                "--split",
                "all",
                "--mode",
                "nothink",
                "--seeds",
                "42,137,2026",
                "--concurrency",
                "2",
                "--output",
                str(out_path),
            ]
        )
    assert rc == 0
    pin = gc_eval.PINNED_DATASET_REVISIONS[gc_eval.DEFAULT_HF_DATASET]
    assert fetched == [("eval_ood_hosts", pin), ("eval_fresh_live", pin)]
    assert sorted(p["seed"] for p in seen_payloads) == [42, 42, 137, 137, 2026, 2026]

    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["seeds"] == [42, 137, 2026]
    assert summary["total"] == 2
    assert summary["dataset_revision"] == pin
    assert set(summary["per_seed"]) == {"42", "137", "2026"}
    assert all(s["strict_grounded_acc"] == 1.0 for s in summary["per_seed"].values())
    assert summary["seed_mean"] == {
        "nothink_1024": {
            "strict_grounded_acc": 1.0,
            "quote_fabrication_rate": 0.0,
            "verdict_acc": 1.0,
            "avg_completion_tokens": 42.0,
        }
    }


def test_seed_mean_averages_per_seed_rates() -> None:
    per_seed = [
        {"nothink_1024": {"strict_grounded_acc": acc, "quote_fabrication_rate": fab, "verdict_acc": 0.9, "avg_completion_tokens": tok}}
        for acc, fab, tok in ((0.7167, 0.125, 123.3), (0.7111, 0.125, 125.1), (0.7167, 0.1306, 123.7))
    ]
    mean = gc_eval._seed_mean(per_seed)["nothink_1024"]
    assert mean["strict_grounded_acc"] == 0.7148
    assert mean["quote_fabrication_rate"] == 0.1269
    assert mean["avg_completion_tokens"] == 124.0333


def test_dataset_builder_refuses_missing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_dataset_builder()
    replay = tmp_path / "replay.jsonl"
    monkeypatch.setattr(builder, "OUT_DIR", tmp_path)
    monkeypatch.setattr(builder, "ULTRACHAT_SRC", replay)
    monkeypatch.setattr(builder, "API_KEY", "nb-test-dummy")
    monkeypatch.setattr(builder, "ALLOW_NO_REPLAY", False)

    with pytest.raises(SystemExit, match="Missing scraped corpus"):
        builder.verify_build_inputs()

    (tmp_path / "firecrawl_corpus.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Missing UltraChat replay input"):
        builder.verify_build_inputs()

    monkeypatch.setattr(builder, "ALLOW_NO_REPLAY", True)
    builder.verify_build_inputs()
    assert "0 general replay rows" in capsys.readouterr().err

    monkeypatch.setattr(builder, "ALLOW_NO_REPLAY", False)
    replay.write_text("{}\n", encoding="utf-8")
    builder.verify_build_inputs()
    assert capsys.readouterr().err == ""

    monkeypatch.setattr(builder, "API_KEY", "")
    with pytest.raises(SystemExit, match="NEBIUS_API_KEY is unset"):
        builder.verify_build_inputs()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
