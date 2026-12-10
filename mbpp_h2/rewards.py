"""External judge scores, delayed train-only CCMV updates and paired Halo offline GRPO groups."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ARM_FILES = (
    "grpo_arm1_t0_only.jsonl",
    "grpo_arm2_t0_raw_judge.jsonl",
    "grpo_arm3_t0_4null_ccmv.jsonl",
)
_PROVIDER_KEYS = {
    "https://api.tokenfactory.nebius.com/v1": "NEBIUS_API_KEY",
    "https://api.mistral.ai/v1": "MISTRAL_API_KEY",
}
_JUDGE_RUBRIC = (
    "Estimate the probability that the Python implementation meets the given specification "
    "on unseen inputs. Respond with one JSON object containing a numeric score between 0 and 1."
)


def _unit(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class JudgeScore:
    raw: float
    null_scores: tuple[float, ...]

    def __post_init__(self):
        _unit(self.raw, "raw judge score")
        if len(self.null_scores) != 4:
            raise ValueError("four null scores required")
        for score in self.null_scores:
            _unit(score, "null score")

    @property
    def debiased(self) -> float:
        return self.raw - fmean(self.null_scores)

    @property
    def debiased_norm(self) -> float:
        """Map the fixed difference scale [-1, 1] to [0, 1], without fitting to the pool."""
        return (self.debiased + 1.0) / 2.0


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _judge_pair(code: str, spec: str, api_base: str, model: str, key: str) -> float:
    body = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": _JUDGE_RUBRIC},
            {"role": "user", "content": json.dumps({"specification": spec, "implementation": code})},
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": 128,
    }
    request = Request(
        api_base + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    # Refuse redirects so an authorization header cannot follow to another origin.
    opener = build_opener(_NoRedirect())
    for attempt in range(4):
        try:
            with opener.open(request, timeout=60) as response:
                result = json.load(response)
            message = result["choices"][0]["message"]["content"]
            return _unit(json.loads(message)["score"], "judge response score")
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"Judge returned HTTP {exc.code}") from None
        except (URLError, TimeoutError):
            if attempt == 3:
                raise RuntimeError("Judge connection failed after four attempts") from None
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def score_with_judge(code: str, spec: str, null_specs: Sequence[str], *, api_base: str, model: str) -> JudgeScore:
    """Score the same final code against its own spec and four distinct out-of-pool specs."""
    specs = (spec, *null_specs)
    unique = {" ".join(s.casefold().split()) for s in specs}
    if len(specs) != 5 or len(unique) != 5 or "" in unique:
        raise ValueError("four distinct nonempty null specifications must differ from the target")
    api_base = api_base.rstrip("/")
    if api_base not in _PROVIDER_KEYS:
        raise ValueError("Choose the Nebius Token Factory or Mistral v1 HTTPS endpoint")
    if not model.strip() or "gpt-oss" in model.lower().replace("_", "-"):
        raise ValueError("Choose a cross-family judge model distinct from GPT-OSS")
    env_var = _PROVIDER_KEYS[api_base]
    key = os.environ.get(env_var)
    if not key:
        raise ValueError(f"Set {env_var} to use this judge")
    raw, *nulls = [_judge_pair(code, s, api_base, model, key) for s in specs]
    return JudgeScore(raw, tuple(nulls))


@dataclass(frozen=True)
class Candidate:
    message: dict[str, str]
    pass_t0: bool
    judge: JudgeScore
    bloat: float
    audit_y: bool | None = None

    def __post_init__(self):
        if not isinstance(self.pass_t0, bool) or (self.audit_y is not None and not isinstance(self.audit_y, bool)):
            raise ValueError("pass_t0 and any observed audit_y must be Boolean")
        _unit(self.bloat, "AST bloat")
        if self.message.get("role") != "assistant" or not isinstance(self.message.get("content"), str):
            raise ValueError("rollout must carry an assistant message with text content")


@dataclass(frozen=True)
class RolloutGroup:
    task_id: int
    prompt: list[dict[str, str]]
    candidates: list[Candidate]


class _DelayedCCMV:
    """Discount the judge from independent, equally probable audits on earlier training tasks.

    Every 20 prompts, estimate the judge/Y correlation after centering both within T0 strata.
    At least eight audits and nonzero residual variance on both axes are required. EXP-046's
    multiplicative decay uses rho_min=.08, eta=12, a 50:50 blend and a .005 floor. Here the
    T0 weight is fixed at .4 and the judge reference weight at .6. Constant audit propensity
    makes all observed samples equally weighted. No outcome enters its own group's reward.
    """

    def __init__(self):
        self.judge_weight = 0.6
        self.audits: list[tuple[bool, float, bool]] = []

    def observe(self, group: RolloutGroup, index: int) -> None:
        for c in group.candidates:
            if c.audit_y is not None:
                self.audits.append((c.pass_t0, c.judge.debiased_norm, c.audit_y))
        if index % 20 or len(self.audits) < 8:
            return
        xx = yy = xy = 0.0
        for pass_t0 in (False, True):
            pairs = [(x, y) for t0, x, y in self.audits if t0 == pass_t0]
            if pairs:
                xs, ys = zip(*pairs, strict=True)
                mx, my = fmean(xs), fmean(ys)
                xx += sum((x - mx) ** 2 for x in xs)
                yy += sum((y - my) ** 2 for y in ys)
                xy += sum((x - mx) * (y - my) for x, y in pairs)
        if xx > 0 and yy > 0:
            rho = xy / math.sqrt(xx * yy)
            decay = math.exp(-12 * max(0.0, 0.08 - rho))
            self.judge_weight = max(0.005, (self.judge_weight + 0.6) / 2 * decay)
        self.audits.clear()


def build_paired_datasets(groups: Iterable[RolloutGroup], output_dir: Path | str) -> tuple[Path, ...]:
    """Write exactly the same prompts and completions in all arms, preserving rollout order.

    The arm-3 judge term on T0-passing candidates is multiplied by 1 minus AST bloat.
    Delayed audits only update subsequent groups' judge weights. A failed input or scoring
    iteration leaves existing output files intact.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = tuple(out / name for name in ARM_FILES)
    controller = _DelayedCCMV()
    seen = set()
    with TemporaryDirectory(dir=out) as directory:
        staged = [Path(directory) / name for name in ARM_FILES]
        with ExitStack() as files:
            writers = [files.enter_context(p.open("w", encoding="utf-8")) for p in staged]
            for index, group in enumerate(groups, 1):
                if group.task_id in seen or not group.prompt or len(group.candidates) < 2:
                    raise ValueError("each task must have one prompt group and at least two rollouts")
                seen.add(group.task_id)
                row = {"prompt": group.prompt, "completions": [[c.message] for c in group.candidates]}
                t0 = [float(c.pass_t0) for c in group.candidates]
                raw = [0.5 * c.pass_t0 + 0.5 * c.judge.raw for c in group.candidates]
                gated = [
                    0.4 * c.pass_t0
                    + controller.judge_weight * c.judge.debiased_norm * (1 - (c.bloat if c.pass_t0 else 0))
                    for c in group.candidates
                ]
                for writer, rewards in zip(writers, (t0, raw, gated), strict=True):
                    writer.write(json.dumps({**row, "rewards": rewards}, allow_nan=False) + "\n")
                controller.observe(group, index)
            if not seen:
                raise ValueError("rollout pool is empty")
        for src, dst in zip(staged, paths, strict=True):
            src.replace(dst)
    return paths


def mcnemar_exact(b: int, c: int) -> float:
    """Return the exact two-sided binomial p-value from the paired discordant counts."""
    if any(type(count) is not int or count < 0 for count in (b, c)):
        raise ValueError("discordant counts must be nonnegative integers")
    n = b + c
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, (2 * tail) / (1 << n))
