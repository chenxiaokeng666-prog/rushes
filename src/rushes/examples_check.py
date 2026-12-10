"""Compare a run with a recorded example using semantic tolerances rather than bytes."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .contract import RushesError

Status = Literal["match", "close", "differs"]
_DECISION_ID = re.compile(r"^[a-z][a-z0-9_-]*(?::[a-z][a-z0-9_-]*)*:[0-9a-f]{10,}(?:-[0-9]+)?$")


@dataclass(frozen=True)
class StageResult:
    stage: str
    status: Status
    delta: dict[str, Any]
    cause: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load(root: Path, candidates: tuple[str, ...]) -> Any | None:
    for relative in candidates:
        path = root / relative
        if not path.is_file():
            continue
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise RushesError("bad_input", f"{path}: invalid JSON ({exc})", fix="rebuild or fix the recorded run") from None
    return None


def _payload(value: Any, key: str) -> Any:
    return value.get(key, value) if isinstance(value, dict) else value


def _edl(root: Path) -> Any | None:
    return _load(root, ("edl.json", "work/edl.json", "edits.json", "work/edits.json"))


def _boundaries(doc: Any) -> tuple[list[int], float]:
    if not isinstance(doc, dict):
        return [], 30.0
    fps = float(doc.get("out_fps") or doc.get("fps") or 30)
    pieces = doc.get("pieces")
    if isinstance(pieces, list):
        values = [round(float(piece[key]) * fps) for piece in pieces for key in ("src0", "src1") if key in piece]
        return values, fps
    values: list[int] = []
    for item in doc.get("cut") or doc.get("cuts") or []:
        if not isinstance(item, dict):
            continue
        for key in ("t0", "t1", "from", "to", "start", "end"):
            value = item.get(key)
            if isinstance(value, int | float) and not isinstance(value, bool):
                values.append(round(float(value) * fps))
    return values, fps


def _cut_result(expected: Path, run: Path) -> StageResult | None:
    want, got = _edl(expected), _edl(run)
    if want is None:
        return None
    a, _fps = _boundaries(want)
    b, _ = _boundaries(got)
    if len(a) != len(b) or not a:
        return StageResult("cut", "differs", {"expected": len(a), "actual": len(b)}, "cut boundary count changed")
    deltas = [abs(x - y) for x, y in zip(a, b, strict=True)]
    maximum = max(deltas, default=0)
    status: Status = "match" if maximum == 0 else "close" if maximum <= 2 else "differs"
    cause = (
        "same cut boundaries"
        if status == "match"
        else "cut boundaries are within two frames"
        if status == "close"
        else "cut boundaries moved by more than two frames"
    )
    return StageResult("cut", status, {"max_frames": maximum, "changed": sum(delta > 0 for delta in deltas)}, cause)


def _word_values(doc: Any) -> list[str]:
    values = _payload(doc, "words")
    out: list[str] = []
    for item in values if isinstance(values, list) else []:
        value = (
            item[2]
            if isinstance(item, list) and len(item) >= 3
            else item.get("word", item.get("text"))
            if isinstance(item, dict)
            else None
        )
        if isinstance(value, str):
            out.extend(re.findall(r"[a-z0-9']+", value.lower()))
    return out


def _words_result(expected: Path, run: Path) -> StageResult | None:
    want = _load(expected, ("words_out.json", "work/words_out.json"))
    if want is None:
        return None
    got = _load(run, ("work/words_out.json", "words_out.json"))
    a, b = _word_values(want), _word_values(got)
    common = sum((Counter(a) & Counter(b)).values())
    overlap = common / max(1, len(a), len(b))
    exact = a == b
    status: Status = "match" if exact else "close" if overlap >= 0.98 else "differs"
    cause = (
        "same kept words"
        if exact
        else "kept-word overlap is at least 98%"
        if status == "close"
        else "kept-word overlap is below 98%"
    )
    return StageResult("words", status, {"overlap": round(overlap, 4), "expected": len(a), "actual": len(b)}, cause)


def _qa(root: Path) -> Any | None:
    return _load(root, ("qa.json", "out/qa.json"))


def _qa_result(expected: Path, run: Path) -> StageResult | None:
    if _qa(expected) is None:
        return None
    got = _qa(run)
    failed = []
    if isinstance(got, dict):
        failed = sorted(
            set(got.get("failed") or []) | {key for key, value in (got.get("gates") or {}).items() if value is not True}
        )
    if not isinstance(got, dict) or got.get("pass") is not True or failed:
        return StageResult("qa", "differs", {"failed": failed or ["qa report missing"]}, "one or more QA gates did not pass")
    return StageResult("qa", "match", {"failed": []}, "all QA gates pass")


def _loudness(qa: Any) -> float | None:
    if not isinstance(qa, dict):
        return None
    value = ((qa.get("info") or {}).get("loudness") or {}).get("I")
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _audio_result(expected: Path, run: Path) -> StageResult | None:
    want = _loudness(_qa(expected))
    if want is None:
        return None
    got = _loudness(_qa(run))
    if got is None:
        return StageResult("audio", "differs", {"loudness_lu": None}, "integrated loudness was not measured")
    delta = round(abs(got - want), 3)
    status: Status = "match" if delta == 0 else "close" if delta <= 0.5 else "differs"
    cause = (
        "same integrated loudness"
        if status == "match"
        else "integrated loudness is within 0.5 LU"
        if status == "close"
        else "integrated loudness differs by more than 0.5 LU"
    )
    return StageResult("audio", status, {"loudness_lu": delta, "expected_lufs": want, "actual_lufs": got}, cause)


def _decision_ids(value: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("id", "decision_id") and isinstance(item, str) and _DECISION_ID.fullmatch(item):
                out.add(item)
            elif isinstance(item, dict | list):
                out |= _decision_ids(item)
    elif isinstance(value, list):
        for item in value:
            out |= _decision_ids(item)
    return out


def _decisions_result(expected: Path, run: Path) -> StageResult | None:
    want = _load(expected, ("decisions.json", "decision-log.json", "decision_log.json", "review.json", "work/draft/review.json"))
    if want is None:
        return None
    got = _load(
        run,
        (
            "work/decisions.json",
            "decisions.json",
            "work/decision-log.json",
            "decision-log.json",
            "work/draft/review.json",
            "review.json",
        ),
    )
    a, b = _decision_ids(want), _decision_ids(got)
    missing, added = sorted(a - b), sorted(b - a)
    status: Status = "match" if not missing and not added else "differs"
    cause = "same deterministic decision ids" if status == "match" else "deterministic decision ids changed"
    return StageResult("decisions", status, {"missing": missing, "added": added}, cause)


def _model_text(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("title", "name") and isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict | list):
                out.extend(_model_text(item))
    elif isinstance(value, list):
        for item in value:
            out.extend(_model_text(item))
    return out


def _text_result(expected: Path, run: Path) -> StageResult | None:
    want = _load(expected, ("chapters.json", "plan.json", "work/plan.json", "meta.json", "out/meta.json"))
    if want is None:
        return None
    got = _load(run, ("work/chapters.json", "chapters.json", "work/plan.json", "plan.json", "out/meta.json", "meta.json"))
    a, b = _model_text(want), _model_text(got)
    changed = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    cause = "model-tier text matches" if changed == 0 else "model-tier text changed; reported only, never failed"
    return StageResult("model_text", "match", {"changed": changed, "expected": a, "actual": b}, cause)


def compare(expected_dir: Path, run_dir: Path) -> list[StageResult]:
    """Return per-stage tolerance results for a recorded expected folder and one run folder."""
    expected, run = Path(expected_dir), Path(run_dir)
    if not expected.is_dir():
        raise RushesError("usage", f"expected example folder not found: {expected}")
    if not run.is_dir():
        raise RushesError("usage", f"run folder not found: {run}")
    results = [
        _cut_result(expected, run),
        _words_result(expected, run),
        _qa_result(expected, run),
        _audio_result(expected, run),
        _decisions_result(expected, run),
        _text_result(expected, run),
    ]
    return [result for result in results if result is not None]


def overall(results: list[StageResult]) -> Status:
    return (
        "differs"
        if any(result.status == "differs" for result in results)
        else "close"
        if any(result.status == "close" for result in results)
        else "match"
    )


def example_for_run(run_dir: Path) -> str | None:
    from . import examples  # noqa: PLC0415

    run = Path(run_dir).resolve()
    state = _load(run, ("state.json",)) or {}
    known = set(examples.known_slugs())
    named = state.get("example") if isinstance(state, dict) else None
    if isinstance(named, str) and named in known:
        return named
    take = Path(str(state.get("take") or "")).name if isinstance(state, dict) else ""
    for candidate in (take, run.name, *(part for part in run.parts if part in known)):
        if candidate in known:
            return candidate
    return None


def example_hint(run_dir: Path) -> dict[str, str] | None:
    slug = example_for_run(run_dir)
    if slug is None:
        return None
    run = Path(run_dir).resolve()
    return {"slug": slug, "command": f"rushes examples check {slug} {run}"}
