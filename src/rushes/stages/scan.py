"""scan: secrets and personal data in what the edit keeps, before any picture work.

Built-in patterns cover common key/token formats, private keys, spoken passwords, e-mail addresses, phone numbers and
card numbers (Luhn-checked). gitleaks (MIT) adds its rule set when installed. OCR of kept frames (RapidOCR, Apache-2.0)
is opt-in via [scan] ocr and the rushes[ocr] extra.
"""

from __future__ import annotations

import re
import subprocess

from ..artifacts import read_artifact, write_artifact
from ..pipeline import TAKE_EDITS, Ctx, StageFailed, stage
from ..util import log, run, which

SECRETS = [
    ("aws-access-key", r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github-token", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    ("slack-token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    ("openai-style-key", r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ("google-api-key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("private-key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ("spoken-password", r"\b(my|the)\s+(password|passcode|pin|api key|secret key)\s+(is|was)\s+\S+"),
]
PII = [
    ("email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ("phone", r"(?<!\d)(\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"),
    ("card-number", r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
]


def luhn(digits: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", digits)]
    if len(d) < 13:
        return False
    s = sum(d[-1::-2]) + sum(sum(divmod(2 * x, 10)) for x in d[-2::-2])
    return s % 10 == 0


def scan_text(text: str, secrets: bool = True, pii: bool = True, words: list[str] | None = None) -> list[dict]:
    hits = []
    for kind, pats in (("secret", SECRETS if secrets else []), ("pii", PII if pii else [])):
        for name, p in pats:
            for m in re.finditer(p, text, re.I if name == "spoken-password" else 0):
                if name == "card-number" and not luhn(m.group(0)):
                    continue
                hits.append({"kind": kind, "rule": name, "match": m.group(0)})
    for p in words or []:
        for m in re.finditer(p, text, re.I):
            hits.append({"kind": "word", "rule": p, "match": m.group(0)})
    return hits


def gitleaks(text: str) -> list[dict]:
    if not which("gitleaks"):
        return []
    r = subprocess.run(
        ["gitleaks", "stdin", "--no-banner", "--report-format", "json", "--report-path", "-", "--exit-code", "0"],
        input=text,
        capture_output=True,
        text=True,
    )
    try:
        import json  # noqa: PLC0415

        return [
            {"kind": "secret", "rule": f"gitleaks:{f.get('RuleID')}", "match": f.get("Secret", "")[:8] + "..."}
            for f in json.loads(r.stdout or "[]")
        ]
    except ValueError:
        return []


def ocr_frames(ctx: Ctx, edl: dict) -> list[dict]:
    try:
        from rapidocr import RapidOCR  # noqa: PLC0415
    except ImportError:
        log('scan: [scan] ocr is on but rapidocr is not installed (pip install "rushes[ocr]"); skipped')
        return []
    eng = RapidOCR()
    d = ctx.w("scan_frames")
    d.mkdir(exist_ok=True)
    hits = []
    for i, p in enumerate(edl["pieces"]):
        t = p["src0"] + 0.5
        while t < p["src1"]:
            f = d / f"f{i:04d}_{t:.1f}.png"
            run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-ss",
                    f"{t:.2f}",
                    "-i",
                    edl["source"],
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=1280:-2",
                    f,
                ]
            )
            res = eng(str(f))
            txt = " ".join(getattr(res, "txts", None) or [])
            for h in scan_text(txt, bool(ctx.p("scan.secrets")), bool(ctx.p("scan.pii")), ctx.p("scan.words")):
                hits.append(dict(h, source="ocr", src_t=round(t, 2)))
            t += 3.0
    return hits


@stage(
    "scan", reads=["scan"], inputs=["work/edl.json", "work/sentences.json", TAKE_EDITS], outputs=["work/scan.json"], tool="ffmpeg"
)
def scan(ctx: Ctx) -> None:
    """Secrets and personal data in the kept transcript (and optionally on screen, via OCR), before any picture work."""
    if not ctx.p("scan.enabled", True):
        write_artifact(ctx.w("scan.json"), "scan", {"enabled": False, "hits": [], "review": []})
        return
    edl = read_artifact(ctx.w("edl.json"), "edl")
    sents = {s["id"]: s for s in read_artifact(ctx.w("sentences.json"), "sentences")}
    hits = []
    for sid in edl["kept_sentences"]:
        s = sents[sid]
        found = scan_text(s["text"], bool(ctx.p("scan.secrets")), bool(ctx.p("scan.pii")), ctx.p("scan.words"))
        if ctx.p("scan.secrets"):
            found += gitleaks(s["text"])
        hits += [dict(h, sentence=sid, src_t=s["t0"]) for h in found]
    if ctx.p("scan.ocr"):
        hits += ocr_frames(ctx, edl)
    policy = ctx.p("scan.on_hit", "fail")
    review = [h for h in hits if "sentence" not in h or policy != "cut"]
    if policy == "cut" and any("sentence" in h for h in hits):
        from .cut import build_edl  # noqa: PLC0415

        drop = {h["sentence"] for h in hits if "sentence" in h}
        log(f"scan: cutting sentences {sorted(drop)} (policy cut)")
        build_edl(ctx, extra_cut=drop)
    res = {"enabled": True, "policy": policy, "hits": hits, "review": review if policy != "warn" else []}
    write_artifact(ctx.w("scan.json"), "scan", res)
    for h in hits:
        log(
            f"scan: {h['kind']} {h['rule']} at {h.get('src_t', '?')}s"
            + (f" (sentence {h['sentence']})" if "sentence" in h else "")
        )
    if review and policy == "fail":
        raise StageFailed(
            f"{len(review)} secret/personal-data hit(s) in the kept edit. Add the sentence ids to edits.json "
            f'{{"cut": [...]}} in the take folder (or set [scan] on_hit = "cut"), then re-run. Details: work/scan.json',
            fix='add the flagged sentence ids to edits.json {"cut": [...]} in the take folder, or set [scan] on_hit = "cut", then re-run',
        )
    log(f"scan: {len(hits)} hit(s), policy {policy}")
