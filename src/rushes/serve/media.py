"""Pictures and sound for the local API: before / after frames per stage, and waveform peaks. ffmpeg on local files.

Every path comes through ``guard.confine``: the source the EDL names must lie under the serve root."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import subprocess
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ..contract import RushesError
from ..util import jload, which
from . import guard
from .guard import Refused, confine

PICTURE_STAGES = ("render", "draft", "skin", "bokeh")  # stages with a picture at output time


class NotThere(Exception):
    """A file the request needs does not exist (yet): 404 with ``fix``."""

    def __init__(self, message: str, fix: str):
        super().__init__(message)
        self.message, self.fix = message, fix


def _ffmpeg() -> str:
    f = which("ffmpeg")
    if not f:
        raise RushesError("missing_tool", "ffmpeg not found", fix="install ffmpeg 6+ and put it on PATH")
    return f


def frame_png(video: Path, t: float, height: int) -> bytes:
    """One frame of ``video`` at ``t`` seconds as PNG, ``height`` pixels high."""
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(video), "-frames:v", "1",
           "-vf", f"scale=-2:{height}", "-f", "image2pipe", "-vcodec", "png", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, timeout=60, check=False)  # noqa: S603
    if r.returncode != 0 or not r.stdout:
        raise RushesError(
            "stage_failed", f"ffmpeg could not read a frame of {video.name} at {t:.3f}s", fix="check the file plays"
        )
    return r.stdout


def piece_at(edl: dict, at: float) -> tuple[int, dict]:
    pieces = edl["pieces"]
    for k, p in enumerate(pieces):
        if p["out0"] <= at < p["out1"]:
            return k, p
    if pieces and abs(at - pieces[-1]["out1"]) < 1e-6:
        return len(pieces) - 1, pieces[-1]
    raise RushesError(
        "usage",
        f"at={at} is outside the edit (0 to {edl.get('runtime', pieces[-1]['out1'] if pieces else 0)} s)",
        fix="pass an output time inside the video",
    )


def _need(run: Path, rel: str, what: str, fix: str, why: str | None = None) -> Path:
    """``run/rel`` resolved inside the run folder (a symlink out of it counts as missing), when it is a file.
    ``why`` says why it is missing when that is by design (else the message reads "no <what> yet")."""
    try:
        p = confine(run, rel)
    except Refused:
        raise NotThere(f"no {what}", fix) from None
    if not p.is_file():
        raise NotThere(f"no {what}: {why}" if why else f"no {what} yet", fix)
    return p


def _source(root: Path, run: Path, source: str) -> Path:
    """The take's video: the EDL's source when it lies under the root, else the file of that name in the run's take
    folder (<take>/_rushes/<profile>: a take folder that was moved or copied). Never a file outside the root."""
    take = run.parent.parent
    for cand in (source, str(take / Path(source).name)):
        if not cand:
            continue
        try:
            p = confine(root, str(Path(cand).resolve().relative_to(Path(root).resolve())))
        except (ValueError, Refused):
            continue
        if p.is_file():
            return p
    raise NotThere("the take's source video is not under the serve root", "serve the folder that holds the take")


def _master_offset(run: Path, edl: dict) -> float:
    """Seconds the master (or draft) carries in front of the edit: a held lead-in picture or an intro clip."""
    from ..timeline import master_offset_s

    mj = run / "out" / "master.json"
    return master_offset_s(edl, jload(mj) if mj.exists() else None)


def before_after(root: Path, run: Path, stage: str, at: float, view: str, height: int, rerun: str) -> bytes:
    """PNG of the source frame (before) and ``stage``'s picture (after) at output time ``at``; ``view`` side / before /
    after. ``rerun`` is the command that makes the run's files (for fixes)."""
    if stage not in PICTURE_STAGES:
        raise NotThere(f"stage {stage} has no picture of its own", f"use one of: {', '.join(PICTURE_STAGES)}")
    edl_p = _need(run, "work/edl.json", "edit (work/edl.json)", f"{rerun} --to cut")
    edl = jload(edl_p)
    k, piece = piece_at(edl, at)
    src = _source(root, run, str(edl.get("source") or ""))
    t_src = piece["src0"] + (at - piece["out0"])
    fps = float(edl.get("out_fps") or edl.get("fps") or 30)
    if stage == "render":
        after, t_after = _need(run, "out/master.mp4", "master", rerun), at + _master_offset(run, edl)
    elif stage == "draft":
        after, t_after = _need(run, "work/draft/draft.mp4", "draft", f"{rerun} --tier draft"), at + _master_offset(run, edl)
    else:
        after = _need(
            run,
            f"work/mezz/{k:04d}.mkv",
            f"{stage} picture for piece {k}",
            f"{rerun} --force --only {stage} --set render.keep_mezzanine=true",
            why="the stage pictures (work/mezz) are removed once the master passes QA",
        )
        t_after = (round(at * fps) - int(piece["f0"])) / fps
    if view == "before":
        return frame_png(src, t_src, height)
    if view == "after":
        return frame_png(after, t_after, height)
    from PIL import Image  # noqa: PLC0415

    a = Image.open(io.BytesIO(frame_png(src, t_src, height))).convert("RGB")
    b = Image.open(io.BytesIO(frame_png(after, t_after, height))).convert("RGB")
    gap = max(2, height // 90)
    out = Image.new("RGB", (a.width + gap + b.width, height), (20, 20, 20))
    out.paste(a, (0, 0))
    out.paste(b, (a.width + gap, 0))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ bounded ffmpeg / ffprobe

SOURCE_JOBS = 2  # ffprobe / ffmpeg runs on a take's own files at once (each also holds a thread)
PROBE_TIMEOUT = 30  # seconds: ffprobe on one source file
POSTER_TIMEOUT = 60  # seconds: one poster frame
PEAKS_TIMEOUT = 600  # seconds: decoding one file's audio
PROBE_MAX = 4 << 20  # bytes of ffprobe JSON read
POSTER_MAX = 16 << 20  # bytes of JPEG read
_JOBS = threading.BoundedSemaphore(SOURCE_JOBS)


def _run(cmd: list[str], *, timeout: float, max_out: int | None = None, sink: Callable[[bytes], None] | None = None,
         pass_fds: tuple[int, ...] = (), what: str = "ffmpeg") -> tuple[int, bytes]:  # fmt: skip
    """Run ``cmd`` (at most SOURCE_JOBS at once) and stream its stdout: to ``sink`` chunk by chunk, else into memory
    (``RushesError`` past ``max_out`` bytes). The process is killed when it runs past ``timeout`` seconds, when
    the output is too long and on any error. stderr is dropped. Returns (exit code, stdout or b"" with a sink)."""
    with _JOBS:
        p = subprocess.Popen(  # noqa: S603
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, pass_fds=pass_fds
        )
        late = threading.Event()

        def kill() -> None:
            late.set()
            with contextlib.suppress(OSError):
                p.kill()

        timer = threading.Timer(timeout, kill)
        timer.daemon = True
        timer.start()
        buf, size = bytearray(), 0
        try:
            assert p.stdout is not None
            while chunk := p.stdout.read(1 << 16):
                size += len(chunk)
                if sink is not None:
                    sink(chunk)
                    continue
                if max_out is not None and size > max_out:
                    raise RushesError("stage_failed", f"{what} wrote more than {max_out} bytes", fix="check the file plays")
                buf += chunk
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()
            if p.stdout:
                p.stdout.close()
            p.wait()
        if late.is_set():
            raise RushesError(
                "stage_failed", f"{what} took longer than {timeout:g} s and was stopped", fix="check the file plays"
            )
        return p.returncode, bytes(buf)


class _LRU:
    """A small thread-safe least-recently-used map: the in-memory caches never grow without bound."""

    def __init__(self, size: int):
        self.size, self._d, self._lock = size, OrderedDict(), threading.Lock()

    def get(self, key):  # noqa: ANN001, ANN201
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        return None

    def put(self, key, value) -> None:  # noqa: ANN001
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)


_flights: dict[object, concurrent.futures.Future] = {}
_flight_lock = threading.Lock()


def single_flight(key: object, fn: Callable[[], object]) -> object:
    """``fn()``, run once for all callers that ask for the same ``key`` at the same time (the others wait for its
    result or error)."""
    with _flight_lock:
        fut = _flights.get(key)
        lead = fut is None
        if lead:
            fut = _flights[key] = concurrent.futures.Future()
    assert fut is not None
    if not lead:
        return fut.result()
    try:
        out = fn()
    except BaseException as e:
        fut.set_exception(e)
        raise
    else:
        fut.set_result(out)
        return out
    finally:
        with _flight_lock:
            _flights.pop(key, None)


class Src:
    """A source file that is held open: ffmpeg and ffprobe are handed the descriptor (``/proc/self/fd/N`` or
    ``/dev/fd/N`` with the descriptor passed to the child), so the file that was opened beneath the take folder without
    following a link is the file that gets processed, whatever happens to its name afterwards. Without descriptor
    paths (Windows) they get the path: a name swapped in between could be followed (best effort, documented)."""

    def __init__(self, name: str, path: Path, fd: int | None, st: os.stat_result):
        self.name, self.path, self.fd, self.st = name, path, fd, st
        held = guard.fd_path(fd) if fd is not None else None
        self.arg = held or str(path)
        self.pass_fds: tuple[int, ...] = (fd,) if held and fd is not None else ()

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


@contextlib.contextmanager
def open_src(base: Path, rel: str) -> Iterator[Src]:
    """``base/rel`` opened beneath ``base`` without following a link, as a ``Src`` (``Refused`` when it is not a
    regular file there)."""
    fd = guard.open_beneath(base, rel)
    try:
        yield Src(Path(rel).name, Path(os.path.realpath(base)) / rel, fd, os.fstat(fd))
    finally:
        os.close(fd)


def _arg(src: Path | Src) -> tuple[str, tuple[int, ...]]:
    return (src.arg, src.pass_fds) if isinstance(src, Src) else (str(src), ())


def probe_file(src: Path | Src) -> dict:
    """ffprobe's streams and format of a source file, within PROBE_TIMEOUT and PROBE_MAX bytes of output. ``ValueError``
    when ffprobe fails or does not answer in JSON; ``RushesError`` on a timeout."""
    arg, fds = _arg(src)
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", arg]
    rc, data = _run(cmd, timeout=PROBE_TIMEOUT, max_out=PROBE_MAX, pass_fds=fds, what="ffprobe")
    if rc != 0:
        raise ValueError("ffprobe could not read the file")
    return json.loads(data)


PEAK_RATE = 8000
PEAK_BASE = 20000  # buckets kept in work/peaks.json; every request's n is folded down from these


NO_AUDIO = "no audio track"


def peaks(run: Path, n: int, rerun: str, fallback: Callable[[int], dict] | None = None) -> dict:
    """Min / max per bucket over the master's audio (else the draft's; else ``fallback(n)``, the take's own audio):
    computed once at PEAK_BASE buckets, cached in work/peaks.json, folded down to ``n`` buckets per request. ``source``
    is the file it was read from, ``from`` which kind: master | draft | source."""
    for rel, kind in (("out/master.mp4", "master"), ("work/draft/draft.mp4", "draft")):  # noqa: B007 (used after break)
        try:
            src = _need(run, rel, rel, rerun)
            break
        except NotThere:
            continue
    else:
        if fallback is not None:
            return fallback(n)
        raise NotThere("no master or draft to draw a waveform from", rerun)
    st = src.stat()
    stamp = {"source": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "base": PEAK_BASE}
    try:
        cache = confine(run, "work/peaks.json")
    except Refused:
        raise NotThere("work/peaks.json leaves the run folder", "remove the link work/peaks.json") from None
    doc = None
    if cache.is_file():
        try:
            doc = json.loads(cache.read_text())
        except ValueError:
            doc = None
        if not isinstance(doc, dict) or doc.get("stamp") != stamp:
            doc = None
    if doc is None:
        doc = _base_peaks(src, rel, stamp)
        if cache.parent.is_dir():  # a run folder without work/ (copied out by hand) is answered, not cached
            _write_new(cache, json.dumps(doc, separators=(",", ":")))
    return {k: v for k, v in doc.items() if k != "stamp"} | {"source": rel, "from": kind, "peaks": fold(doc["peaks"], n)}


def _write_new(dest: Path, text: str | bytes) -> None:
    """Write ``dest`` atomically through a fresh temporary file (O_EXCL: never an existing name, never a link), then
    replace. ``os.replace`` swaps the name itself: a link at ``dest`` is replaced, not followed."""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".peaks-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode() if isinstance(text, str) else text)
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def fold(base: list[list[float]], n: int) -> list[list[float]]:
    """``base`` min / max pairs folded into ``n`` buckets (or fewer, when there are fewer)."""
    if len(base) <= n:
        return base
    edges = np.linspace(0, len(base), n + 1).astype(int)
    a = np.asarray(base, dtype=np.float32)
    return [[round(float(a[i:j, 0].min()), 4), round(float(a[i:j, 1].max()), 4)] for i, j in zip(edges[:-1], edges[1:]) if j > i]


class PeakAgg:
    """Min / max per bucket of a mono s16 stream of unknown length in bounded memory: at most ``2 * base`` buckets
    are kept; when there are more, neighbours merge and the bucket width doubles. ``result()`` folds them to at most
    ``base`` buckets. Memory depends on ``base``, never on the duration."""

    def __init__(self, base: int):
        self.cap, self.base, self.w, self.n = 2 * base, base, 1, 0
        self.lo, self.hi = np.empty(0, np.int16), np.empty(0, np.int16)
        self.part: tuple[int, int, int] | None = None  # (min, max, samples) of the bucket being filled

    def feed(self, x: np.ndarray) -> None:
        self.n += len(x)
        self._feed(x)

    def _feed(self, x: np.ndarray) -> None:
        if self.part is not None and len(x):
            need = self.w - self.part[2]
            head, x = x[:need], x[need:]
            lo, hi, k = self.part
            self.part = (min(lo, int(head.min())), max(hi, int(head.max())), k + len(head))
            if self.part[2] == self.w:
                lo, hi, _ = self.part
                self.part = None
                self._add(np.array([lo], np.int16), np.array([hi], np.int16))
        if not len(x):
            return
        w = self.w
        if self.part is None and len(x) < w:
            self.part = (int(x.min()), int(x.max()), len(x))
            return
        k = len(x) // w
        if k:
            m = x[: k * w].reshape(k, w)
            self._add(m.min(axis=1), m.max(axis=1))  # may double self.w and leave a part
        rest = x[k * w :]
        if len(rest):
            self._feed(rest)

    def _add(self, lo: np.ndarray, hi: np.ndarray) -> None:
        self.lo, self.hi = np.concatenate([self.lo, lo]), np.concatenate([self.hi, hi])
        while len(self.lo) > self.cap:
            if len(self.lo) % 2:  # the odd last bucket becomes the start of the (now wider) one being filled
                plo, phi, k = self.part or (32767, -32768, 0)
                self.part = (min(plo, int(self.lo[-1])), max(phi, int(self.hi[-1])), k + self.w)
                self.lo, self.hi = self.lo[:-1], self.hi[:-1]
            self.lo, self.hi = self.lo.reshape(-1, 2).min(axis=1), self.hi.reshape(-1, 2).max(axis=1)
            self.w *= 2

    def result(self) -> list[list[float]]:
        lo, hi = self.lo, self.hi
        if self.part is not None:
            lo, hi = np.append(lo, np.int16(self.part[0])), np.append(hi, np.int16(self.part[1]))
        pairs = [[round(float(a) / 32768.0, 4), round(float(b) / 32768.0, 4)] for a, b in zip(lo, hi)]
        return fold(pairs, self.base)


def _base_peaks(src: Path | Src, rel: str, stamp: dict, stream: int | None = None) -> dict:
    """``stream``: the audio stream to read (``0:a:<stream>``); None for ffmpeg's default choice. The decoded audio
    (mono, PEAK_RATE) is read in chunks into a ``PeakAgg``: memory does not grow with the length of the file."""
    pick = ["-map", f"0:a:{stream}"] if stream is not None else []
    arg, fds = _arg(src)
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-i", arg, *pick, "-vn", "-ac", "1", "-ar", str(PEAK_RATE),
           "-f", "s16le", "-"]  # fmt: skip
    agg, odd = PeakAgg(PEAK_BASE), [b""]

    def sink(chunk: bytes) -> None:
        data = odd[0] + chunk
        k = len(data) & ~1
        odd[0] = data[k:]
        if k:
            agg.feed(np.frombuffer(data[:k], dtype="<i2"))

    rc, _ = _run(cmd, timeout=PEAKS_TIMEOUT, sink=sink, pass_fds=fds)
    if rc != 0:
        raise RushesError("stage_failed", f"ffmpeg could not decode the audio of {rel}", fix="check the file plays")
    return {
        "schema": "rushes.peaks/1",
        "source": rel,
        "duration": round(agg.n / PEAK_RATE, 3),
        "rate": PEAK_RATE,
        "peaks": agg.result(),
        "stamp": stamp,
    }


# ------------------------------------------------------------------------------------------------ the take's own audio


_AUDIO_STREAMS = _LRU(512)  # (path, dev, ino, size, mtime_ns) -> ffprobe audio streams (bounded)


def _audio_streams(tdir: Path, rel: str) -> list[dict]:
    """The audio streams of ``tdir/rel``, probed through the descriptor it was opened with ([] when unreadable)."""
    from ..media import audio_streams  # noqa: PLC0415

    try:
        with open_src(tdir, rel) as src:
            st = src.st
            key = (str(src.path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if (hit := _AUDIO_STREAMS.get(key)) is not None:
                return hit
            try:
                found = single_flight(("probe", key), lambda: audio_streams(probe_file(src)))
            except RushesError:  # too slow: not cached, so a later try can succeed
                return []
            except Exception:  # noqa: BLE001 (an unreadable file has no audio to draw)
                found = []
            _AUDIO_STREAMS.put(key, found)
            return found  # type: ignore[return-value]
    except (Refused, OSError):
        return []


def _track(streams: list[dict], setting: object) -> int:
    """The voice stream as ingest picks it (``ingest.audio_track``: auto, a number or part of a title); 0 when the
    setting does not fit this file (the run's ingest reports that, the waveform does not)."""
    from ..stages.ingest import choose_audio_track  # noqa: PLC0415

    try:
        return choose_audio_track(streams, setting).index
    except Exception:  # noqa: BLE001
        return 0


def _regular(take: Path, name: str) -> Path | None:
    """``take/name`` when it is a regular file directly in the take folder (no link). Only used to choose a file:
    what is probed or decoded is always the descriptor ``open_src`` holds."""
    if not guard.safe_name(name, spaces=True):
        return None
    try:
        os.close(guard.open_beneath(take, name))
    except Refused:
        return None
    return Path(os.path.realpath(take)) / name


def source_audio(root: Path, take: str, prof: str, settings: dict) -> tuple[Path, int | None, str]:
    """(file, audio stream or None, label) of the take's own voice, before any mix exists, chosen as ingest does:
    the run's work/voice.wav (ingest's output); else work/ingest.json's audio_file or main with its audio_track; else
    the take's files: the [ingest] audio glob, the [ingest] main glob or the largest video that is not cam*, screen*
    or program*, then the other videos and the audio files, the first that has an audio stream. ``NotThere``
    (``NO_AUDIO``) when none has one. Only regular files directly in the take folder, never through a link."""
    from ..stages.ingest import pick  # noqa: PLC0415
    from .app import AUDIO_EXT, VIDEO_EXT, guess_role  # noqa: PLC0415

    tdir = Path(os.path.realpath(Path(root) / take))
    run_rel = f"_rushes/{prof}"
    if _regular_rel(tdir, f"{run_rel}/work/voice.wav"):
        return tdir / run_rel / "work" / "voice.wav", None, "work/voice.wav"
    track = settings.get("audio_track", "auto")
    ing = _json_beneath(tdir, f"{run_rel}/work/ingest.json")
    if isinstance(ing, dict):
        for key in ("audio_file", "main"):
            if isinstance(ing.get(key), str) and (p := _regular(tdir, Path(ing[key]).name)):
                rec = ing.get("audio_track") if isinstance(ing.get("audio_track"), dict) else {}
                if rec.get("file") == p.name and isinstance(rec.get("index"), int):
                    return p, rec["index"], p.name
                streams = _audio_streams(tdir, p.name)
                if streams:
                    return p, _track(streams, track), p.name
    files = [
        tdir / name
        for name, _st in guard.files_beneath(root, take)
        if guard.safe_name(name, spaces=True) and Path(name).suffix.lower() in VIDEO_EXT | AUDIO_EXT
    ]
    videos = [f for f in files if f.suffix.lower() in VIDEO_EXT]
    audios = [f for f in files if f.suffix.lower() in AUDIO_EXT]
    first: list[Path] = []
    if settings.get("audio"):
        if a := pick(files, str(settings["audio"]), set()):
            first.append(a)
    if settings.get("main"):
        if m := pick(videos, str(settings["main"]), set()):
            first.append(m)
    plain = sorted((v for v in videos if guess_role(v.name, True) is None), key=lambda f: -f.stat().st_size)
    for f in dict.fromkeys([*first, *plain, *videos, *audios]):
        streams = _audio_streams(tdir, f.name)
        if streams:
            return f, _track(streams, track), f.name
    raise NotThere(NO_AUDIO, "add a video or audio file with sound to the take folder")


def _regular_rel(base: Path, rel: str) -> bool:
    try:
        os.close(guard.open_beneath(base, rel))
    except Refused:
        return False
    return True


def _json_beneath(base: Path, rel: str) -> object:
    try:
        fd = guard.open_beneath(base, rel)
    except Refused:
        return None
    with os.fdopen(fd, "rb") as f:
        try:
            return json.loads(f.read(4 << 20))
        except ValueError:
            return None


def source_peaks(root: Path, take: str, prof: str, n: int, settings: dict) -> dict:
    """Peaks of the take's own audio (``source_audio``), cached per file, stream and size as
    <take>/_rushes/<prof>/work/peaks/source-<file key>-<size key>.json: folders made beneath the take folder without
    following a link, the file written through an O_EXCL temp and renamed (a planted link is replaced, never written
    through). A new file for the same source and stream replaces the older ones. The audio is decoded from the
    descriptor the file was opened with; two requests for the same file at once share one decode."""
    src, stream, label = source_audio(root, take, prof, settings)
    tdir = Path(os.path.realpath(Path(root) / take))
    segs = ["_rushes", prof, "work", "peaks"]
    with contextlib.ExitStack() as stack:
        try:
            held_src = stack.enter_context(open_src(tdir, src.relative_to(tdir).as_posix()))
        except (Refused, OSError, ValueError):
            raise NotThere(NO_AUDIO, "add a video or audio file with sound to the take folder") from None
        st = held_src.st
        skey = hashlib.sha256(json.dumps([str(src), stream]).encode()).hexdigest()[:12]
        fkey = hashlib.sha256(json.dumps([st.st_size, st.st_mtime_ns, PEAK_BASE]).encode()).hexdigest()[:12]
        name = f"source-{skey}-{fkey}.json"
        doc = _json_beneath(tdir, "/".join([*segs, name]))
        if not isinstance(doc, dict) or doc.get("schema") != "rushes.peaks/1" or not isinstance(doc.get("peaks"), list):

            def compute() -> dict:
                d = _base_peaks(held_src, label, {"file": label, "stream": stream, "base": PEAK_BASE}, stream)
                with contextlib.suppress(OSError, Refused):  # a folder that is a link: answered, not cached
                    _cache_beneath(tdir, segs, name, json.dumps(d, separators=(",", ":")), prune=(f"source-{skey}-", ".json", 1))
                return d

            doc = single_flight(("peaks", str(tdir), prof, name), compute)  # type: ignore[assignment]
    assert isinstance(doc, dict)
    out = {k: v for k, v in doc.items() if k != "stamp"}
    return out | {"source": label, "from": "source", "peaks": fold(doc["peaks"], n)}


def _prune(names: list[tuple[str, int]], prefix: str, suffix: str, keep: int, new: str) -> list[str]:
    """Which of ``names`` ((name, mtime_ns)) to delete so that, with ``new``, at most ``keep`` files with this prefix and
    suffix remain: the oldest go first."""
    mine = sorted((m, n) for n, m in names if n != new and n.startswith(prefix) and n.endswith(suffix))
    return [n for _m, n in mine[: max(0, len(mine) - (keep - 1))]]


def _cache_beneath(base: Path, segs: list[str], name: str, text: str | bytes, prune: tuple[str, str, int] | None = None) -> None:
    """Write ``base/segs/name``: each folder made or opened from its parent's descriptor with O_NOFOLLOW (POSIX), the
    file through an O_EXCL temp then renamed over ``name``. Without openat (Windows): by path after link checks.
    ``prune`` = (prefix, suffix, keep): afterwards the oldest other files with that prefix and suffix in the folder
    are deleted so that at most ``keep`` remain (this one included)."""
    if not guard._AT:  # noqa: SLF001
        d = guard._no_links(base, segs)  # noqa: SLF001 (racy, best effort)
        d.mkdir(parents=True, exist_ok=True)
        guard._no_links(base, segs)  # noqa: SLF001
        _write_new(d / name, text)
        if prune:
            with contextlib.suppress(OSError):
                found = [
                    (e.name, e.stat(follow_symlinks=False).st_mtime_ns) for e in os.scandir(d) if e.is_file(follow_symlinks=False)
                ]
                for old in _prune(found, prune[0], prune[1], prune[2], name):
                    os.unlink(d / old)
        return
    fd = os.open(os.path.realpath(base), os.O_RDONLY | guard._DIRECTORY)  # noqa: SLF001
    try:
        for seg in segs:
            with contextlib.suppress(FileExistsError):
                os.mkdir(seg, 0o755, dir_fd=fd)
            nfd = os.open(seg, os.O_RDONLY | guard._DIRECTORY | guard._NOFOLLOW, dir_fd=fd)  # noqa: SLF001
            os.close(fd)
            fd = nfd
        tmp = f".{name}.{os.urandom(6).hex()}.tmp"
        tfd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | guard._NOFOLLOW, 0o644, dir_fd=fd)  # noqa: SLF001
        try:
            with os.fdopen(tfd, "wb") as f:
                f.write(text.encode() if isinstance(text, str) else text)
            os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp, dir_fd=fd)
            raise
        if prune:
            found: list[tuple[str, int]] = []
            with contextlib.suppress(OSError), os.scandir(fd) as it:
                found = [(e.name, e.stat(follow_symlinks=False).st_mtime_ns) for e in it if e.is_file(follow_symlinks=False)]
            for old in _prune(found, prune[0], prune[1], prune[2], name):
                with contextlib.suppress(OSError):
                    os.unlink(old, dir_fd=fd)
    finally:
        os.close(fd)


# ------------------------------------------------------------------------------------------------ source posters

POSTER_W = 1280  # a poster is at most this wide
POSTER_AT_MAX = 5.0  # default time: 10% of the duration, at most this
POSTER_KEEP = 24  # cached posters kept per take (the oldest are deleted)


def _probe_av(p: Path | Src) -> dict:
    if not which("ffprobe"):
        raise RushesError("missing_tool", "ffprobe not found", fix="install ffmpeg 6+ (with ffprobe) and put it on PATH")
    try:
        return probe_file(p)
    except ValueError:
        return {"streams": [], "format": {}}


def _poster_frame(src: Path | Src, at: float) -> bytes:
    """One JPEG frame of ``src`` at ``at`` seconds, at most POSTER_W wide."""
    arg, fds = _arg(src)
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, at):.3f}", "-i", arg, "-frames:v", "1",
           "-vf", f"scale='min({POSTER_W},iw)':-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "-"]  # fmt: skip
    rc, data = _run(cmd, timeout=POSTER_TIMEOUT, max_out=POSTER_MAX, pass_fds=fds)
    if rc != 0 or not data:
        raise RushesError("stage_failed", f"ffmpeg could not read a frame of {src.name}", fix="check the file plays")
    return data


def poster(root: Path, take: str, name: str, at: float | None) -> bytes:
    """A JPEG of the take's source file ``name`` (directly in the take folder, a regular file, no link) at ``at``
    seconds (default 10% of its duration, at most POSTER_AT_MAX; a given ``at`` is cut down to whole seconds, so there
    are few distinct posters per file), cached as <take>/_rushes/_posters/<key>.jpg (key: name, size, mtime, time),
    written through an O_EXCL temp beneath the take folder without following a link; at most POSTER_KEEP are kept per
    take (the oldest go). The file is probed and read through one held descriptor. ``NotThere`` "no video stream"
    for an audio-only file."""
    from ..media import video_stream  # noqa: PLC0415

    tdir = Path(os.path.realpath(Path(root) / take))
    if not guard.safe_name(name, spaces=True):
        raise NotThere(f"not found: source {name!r}", "list the take's files with GET /api/takes/{take}/files")
    with contextlib.ExitStack() as stack:
        try:
            src = stack.enter_context(open_src(tdir, name))
        except Refused:
            raise NotThere(f"not found: source {name!r}", "list the take's files with GET /api/takes/{take}/files") from None
        st = src.st
        pr = _probe_av(src)
        if video_stream(pr) is None:
            raise NotThere("no video stream", "a poster needs a video file; this one is audio only")
        dur = float((pr.get("format") or {}).get("duration") or 0)
        t = min(POSTER_AT_MAX, dur * 0.1) if at is None else float(int(at))
        if dur > 0:
            t = min(t, max(0.0, dur - 0.05))
        key = hashlib.sha256(json.dumps([name, st.st_size, st.st_mtime_ns, round(t, 3)]).encode()).hexdigest()[:16]
        segs, fname = ["_rushes", "_posters"], f"{key}.jpg"
        try:
            fd = guard.open_beneath(tdir, "/".join([*segs, fname]))
        except Refused:
            fd = None
        if fd is not None:
            with os.fdopen(fd, "rb") as f:
                data = f.read(16 << 20)
            if data.startswith(b"\xff\xd8"):
                return data

        def make() -> bytes:
            jpg = _poster_frame(src, t)
            with contextlib.suppress(OSError, Refused):  # a folder that is a link: answered, not cached
                _cache_beneath(tdir, segs, fname, jpg, prune=("", ".jpg", POSTER_KEEP))
            return jpg

        return single_flight(("poster", str(tdir), fname), make)  # type: ignore[return-value]
