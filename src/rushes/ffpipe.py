"""A subprocess that streams raw frames through stdin or stdout, its stderr in a temporary file.

Reading frames from (or writing them to) an ffmpeg pipe while stderr is also a pipe can stall: once ffmpeg has written
a pipe buffer's worth of messages it blocks on stderr, and the stream stops. ``Pipe`` sends stderr to an unnamed
temporary file instead, so it can never fill, and keeps the text for the error message on failure.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Sequence


class Pipe:
    """``Pipe(cmd, stdin=True)`` (feed frames to ``.stdin``) or ``Pipe(cmd, stdout=True)`` (read frames from
    ``.stdout``). End with ``finish()`` -> ``(exit code, stderr text)`` once the stream has ended by itself (the real exit
    code), ``stop()`` when a reader's consumer stops early (the process is killed, its code means nothing), or
    ``abort()`` on an error."""

    def __init__(self, cmd: Sequence[str], *, stdin: bool = False, stdout: bool = False):
        self._err = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(  # noqa: S603 - the callers build the command
                list(map(str, cmd)),
                stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
                stdout=subprocess.PIPE if stdout else subprocess.DEVNULL,
                stderr=self._err,
            )
        except BaseException:
            self._err.close()
            raise
        self.stdin, self.stdout = self.proc.stdin, self.proc.stdout

    def stderr_text(self) -> str:
        """Everything the process wrote to stderr so far, stripped."""
        if self._err.closed:
            return ""
        self._err.flush()
        self._err.seek(0)
        return self._err.read().decode(errors="replace").strip()

    def _close_pipes(self) -> None:
        for f in (self.stdin, self.stdout):
            if f:
                try:
                    f.close()
                except OSError:  # BrokenPipeError on a stdin the process stopped reading
                    pass

    def finish(self) -> tuple[int, str]:
        """Close the pipes, wait for the process; ``(exit code, stderr text)``."""
        self._close_pipes()
        code = self.proc.wait()
        text = self.stderr_text()
        self._err.close()
        return code, text

    def stop(self) -> tuple[int, str]:
        """For a reader whose consumer stopped early: kill the process if it still runs, then ``finish``. The code is
        then ``-9`` (killed) or ``-13`` (it hit the closed pipe), which callers treat as no failure."""
        if self.stdout:
            self.stdout.close()
        if self.proc.poll() is None:
            self.proc.kill()
        return self.finish()

    def abort(self) -> None:
        """Kill the process and release everything (an error elsewhere: its result is not wanted)."""
        if self.proc.poll() is None:
            self.proc.kill()
        self._close_pipes()
        self.proc.wait()
        self._err.close()
