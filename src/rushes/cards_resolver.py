"""Short-lived DNS worker for source-card network captures."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path


def _write_result(path: Path, result: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)


def main() -> int:
    host, raw_port, raw_result = sys.argv[1:4]
    result_path = Path(raw_result)
    wedge_file = os.environ.get("_RUSHES_TEST_CARDS_WEDGE_DNS")
    if wedge_file:
        Path(wedge_file).write_text(str(os.getpid()))
        while True:
            time.sleep(60)
    try:
        answers = socket.getaddrinfo(host, int(raw_port), type=socket.SOCK_STREAM)
        result = {"ok": True, "answers": answers}
    except OSError as error:
        result = {"ok": False, "error": str(error)}
    _write_result(result_path, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
