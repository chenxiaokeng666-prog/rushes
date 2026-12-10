"""The UI's mock server checks `set` against the same reviewed keys as `rushes serve` (rushes.setkeys.SAFE_SET_KEYS).

ui/mock/safe-set-keys.json is that list; regenerate it when the keys change:
python -c "import json; from rushes.setkeys import SAFE_SET_KEYS as S; print(json.dumps(sorted(S), indent=1))" > ui/mock/safe-set-keys.json
"""

from __future__ import annotations

import json
from pathlib import Path

from rushes.setkeys import SAFE_SET_KEYS

MOCK_KEYS = Path(__file__).resolve().parents[1] / "ui" / "mock" / "safe-set-keys.json"


def test_mock_set_keys_match_serve():
    assert json.loads(MOCK_KEYS.read_text()) == sorted(SAFE_SET_KEYS)
