# Golden images

Synthetic images rendered by the tests themselves (numpy only: no camera footage, no person). Released under CC0.

| File | Made by | Regenerate |
|---|---|---|
| `camoverlay_rounded.png` | `tests/test_camoverlay.py::golden_scene` (a gradient "camera" with a disc, over a text-bar "screen", rounded style, 640x360) | `RUSHES_UPDATE_GOLDEN=1 uv run pytest tests/test_camoverlay.py -k golden`, then look at the image before committing |
