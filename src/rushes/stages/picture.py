"""picture: the video look, as a declarative filter plan the render stage applies in one pass.

Layout (single / picture-in-picture camera), aspect fit (crop / pad / blurred fill), denoise (ffmpeg hqdn3d), a .cube
LUT (ffmpeg lut3d) and an eq grade. The heavy per-frame work once reserved as ``picture.plugins`` (``bgblur``,
``skin``) is its own stages now (bokeh, skin): listing either in ``picture.plugins`` fails with the key to set.
"""

from __future__ import annotations

from pathlib import Path

from ..artifacts import read_artifact, write_artifact
from ..pipeline import Ctx, StageFailed, stage
from ..timeline import video_offset_s
from ..util import log

# picture.plugins once reserved these for v0.2; they shipped as their own stages, switched on by these keys.
REPLACED_PLUGINS = {
    "bgblur": "bokeh.enabled = true (with matte.enabled = true)",
    "skin": "skin.enabled = true",
}


def fit_chain(fit: str, w: int, h: int) -> str:
    """Filtergraph fragment from [in] to [out] that fills a w x h canvas."""
    if fit == "crop":
        return f"[in]scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1[out]"
    if fit == "blur":
        return (
            f"[in]split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=20:2,eq=brightness=-0.06[bg];"
            f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[out]"
        )
    return f"[in]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[out]"


@stage(
    "picture",
    reads=["picture", "render.width", "render.height", "camoverlay.enabled"],
    inputs=["work/ingest.json"],
    outputs=["work/picture.json"],
    tool="ffmpeg",
    mem_gb=0.5,
)
def picture(ctx: Ctx) -> None:
    """Plan the look: layout, fit, denoise, LUT and grade, applied by render in a single ffmpeg pass."""
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    P = ctx.profile.section("picture")
    for pl in P.get("plugins") or []:
        if pl in REPLACED_PLUGINS:
            raise StageFailed(
                f"picture.plugins '{pl}' is now its own stage",
                fix=f"remove it from picture.plugins and set {REPLACED_PLUGINS[pl]}",
            )
        raise StageFailed(f"unknown picture plugin '{pl}' (there are none)", fix="set picture.plugins = []")
    layout = P["layout"]
    if layout == "pip" and not ing.get("cam"):
        log("picture: layout pip but no camera file was found; using single")
        layout = "single"
    if layout == "pip" and ctx.p("camoverlay.enabled", False):
        log("picture: the camoverlay stage places the camera; layout pip becomes single")
        layout = "single"
    pre = []
    if P["denoise"] != "off":
        pre.append("hqdn3d=1.5:1.5:6:6" if P["denoise"] == "light" else "hqdn3d=3:3:8:8")
    if P["lut"]:
        lut = Path(P["lut"]).expanduser()
        if not lut.exists():
            raise StageFailed(f"LUT not found: {lut}")
        pre.append(f"lut3d=file='{lut}'")
    if P["eq"]:
        pre.append(f"eq={P['eq']}")
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    plan = {
        "layout": layout,
        "fit": P["fit"],
        "pre": pre,
        "width": W,
        "height": H,
        "pip": {
            "corner": P["pip_corner"],
            "size": P["pip_size"],
            "margin": P["pip_margin"],
            "offset": video_offset_s(ing, "cam"),
        }
        if layout == "pip"
        else None,
        "plugins_skipped": P.get("plugins") or [],
    }
    write_artifact(ctx.w("picture.json"), "picture", plan)
    log(f"picture: {layout}, fit {P['fit']}, filters {pre or 'none'}")
