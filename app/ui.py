"""Visual layer for the Streamlit app: styles, HTML fragments, and the PNG report."""

from __future__ import annotations

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

# Design tokens (keep in sync with .streamlit/config.toml and utils/segmentation.py)
GREEN = "#0F4A3C"  # sidebar, main action
LEAF = "#1F7A63"  # probability bars
MINT = "#C9F2DD"  # upload, on green
CANVAS = "#EFF4F0"
TRACK = "#DDE7E1"
INK = "#12322B"
SOFT = "#50695F"
MARK = "#FF7A50"  # tumor outline, selected view

LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumor",
    "notumor": "No tumor",
}
DISCLAIMER = "For academic and research use. Not a substitute for a clinical diagnosis."
STEP_NAMES = ["Classifying the scan", "Mapping model attention", "Outlining the tumor", "Writing the report"]


def label(cls: str) -> str:
    return LABELS.get(cls, cls.replace("_", " ").capitalize())


CSS = f"""
<style>
.stApp {{ font-variant-numeric: tabular-nums; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding: 0 !important; max-width: none; }}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-bottom: 1.5rem; }}
.bt-brand {{ font-size: 1.35rem; font-weight: 600; line-height: 1.15; margin-bottom: .6rem; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background: {MINT}; border: 0; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{ color: #0B3A2F !important; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{ background: #fff; border-color: #fff; }}
[class*="st-key-scan"] {{ border-radius: 10px; padding: 5px 7px; margin-bottom: -.6rem; }}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: #B4D6C7; opacity: 1; }}
[class*="st-key-scan_on"] {{ background: #1D6150; }}
[class*="st-key-scan"] [data-testid="stHorizontalBlock"] {{ gap: .5rem; flex-wrap: nowrap; }}
[class*="st-key-scan"] [data-testid="stColumn"] {{ min-width: 0; width: auto; flex: 1 1 0; }}
[class*="st-key-scan"] [data-testid="stColumn"]:first-child {{ flex: 0 0 40px; }}
[data-testid="stSpinner"] {{ padding: 1.5rem; }}
[class*="st-key-scan"] img {{ border-radius: 7px; }}
[class*="st-key-scan"] button {{ justify-content: flex-start; text-align: left; color: #E3F1EA; }}
[class*="st-key-scan"] button > div {{ justify-content: flex-start; }}

[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-findings) {{ gap: 0; margin-top: -1rem; }}
.st-key-stage {{ padding: 1.4rem 2rem 1.5rem; }}
.stApp:has([data-testid="stExpandSidebarButton"]) .st-key-stage {{ padding-top: 3.4rem; }}
[data-testid="stColumn"]:has(.st-key-findings) {{ background: #fff; min-height: 100vh; }}
.st-key-findings {{ padding: 2.1rem clamp(1rem, 2vw, 1.75rem) 1.5rem; container-type: inline-size; }}
.st-key-viewbar, .st-key-viewbar * {{ overflow: visible !important; }}

.st-key-views button {{ background: none !important; border: 0 !important; border-radius: 0 !important; padding: 6px 0 !important; margin-right: 1.4rem; color: {SOFT} !important; box-shadow: none !important; }}
.st-key-views button[aria-checked="true"], .st-key-views button[kind$="Active"] {{ color: {INK} !important; box-shadow: 0 3px 0 {MARK} !important; }}
.st-key-views button[aria-checked="true"] p, .st-key-views button[kind$="Active"] p {{ font-weight: 600; }}

.bt-film {{ width: min(100%, calc(100vh - 130px)); min-width: 280px; aspect-ratio: 1; margin: 0 auto; background: #000; border-radius: 14px; overflow: hidden; }}
.bt-film img {{ width: 100%; height: 100%; display: block; object-fit: contain; }}
.bt-blank {{ background: {TRACK}; display: flex; align-items: center; justify-content: center; padding: 2rem; color: {SOFT}; text-align: center; }}
.bt-blank b {{ display: block; color: {INK}; font-size: 1.35rem; font-weight: 600; margin-bottom: .3rem; }}
.bt-films {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; padding-top: 1rem; }}
.bt-films .bt-film {{ width: 100%; min-width: 0; border-radius: 10px; }}
.bt-films p {{ margin: 10px 0 0; color: {SOFT}; line-height: 1.4; }}
.bt-films p b {{ color: {INK}; font-weight: 600; }}

.bt-steps {{ list-style: none; margin: 0; padding: 0; text-align: left; font-size: 1.1rem; }}
.bt-steps li {{ display: flex; align-items: center; gap: 12px; margin: 0 0 12px; }}
.bt-steps span {{ width: 28px; height: 28px; border-radius: 50%; background: #fff; display: grid; place-items: center; font-size: .9rem; }}
.bt-steps .now {{ color: {INK}; font-weight: 600; }} .bt-steps .now span {{ box-shadow: 0 0 0 3px {MARK}; }}
.bt-steps .ok {{ color: {INK}; }} .bt-steps .ok span {{ background: {LEAF}; color: #fff; }}

.bt-h {{ font-size: 2.6rem; line-height: 1.03; font-weight: 600; letter-spacing: -.025em; color: {INK}; margin-bottom: .6rem; overflow-wrap: anywhere; }}
.bt-sub {{ color: {SOFT}; font-size: 1rem; line-height: 1.45; overflow-wrap: anywhere; }}
.bt-demo {{ display: inline-block; background: #FFE3D9; color: #7A2A10; border-radius: 6px; padding: 3px 9px; font-size: .88rem; margin-bottom: 1rem; }}
.bt-probs {{ margin: 1.7rem 0; }}
.bt-pr {{ display: grid; grid-template-columns: 7.6rem 1fr 3.6rem; gap: 8px; white-space: nowrap; align-items: center; padding: 4px 0; }}
.bt-pr i {{ height: 8px; border-radius: 4px; background: {TRACK}; overflow: hidden; }}
.bt-pr b {{ display: block; height: 100%; border-radius: 4px; background: {LEAF}; }}
.bt-pr span:last-child {{ text-align: right; }} .bt-pr.top {{ font-weight: 600; }}
.bt-meas {{ display: flex; gap: 2.2rem; }}
.bt-meas b {{ display: block; font-size: 1.65rem; line-height: 1.2; font-weight: 600; }} .bt-meas span {{ color: {SOFT}; }}
@container (max-width: 270px) {{
  .bt-h {{ font-size: 2rem; }}
  .bt-pr {{ grid-template-columns: 1fr auto; row-gap: 2px; padding: 6px 0; }}
  .bt-pr i {{ grid-row: 2; grid-column: 1 / -1; }}
  .bt-meas {{ gap: 1.2rem; }}
}}
.bt-note {{ color: {SOFT}; font-size: .92rem; line-height: 1.45; margin-top: .8rem; }}
.bt-info {{ margin: 1.4rem 0 .6rem; font-size: .92rem; }}
.bt-info summary {{ cursor: pointer; font-weight: 600; }}
.bt-info div {{ display: flex; justify-content: space-between; gap: 1rem; padding: 5px 0; color: {SOFT}; }}
.bt-info div span:last-child {{ color: {INK}; text-align: right; overflow-wrap: anywhere; }}
</style>
"""


def img_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


def film(img: Image.Image, alt: str) -> str:
    return f'<div class="bt-film"><img src="{img_uri(img)}" alt="{html.escape(alt)}"></div>'


def compare(input_img: Image.Image, gradcam_img: Image.Image, seg_img: Image.Image, seg_note: str) -> str:
    items = [
        (input_img, "Scan", "As analyzed"),
        (gradcam_img, "Grad-CAM", "Areas that influenced the class"),
        (seg_img, "Tumor outline", seg_note),
    ]
    return '<div class="bt-films">' + "".join(
        f"<div>{film(im, t)}<p><b>{t}</b><br>{html.escape(n)}</p></div>" for im, t, n in items
    ) + "</div>"


def empty_stage() -> str:
    return (
        '<div class="bt-film bt-blank"><div><b>Add an MRI scan to begin</b>'
        "Upload a brain MRI image, or open a sample scan from the sidebar.</div></div>"
    )


def steps(active: int) -> str:
    items = "".join(
        f'<li class="{"ok" if i < active else "now" if i == active else ""}"><span>{"✓" if i < active else i + 1}</span>{name}</li>'
        for i, name in enumerate(STEP_NAMES)
    )
    return f'<div class="bt-film bt-blank"><ol class="bt-steps">{items}</ol></div>'


def message(title: str, text: str, demo: bool) -> str:
    return f'{demo_tag(demo)}<div class="bt-h">{html.escape(title)}</div><div class="bt-sub">{html.escape(text)}</div>'


def demo_tag(demo: bool) -> str:
    return '<div class="bt-demo">Demo data: these are stored results</div>' if demo else ""


def ranked(r: dict, class_names: list[str]) -> list[tuple[str, float]]:
    return sorted(zip(class_names, r["preds"]), key=lambda kv: kv[1], reverse=True)


def headline(cls: str) -> str:
    return "No tumor found" if cls == "notumor" else f"{label(cls)} found"


def findings(r: dict, class_names: list[str], arch: str, clahe: bool, seg_threshold: float | None, demo: bool) -> str:
    probs = ranked(r, class_names)
    top, p = probs[0]
    plane = f'{r["plane"]} view, ' if r.get("plane") else ""
    rows = "".join(
        f'<div class="bt-pr{" top" if i == 0 else ""}"><span>{label(c)}</span><i><b style="width:{max(v * 100, 0.8):.1f}%"></b></i><span>{v * 100:.1f}%</span></div>'
        for i, (c, v) in enumerate(probs)
    )
    if r.get("area") is None:
        loc = '<div class="bt-note">{}</div>'.format(
            "The tumor outline step runs only when a tumor is found." if top == "notumor" else "The tumor couldn't be located in this scan."
        )
    else:
        n = r["regions"]
        loc = (
            f'<div class="bt-meas"><div><b>{r["area"]:.2f}%</b><span>Tumor area</span></div>'
            f'<div><b>{n}</b><span>{"Region" if n == 1 else "Regions"} found</span></div></div>'
        )
        if r["seg_source"] != "unet":
            loc += '<div class="bt-note">Approximate area from Grad-CAM. Add the U-Net model for an exact outline.</div>'
    seg = f"U-Net, threshold {seg_threshold:.2f}" if r["seg_source"] == "unet" else "Grad-CAM region"
    info = [("Classifier", f"{arch}, 98.0% test accuracy"), ("Attention layer", r.get("layer") or "None"), ("Tumor outline", seg),
            ("Contrast", "Enhanced (CLAHE)" if clahe else "Original")]
    details = "".join(f"<div><span>{k}</span><span>{html.escape(v)}</span></div>" for k, v in info)
    return (
        f'{demo_tag(demo)}<div class="bt-h">{headline(top)}</div><div class="bt-sub">{plane}{p * 100:.1f}% confidence</div>'
        f'<div class="bt-probs">{rows}</div>{loc}'
        f'<details class="bt-info"><summary>Analysis details</summary>{details}</details>'
    )


def report_png(input_img: Image.Image, gradcam_img: Image.Image, seg_img: Image.Image, seg_note: str,
               r: dict, class_names: list[str], arch: str, scan_name: str, demo: bool = False) -> bytes:
    """Render the downloadable report in the app's visual language."""
    probs = ranked(r, class_names)
    top, p = probs[0]
    fig = plt.figure(figsize=(12, 7.6), facecolor="#FFFFFF")
    fig.add_artist(Rectangle((0, 0.905), 1, 0.095, facecolor=GREEN, transform=fig.transFigure))
    fig.text(0.04, 0.952, "Brain MRI analysis", color="#FFFFFF", fontsize=15, fontweight="bold", va="center")
    name = scan_name if len(scan_name) <= 60 else scan_name[:57] + "..."
    fig.text(0.96, 0.952, name + ("  (demo data)" if demo else ""), color=MINT, fontsize=10.5, ha="right", va="center")

    fig.text(0.04, 0.795, headline(top), color=INK, fontsize=27, fontweight="bold")
    fig.text(0.04, 0.745, f"{p * 100:.1f}% confidence, {arch} classifier", color=SOFT, fontsize=11.5)
    if r.get("area") is not None:
        n = r["regions"]
        fig.text(0.04, 0.70, f"Tumor area {r['area']:.2f}%, {n} region{'' if n == 1 else 's'} found", color=INK, fontsize=11.5)

    for i, (c, v) in enumerate(probs):
        y, weight = 0.83 - i * 0.042, "bold" if i == 0 else "normal"
        fig.text(0.58, y, label(c), color=INK, fontsize=10.5, fontweight=weight, va="center")
        fig.add_artist(Rectangle((0.71, y - 0.007), 0.17, 0.014, facecolor=TRACK, transform=fig.transFigure))
        fig.add_artist(Rectangle((0.71, y - 0.007), 0.17 * max(v, 0.006), 0.014, facecolor=LEAF, transform=fig.transFigure))
        fig.text(0.96, y, f"{v * 100:.1f}%", color=INK, fontsize=10.5, fontweight=weight, ha="right", va="center")

    panels = [("Scan", "As analyzed", input_img), ("Grad-CAM", "Areas that influenced the class", gradcam_img), ("Tumor outline", seg_note, seg_img)]
    for i, (title, note, im) in enumerate(panels):
        x = 0.04 + i * 0.315
        ax = fig.add_axes([x, 0.165, 0.29, 0.29 * 12 / 7.6])
        ax.imshow(im.convert("RGB"))
        ax.axis("off")
        fig.text(x, 0.13, title, color=INK, fontsize=11, fontweight="bold")
        fig.text(x, 0.102, note, color=SOFT, fontsize=9.5)
    fig.text(0.04, 0.035, DISCLAIMER, color=SOFT, fontsize=9.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor="#FFFFFF")
    plt.close(fig)
    return buf.getvalue()
