"""Visual layer for the Streamlit app: styles, HTML fragments, and the PNG report."""

from __future__ import annotations

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

# Design tokens (keep in sync with .streamlit/config.toml and design/mockup.html)
INK = "#0D1319"
BG = "#121A22"
PANEL = "#18212B"
RAISED = "#1F2A36"
LINE = "#283544"
TEXT = "#E4EAF0"
MUTED = "#8C9AAA"
AMBER = "#F0B44C"
OK = "#6CC59A"

LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumor",
    "notumor": "No tumor",
}


def label(cls: str) -> str:
    return LABELS.get(cls, cls.replace("_", " ").capitalize())


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500&display=swap');

html, body, .stApp, [class*="css"], .stMarkdown, button, input, label {{
  font-family: 'Instrument Sans', system-ui, sans-serif !important;
  font-variant-numeric: tabular-nums;
}}
.stApp {{ background: {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding: 1.2rem 1.6rem 2rem !important; max-width: 1600px; }}
section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: transparent !important; border: 1px dashed #3A4A5C !important; border-radius: 10px !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background: {RAISED} !important; color: {TEXT} !important; border: 1px solid {LINE} !important; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; font-weight: 500; }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{ color: #2B1E05; }}
hr {{ border-color: {LINE} !important; }}
section[data-testid="stSidebar"] .stButton > button {{ justify-content: flex-start; text-align: left; }}
section[data-testid="stSidebar"] .stButton > button > div {{ justify-content: flex-start; }}

.bt-top {{ display:flex; align-items:center; gap:14px; padding: 0 0 14px; margin-bottom: 14px; border-bottom: 1px solid {LINE}; }}
.bt-mark {{ font-weight:600; font-size:16px; letter-spacing:-.01em; color:{TEXT}; display:flex; align-items:center; gap:10px; }}
.bt-mark svg {{ color:{AMBER}; }}
.bt-crumb {{ color:{MUTED}; font-size:13px; }}
.bt-crumb b {{ color:{TEXT}; font-weight:500; }}
.bt-sp {{ flex:1; }}
.bt-pill {{ font-size:12px; padding:3px 10px; border-radius:99px; border:1px solid #5A4A2A; color:{AMBER}; }}

.bt-side-h {{ font-size:12px; font-weight:500; color:{MUTED}; margin: 6px 0 8px; }}
.bt-side-brand {{ font-weight:600; font-size:15px; color:{TEXT}; margin-bottom: 4px; }}

.bt-well {{ background:{INK}; border:1px solid {LINE}; border-radius:10px; padding:22px; display:flex; justify-content:center; align-items:center; min-height: 560px; position:relative; }}
.bt-frame {{ position:relative; width:min(100%, 600px); aspect-ratio:1; }}
.bt-frame img {{ width:100%; height:100%; object-fit:contain; border-radius:4px; display:block; }}
.bt-corner {{ position:absolute; font-size:11px; color:#6F7D8C; line-height:1.4; }}
.bt-tl {{ left:10px; top:8px; }}
.bt-br {{ right:10px; bottom:8px; text-align:right; }}
.bt-compare {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:14px; width:100%; }}
.bt-compare figure {{ margin:0; }}
.bt-compare img {{ width:100%; aspect-ratio:1; object-fit:cover; border-radius:4px; display:block; }}
.bt-compare figcaption {{ font-size:12px; color:{MUTED}; margin-top:8px; }}
.bt-compare figcaption b {{ color:{TEXT}; font-weight:500; }}
.bt-empty {{ text-align:center; color:{MUTED}; max-width: 360px; }}
.bt-empty h3 {{ color:{TEXT}; font-size:18px; font-weight:500; margin:10px 0 6px; font-family:'Instrument Sans',sans-serif; }}

.bt-steps {{ list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:12px; }}
.bt-steps li {{ display:flex; align-items:center; gap:12px; color:{MUTED}; font-size:14px; }}
.bt-steps .k {{ width:24px; height:24px; border-radius:50%; border:1px solid {LINE}; display:grid; place-items:center; font-size:12px; }}
.bt-steps li.now {{ color:{TEXT}; }} .bt-steps li.now .k {{ border-color:{AMBER}; color:{AMBER}; }}
.bt-steps li.ok {{ color:{TEXT}; }} .bt-steps li.ok .k {{ background:{AMBER}; border-color:{AMBER}; color:#2B1E05; }}

.bt-panel {{ background:{PANEL}; border:1px solid {LINE}; border-radius:10px; overflow:hidden; }}
.bt-block {{ padding:18px 20px; border-bottom:1px solid {LINE}; }}
.bt-block:last-child {{ border-bottom:0; }}
.bt-h {{ font-size:12px !important; font-weight:500; color:{MUTED}; margin:0 0 12px !important; }}
.bt-finding {{ font-family:'Source Serif 4', Georgia, serif !important; font-size:26px !important; line-height:1.28 !important; color:{TEXT}; margin:0 !important; }}
.bt-finding .cls {{ color: var(--hit); }}
.bt-finding.muted {{ color:{MUTED}; font-size:22px !important; }}
.bt-conf {{ display:flex; align-items:center; gap:10px; margin-top:14px; font-size:13px; color:{MUTED}; }}
.bt-meter {{ flex:1; height:4px; background:{RAISED}; border-radius:2px; overflow:hidden; }}
.bt-meter i {{ display:block; height:100%; background: var(--hit); }}
.bt-probs {{ display:grid; grid-template-columns:110px 1fr 48px; gap:9px 10px; align-items:center; font-size:13px; color:{MUTED}; }}
.bt-probs .top {{ color:{TEXT}; }}
.bt-bar {{ height:6px; background:{RAISED}; border-radius:3px; overflow:hidden; }}
.bt-bar i {{ display:block; height:100%; background:#4A5A6C; }}
.bt-bar.top i {{ background: var(--hit); }}
.bt-probs .v {{ text-align:right; }}
.bt-stats {{ display:grid; grid-template-columns:1fr 1fr; gap:1px; background:{LINE}; border:1px solid {LINE}; border-radius:8px; overflow:hidden; }}
.bt-stats div {{ background:{PANEL}; padding:12px; }}
.bt-stats small {{ display:block; font-size:12px; color:{MUTED}; }}
.bt-stats b {{ font-size:20px; font-weight:500; color:{TEXT}; }}
.bt-note {{ font-size:12px !important; color:{MUTED}; margin:12px 0 0 !important; }}
.bt-meta {{ display:grid; grid-template-columns:auto 1fr; gap:6px 14px; font-size:12px; color:{MUTED}; }}
.bt-meta span:nth-child(2n) {{ color:{TEXT}; text-align:right; }}
.bt-disc {{ font-size:12px; color:{MUTED}; margin-top:12px; }}
</style>
"""

BRAIN_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15.5 13a3.5 3.5 0 0 0 -3.5 3.5v1a3.5 3.5 0 0 0 7 0v-1.8"/>'
    '<path d="M8.5 13a3.5 3.5 0 0 1 3.5 3.5v1a3.5 3.5 0 0 1 -7 0v-1.8"/><path d="M17.5 16a3.5 3.5 0 0 0 0 -7h-.5"/>'
    '<path d="M19 9.3v-2.8a3.5 3.5 0 0 0 -7 0"/><path d="M6.5 16a3.5 3.5 0 0 1 0 -7h.5"/><path d="M5 9.3v-2.8a3.5 3.5 0 0 1 7 0v10"/></svg>'
)


def img_uri(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=90)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def top_bar(scan_name: str | None, demo: bool) -> str:
    crumb = f'<span class="bt-crumb">Scans / <b>{html.escape(scan_name)}</b></span>' if scan_name else ""
    pill = (
        '<span class="bt-pill" title="Model files not found in models/. Results are sample data.">Demo data</span>'
        if demo
        else ""
    )
    return (
        f'<div class="bt-top"><span class="bt-mark">{BRAIN_SVG}Brain MRI analysis</span>{crumb}'
        f'<span class="bt-sp"></span>{pill}</div>'
    )


def viewer(img: Image.Image, scan_name: str, plane: str | None, size: tuple[int, int]) -> str:
    corner = html.escape(scan_name) + (f"<br>{html.escape(plane)}" if plane else "")
    return (
        f'<div class="bt-well"><div class="bt-frame"><img src="{img_uri(img)}" alt="MRI scan view">'
        f'<div class="bt-corner bt-tl">{corner}</div>'
        f'<div class="bt-corner bt-br">{size[0]} × {size[1]} px</div></div></div>'
    )


def compare(input_img: Image.Image, gradcam_img: Image.Image | None, seg_img: Image.Image | None, seg_caption: str) -> str:
    def fig(n: int, im: Image.Image | None, cap: str) -> str:
        src = img_uri(im if im is not None else input_img)
        return f'<figure><img src="{src}" alt=""><figcaption><b>Fig. {n}</b> {cap}</figcaption></figure>'

    return (
        '<div class="bt-well"><div class="bt-compare">'
        + fig(1, input_img, "Input scan")
        + fig(2, gradcam_img, "Grad-CAM: where the classifier looked")
        + fig(3, seg_img, html.escape(seg_caption))
        + "</div></div>"
    )


def empty_viewer() -> str:
    return (
        '<div class="bt-well"><div class="bt-empty">'
        '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#8C9AAA" stroke-width="1.5" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true"><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2 -2v-2"/><path d="M7 9l5 -5l5 5"/><path d="M12 4l0 12"/></svg>'
        "<h3>Add an MRI scan to begin</h3>"
        "Upload a T1-weighted brain MRI from the sidebar, or open one of the sample scans."
        "</div></div>"
    )


STEP_NAMES = ["Classifying the scan", "Mapping model attention", "Outlining the tumor", "Writing the report"]


def steps(active: int) -> str:
    items = []
    for i, name in enumerate(STEP_NAMES):
        cls = "ok" if i < active else ("now" if i == active else "")
        mark = "✓" if i < active else str(i + 1)
        items.append(f'<li class="{cls}"><span class="k">{mark}</span>{name}</li>')
    return f'<div class="bt-well"><ol class="bt-steps">{"".join(items)}</ol></div>'


def findings_panel(r: dict, class_names: list[str], arch: str, clahe: bool, seg_threshold: float | None) -> str:
    probs = sorted(zip(class_names, r["preds"]), key=lambda kv: kv[1], reverse=True)
    top, p = probs[0]
    tumor = top != "notumor"
    hit = AMBER if tumor else OK
    plane = r.get("plane")
    if tumor:
        sentence = f'<span class="cls">{label(top)}</span> detected' + (f", {plane.lower()} view." if plane else ".")
    else:
        sentence = '<span class="cls">No tumor</span> found in this scan.'

    rows = "".join(
        f'<span class="{"top" if i == 0 else ""}">{label(c)}</span>'
        f'<span class="bt-bar {"top" if i == 0 else ""}"><i style="width:{max(v * 100, 0.6):.1f}%"></i></span>'
        f'<span class="v">{v * 100:.1f}%</span>'
        for i, (c, v) in enumerate(probs)
    )

    if not tumor:
        loc = '<div class="bt-stats"><div><small>Tumor area</small><b>—</b></div><div><small>Regions found</small><b>—</b></div></div>'
        loc_note = "Segmentation runs only when a tumor is detected."
    elif r.get("area") is None:
        loc = '<div class="bt-stats"><div><small>Tumor area</small><b>—</b></div><div><small>Regions found</small><b>—</b></div></div>'
        loc_note = "Localization could not be generated for this scan."
    else:
        loc = (
            f'<div class="bt-stats"><div><small>Tumor area</small><b>{r["area"]:.2f}%</b></div>'
            f'<div><small>Regions found</small><b>{r["regions"]}</b></div></div>'
        )
        if r["seg_source"] == "unet":
            loc_note = f"Outline drawn by the U-Net segmentation model at a {seg_threshold:.2f} mask threshold."
        else:
            loc_note = "Approximate region taken from Grad-CAM attention. Add the U-Net model for a pixel-level outline."

    seg_meta = "U-Net, 160 × 160" if r["seg_source"] == "unet" else "Grad-CAM region"
    layer = html.escape(r.get("layer") or "—")
    return f"""
<div class="bt-panel" style="--hit:{hit}">
  <div class="bt-block"><p class="bt-h">Finding</p><p class="bt-finding">{sentence}</p>
    <div class="bt-conf"><div class="bt-meter"><i style="width:{p * 100:.1f}%"></i></div><span>{p * 100:.1f}% confidence</span></div></div>
  <div class="bt-block"><p class="bt-h">Probability by class</p><div class="bt-probs">{rows}</div></div>
  <div class="bt-block"><p class="bt-h">Tumor localization</p>{loc}<p class="bt-note">{loc_note}</p></div>
  <div class="bt-block"><p class="bt-h">Analysis details</p><div class="bt-meta">
    <span>Classifier</span><span>{html.escape(arch)} · 98.0% test accuracy</span>
    <span>Attention layer</span><span>{layer}</span>
    <span>Segmentation</span><span>{seg_meta}</span>
    <span>Contrast</span><span>{"CLAHE enhanced" if clahe else "Original"}</span></div></div>
</div>"""


def ready_panel(scan_name: str) -> str:
    return f"""
<div class="bt-panel"><div class="bt-block"><p class="bt-h">Finding</p>
<p class="bt-finding muted">{html.escape(scan_name)} is ready to analyze.</p>
<p class="bt-note">Analyze runs classification, Grad-CAM attention, and tumor segmentation in one pass, then prepares a report.</p>
</div></div>"""


DISCLAIMER = "For academic and research use. Not a substitute for a clinical diagnosis."


def report_png(
    input_img: Image.Image,
    gradcam_img: Image.Image | None,
    seg_img: Image.Image | None,
    seg_caption: str,
    r: dict,
    class_names: list[str],
    arch: str,
    scan_name: str,
) -> bytes:
    """Render a downloadable report in the app's visual language."""
    probs = sorted(zip(class_names, r["preds"]), key=lambda kv: kv[1], reverse=True)
    top, p = probs[0]
    tumor = top != "notumor"
    hit = AMBER if tumor else OK

    fig = plt.figure(figsize=(12, 7.4), facecolor=BG)
    fig.text(0.04, 0.94, "Brain MRI analysis", color=TEXT, fontsize=15, fontweight="bold")
    fig.text(0.96, 0.94, scan_name, color=MUTED, fontsize=10, ha="right")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.915, 0.915], color=LINE, lw=1))

    finding = f"{label(top)} detected." if tumor else "No tumor found in this scan."
    fig.text(0.04, 0.84, finding, color=hit, fontsize=22, family="serif")
    fig.text(0.04, 0.795, f"{p * 100:.1f}% confidence  ·  {arch} classifier", color=MUTED, fontsize=10)

    y = 0.84
    for i, (c, v) in enumerate(probs):
        fig.text(0.62, y, label(c), color=TEXT if i == 0 else MUTED, fontsize=10)
        ax = fig.add_axes([0.75, y - 0.004, 0.16, 0.014])
        ax.barh([0], [1], color=RAISED, height=1)
        ax.barh([0], [max(v, 0.006)], color=hit if i == 0 else "#4A5A6C", height=1)
        ax.set_xlim(0, 1)
        ax.axis("off")
        fig.text(0.96, y, f"{v * 100:.1f}%", color=MUTED, fontsize=10, ha="right")
        y -= 0.035

    panels = [
        ("Fig. 1  Input scan", input_img),
        ("Fig. 2  Grad-CAM attention", gradcam_img or input_img),
        (f"Fig. 3  {seg_caption}", seg_img or input_img),
    ]
    for i, (cap, im) in enumerate(panels):
        ax = fig.add_axes([0.04 + i * 0.315, 0.13, 0.29, 0.5])
        ax.imshow(im.convert("RGB"))
        ax.axis("off")
        fig.text(0.04 + i * 0.315, 0.095, cap, color=MUTED, fontsize=10)

    if tumor and r.get("area") is not None:
        fig.text(0.04, 0.05, f"Tumor area {r['area']:.2f}%  ·  {r['regions']} region(s) found", color=TEXT, fontsize=10)
    fig.text(0.96, 0.05, DISCLAIMER, color=MUTED, fontsize=8.5, ha="right")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
