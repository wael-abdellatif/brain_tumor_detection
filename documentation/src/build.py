"""Build documentation/Brain_Tumor_MRI_Documentation.pdf from content.html (headless Chrome).

Two passes: the first finds the page of every heading, the second fills in the contents page.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess

import pypdfium2 as pdfium

SRC = pathlib.Path(__file__).resolve().parent
PDF = SRC.parent / "Brain_Tumor_MRI_Documentation.pdf"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
SEG = json.loads((SRC / "seg.json").read_text(encoding="utf-8"))
INK, MUTED, LINE, DATA = "#12322B", "#50695F", "#CFDCD5", "#1F7A63"


def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" class="chart">{body}</svg>'


def text(x, y, s, anchor="start", fill=INK, size=11, weight=400):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{weight}">{s}</text>'


def hbars(rows, vmax, label, left=110, w=640):
    """Horizontal bars, one measure, value at the end of each bar."""
    span, out = w - left - 130, ""
    for i, (name, v, shown) in enumerate(rows):
        y, bw = 8 + i * 30, span * v / vmax
        out += text(left - 10, y + 13, name, "end")
        out += f'<path d="M{left},{y}h{bw-4:.1f}q4,0 4,4v10q0,4 -4,4h-{bw-4:.1f}z" fill="{DATA}"/>' + text(left + bw + 8, y + 13, shown)
    h = 8 + len(rows) * 30
    return svg(w, h, f'<line x1="{left}" y1="2" x2="{left}" y2="{h-4}" stroke="{LINE}"/>' + out, label)


def dice_histogram():
    bins, w, h, x0, base = SEG["bins"], 640, 210, 50, 160
    top, bw, out = 220, 56, ""
    for t in (0, 100, 200):
        y = base - 140 * t / top
        out += f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+10*bw}" y2="{y:.1f}" stroke="{LINE}"/>' + text(x0 - 8, y + 4, t, "end", MUTED, 10)
    for i, n in enumerate(bins):
        bh, x = 140 * n / top, x0 + i * bw + 1
        r = min(4, bh)
        out += f'<path d="M{x},{base}v-{bh-r:.1f}q0,-{r} {r},-{r}h{bw-2-2*r}q{r},0 {r},{r}v{bh-r:.1f}z" fill="{DATA}"/>'
        if i in (0, 8, 9):
            out += text(x + bw / 2 - 1, base - bh - 6, n, "middle", INK, 11, 600)
    for i in range(0, 11, 2):
        out += text(x0 + i * bw, base + 16, f"{i/10:.1f}", "middle", MUTED, 10)
    out += text(x0 + 5 * bw, base + 36, "Dice score of each scan", "middle", MUTED, 11) + text(x0, 10, "Scans", "start", MUTED, 10)
    return svg(w, h, out, "Histogram of Dice scores for 542 test scans; most scans score above 0.8 and 55 score below 0.1")


def box(x, y, w, h, l1, l2="", hot=False):
    cx = x + w / 2
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{"#FFEBE4" if hot else "#EAF1ED"}" stroke="{"#E0592E" if hot else "#93AEA2"}"/>'
    return s + text(cx, y + (h / 2 + 4 if not l2 else h / 2 - 3), l1, "middle", INK, 11, 600) + (text(cx, y + h / 2 + 12, l2, "middle", MUTED, 9.5) if l2 else "")


ARROW = '<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L8,4L0,8z" fill="#50695F"/></marker></defs>'


def arrow(d, dash=""):
    return f'<path d="{d}" fill="none" stroke="#50695F" stroke-width="1.2" {f"stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""} marker-end="url(#a)"/>'


def pipeline():
    b = ARROW + box(0, 70, 92, 44, "MRI scan", "JPG, PNG, WEBP") + box(120, 70, 116, 44, "ResNet50", "224 x 224 RGB")
    b += box(268, 14, 122, 44, "Grad-CAM", "attention heatmap") + box(268, 70, 122, 44, "Class", "and confidence")
    b += box(268, 136, 122, 44, "U-Net", "160 x 160 gray", True) + box(420, 136, 104, 44, "Outline", "area, regions", True) + box(556, 70, 84, 44, "Report", "PNG file")
    b += arrow("M92,92H118") + arrow("M236,92H266") + arrow("M236,92H252V36H266") + arrow("M329,114V134") + arrow("M390,158H418")
    b += arrow("M390,92H554") + arrow("M390,36H598V68") + arrow("M524,158H598V116") + text(338, 128, "only if a tumor is found", "start", MUTED, 9.5)
    return svg(640, 184, b, "Pipeline: the scan goes to ResNet50, which gives a class and a Grad-CAM heatmap; if a tumor is found the U-Net outlines it; everything goes into the report")


def unet():
    b, f, s = ARROW, [32, 64, 128, 256], [160, 80, 40, 20]
    for i in range(4):
        y, xe, xd = 8 + i * 50, 10 + i * 62, 542 - i * 62
        b += box(xe, y, 88, 34, f"{f[i]} filters", f"{s[i]} x {s[i]}") + box(xd, y, 88, 34, f"{f[i]} filters", f"{s[i]} x {s[i]}", True)
        b += arrow(f"M{xe+88},{y+17}H{xd-2}", "4 3")
        if i < 3:
            b += arrow(f"M{xe+75},{y+34}V{y+48}") + arrow(f"M{xd+13},{y+50}V{y+36}")
    b += box(270, 208, 100, 34, "512 filters", "10 x 10")
    b += arrow("M250,192V225H268") + arrow("M370,225H390V194")
    b += text(320, 20, "skip connections", "middle", MUTED, 9.5) + text(10, 236, "Encoder: shrink and learn what", "start", MUTED, 10) + text(630, 236, "Decoder: grow and recover where", "end", MUTED, 10)
    return svg(640, 246, b, "U-Net with four encoder levels, a 512-filter bottleneck, and four decoder levels joined by skip connections")


C = SEG["cls"]
FIG = {
    "PIPELINE": pipeline(), "UNET": unet(), "DICE_HIST": dice_histogram(),
    "TRAIN_BARS": hbars([("Glioma", 3018, "3,018  (31.3%)"), ("Pituitary", 2504, "2,504  (25.9%)"), ("Meningioma", 2183, "2,183  (22.6%)"), ("No tumor", 1945, "1,945  (20.2%)")], 3018, "Training images per class"),
    "DICE_BARS": hbars([(k.capitalize(), C[k]["mean"], f'{C[k]["mean"]*100:.1f}%') for k in ("pituitary", "meningioma", "glioma")], 1, "Mean Dice per tumor type"),
}


def render(html: str) -> None:
    tmp = SRC / "_full.html"
    tmp.write_text(html, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline",
                    "--virtual-time-budget=10000", f"--print-to-pdf={PDF}", tmp.as_uri()], check=True, capture_output=True, timeout=90)
    tmp.unlink()


def main() -> None:
    html = (SRC / "content.html").read_text(encoding="utf-8")
    for k, v in FIG.items():
        html = html.replace(f"[[{k}]]", v)
    heads = [(m[1], m[2]) for m in re.finditer(r'<h1 id="([^"]+)">(.*?)</h1>', html)]
    toc = lambda pages: "".join(f'<a href="#{i}"><span>{t}</span><span class="dots"></span><span>{pages.get(t, "")}</span></a>' for i, t in heads)
    render(html.replace("[[TOC]]", toc({t: "00" for _, t in heads})))
    doc = pdfium.PdfDocument(PDF)
    pages = {b.get_title(): b.get_dest().get_index() + 1 for b in doc.get_toc()}
    doc.close()
    assert all(t in pages for _, t in heads), [t for _, t in heads if t not in pages]
    render(html.replace("[[TOC]]", toc(pages)))
    print("built", PDF.name, "pages", len(pdfium.PdfDocument(PDF)))


if __name__ == "__main__":
    main()
