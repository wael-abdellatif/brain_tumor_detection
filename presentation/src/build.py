"""Build the presenter guides: presentation/src/*.html fragments -> presentation/*.pdf (via headless Chrome)."""

from __future__ import annotations

import pathlib
import subprocess
import sys

SRC = pathlib.Path(__file__).resolve().parent
OUT = SRC.parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

# Presenter of part 1 and 6 (opening, EDA, live demo, closing).
LEAD_NAME_AR = "يوسف محمد"
LEAD_NAME_EN = "Yousef_Mohamed"

# (source slug, PDF name, part label, title, presenter)
GUIDES = [
    ("01_eda_and_streamlit", f"01_{LEAD_NAME_EN}_EDA_and_Streamlit", "الجزء 1 و6", "استكشاف الداتا (EDA) + ديمو Streamlit", f"الشرح: {LEAD_NAME_AR}"),
    ("02_preprocessing", "02_Marwan_Preprocessing", "الجزء 2", "تجهيز الداتا (Preprocessing)", "الشرح: مروان"),
    ("03_resnet50_training", "03_Wael_ResNet50_Training", "الجزء 3", "تدريب ResNet50", "الشرح: وائل"),
    ("04_unet_segmentation", "04_Yousef_Salam_UNet_Segmentation", "الجزء 4", "تحديد مكان الورم (U-Net Segmentation)", "الشرح: يوسف سلام"),
    ("05_evaluation_gradcam", "05_Akram_Evaluation_GradCAM", "الجزء 5", "التقييم و Grad-CAM", "الشرح: أكرم"),
]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
@page { size: A4; margin: 16mm 16mm 18mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'IBM Plex Sans Arabic', sans-serif; font-size: 11pt; line-height: 1.75; color: #12322B; margin: 0; }
.cover { border-bottom: 3px solid #FF7A50; padding-bottom: 10px; margin-bottom: 18px; }
.cover .kicker { color: #17694F; font-weight: 600; font-size: 10.5pt; }
.cover h1 { font-size: 22pt; margin: 2px 0 4px; line-height: 1.3; }
.cover .who { color: #4A5868; font-size: 11pt; }
.cover .proj { color: #4A5868; font-size: 9.5pt; margin-top: 2px; }
h2 { font-size: 14pt; margin: 22px 0 8px; padding-bottom: 4px; border-bottom: 1px solid #D9DEE4; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14px 0 4px; break-after: avoid; }
p { margin: 0 0 8px; }
ul, ol { margin: 0 0 8px; padding-inline-start: 22px; }
li { margin-bottom: 3px; }
code, .en { font-family: 'IBM Plex Mono', monospace; font-size: 9.5pt; direction: ltr; unicode-bidi: isolate; background: #F3F5F7; padding: 0 4px; border-radius: 3px; }
table { width: 100%; border-collapse: collapse; margin: 6px 0 12px; font-size: 10pt; break-inside: avoid; }
th, td { border: 1px solid #D9DEE4; padding: 5px 8px; text-align: right; vertical-align: top; }
th { background: #EAF1ED; font-weight: 600; }
td.num { direction: ltr; text-align: left; white-space: nowrap; font-family: 'IBM Plex Mono', monospace; font-size: 9.5pt; }
.script { background: #EFF4F0; border-inline-start: 4px solid #FF7A50; padding: 10px 14px; margin: 8px 0 12px; break-inside: avoid; }
.script p:last-child { margin-bottom: 0; }
.handoff { background: #EEF3F7; border-inline-start: 4px solid #4A6A88; padding: 8px 14px; margin: 8px 0 12px; break-inside: avoid; }
.qa { border: 1px solid #D9DEE4; border-radius: 6px; padding: 8px 12px; margin: 0 0 8px; break-inside: avoid; }
.qa .q { font-weight: 600; margin-bottom: 3px; }
.qa .q::before { content: "س: "; color: #17694F; }
.qa .a::before { content: "ج: "; color: #4A6A88; font-weight: 600; }
.warn { background: #FCEFEA; border-inline-start: 4px solid #C4561F; padding: 8px 14px; margin: 8px 0 12px; break-inside: avoid; }
.note { color: #4A5868; font-size: 9.5pt; }
.flow { direction: ltr; text-align: center; font-family: 'IBM Plex Mono', monospace; font-size: 9.5pt; background: #F3F5F7; border-radius: 6px; padding: 8px; margin: 6px 0 12px; }
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>{title}</title><style>{css}</style></head>
<body>
<div class="cover">
  <div class="kicker">{part}</div>
  <h1>{title}</h1>
  <div class="who">{who}</div>
  <div class="proj">مشروع Brain Tumor MRI: التصنيف و Grad-CAM و U-Net Segmentation</div>
</div>
{body}
</body></html>"""


def main() -> None:
    only = set(sys.argv[1:])
    for slug, pdf_name, part, title, who in GUIDES:
        if only and slug not in only:
            continue
        body = (SRC / f"{slug}.html").read_text(encoding="utf-8")
        html_path = SRC / f"_{slug}.full.html"
        html_path.write_text(TEMPLATE.format(title=title, part=part, who=who, css=CSS, body=body), encoding="utf-8")
        pdf = OUT / f"{pdf_name}.pdf"
        subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             "--virtual-time-budget=15000", f"--print-to-pdf={pdf}", html_path.as_uri()],
            check=True, capture_output=True,
        )
        print("built", pdf.name)


if __name__ == "__main__":
    main()
