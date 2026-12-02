"""Beamer PDF -> PPTX: one full-slide picture per page, speaker notes from the presentation script."""
import io
import re
import sys
import pymupdf
from pptx import Presentation
from pptx.util import Emu, Inches

pdf_path, script_path, out_path = sys.argv[1:4]
doc = pymupdf.open(pdf_path)

# Script sections (### headings) up to the glossary, in order; spoken text = '>' blockquote lines
text = open(script_path, encoding="utf-8").read().split("## Glossary")[0]
sections = re.split(r"^### .*$", text, flags=re.M)[1:]
notes = []
for sec in sections:
    paras, cur = [], []
    for line in sec.splitlines():
        if line.startswith(">"):
            s = line[1:].strip()
            if s:
                cur.append(s)
            elif cur:
                paras.append(" ".join(cur)); cur = []
        elif cur:
            paras.append(" ".join(cur)); cur = []
    if cur:
        paras.append(" ".join(cur))
    paras = [re.sub(r"\*\*(.+?)\*\*", r"\1", p).replace("*", "") for p in paras]
    notes.append("\n\n".join(paras))

n_pages = len(doc)
n_backup = 3
assert len(notes) == n_pages - n_backup, (len(notes), n_pages)
notes += [""] * n_backup

prs = Presentation()
W, H = doc[0].rect.width, doc[0].rect.height
prs.slide_width = Inches(10)
prs.slide_height = Emu(int(Inches(10) * H / W))
blank = prs.slide_layouts[6]
zoom = 2560 / W
for i, page in enumerate(doc):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    slide = prs.slides.add_slide(blank)
    pic = slide.shapes.add_picture(io.BytesIO(pix.tobytes("png")), 0, 0, prs.slide_width, prs.slide_height)
    title = page.get_text().strip().split("\n")[0]
    pic.name = f"Slide {i + 1}"
    pic._element.nvPicPr.cNvPr.set("descr", title)
    if notes[i]:
        slide.notes_slide.notes_text_frame.text = notes[i]
prs.save(out_path)
print(f"{n_pages} slides -> {out_path}")
