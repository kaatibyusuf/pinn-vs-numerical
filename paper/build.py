"""Builds the manuscript in three formats from the Markdown sources in paper/manuscript/.

    python build.py            ->  build/paper.docx, build/main.tex (+ refs.bib, figures/), build/paper.pdf

Requires pandoc and a LaTeX installation (pdflatex, bibtex). Section text lives in manuscript/*.md, the title block and
author details are the constants below, the references are in refs.bib. Every number that appears in the Results section
must come from results/full (see tools/make_tables.py).
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import docx
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
MS = ROOT / "manuscript"
OUT = ROOT / "build"

# ---------------------------------------------------------------------------------------------------------------
# Title block (edit here, or edit the finished .docx / .tex directly)
# ---------------------------------------------------------------------------------------------------------------
TITLE = ("Comparative Evaluation of Physics-Informed Neural Networks and Classical Numerical Solvers "
         "for Damped Projectile Motion and One-Dimensional Heat Transfer")
AUTHOR = "Abdulsamad Olohuntosin Yusuf"
AFFILIATION = ["Software Engineering, School of Computing", "Miva Open University, Abuja, Nigeria"]
EMAIL = "y.abdulsamad8404@miva.edu.ng"
DATE = "December 2026"
FONT = "Times New Roman"

BODY_FILES = ["01_introduction.md", "02_background.md", "03_related_work.md", "04_methods.md", "05_results.md",
              "06_discussion.md", "07_limitations.md", "08_conclusion.md"]


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if res.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")
    return res


def body_markdown() -> str:
    return "\n\n".join((MS / f).read_text(encoding="utf-8").strip() for f in BODY_FILES) + "\n"


def abstract_markdown() -> str:
    return (MS / "00_abstract.md").read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------------------------------------------
def set_style_font(style, size, bold=None, italic=None, color=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0) if color is None else color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), FONT)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]


class StyleLookup:
    """python-docx translates 'Heading 1' to 'heading 1'; pandoc's template keeps the capitalised name."""

    def __init__(self, styles):
        self._by_name = {s.name: s for s in styles}

    def __getitem__(self, name):
        return self._by_name[name]


def make_reference_docx(path: Path) -> None:
    default = OUT / "default_reference.docx"
    with open(default, "wb") as fh:
        fh.write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True,
                                check=True).stdout)
    d = docx.Document(default)
    sec = d.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1.0))
    st = StyleLookup(d.styles)
    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        set_style_font(st[name], 11)
    for name in ("Body Text", "First Paragraph"):
        pf = st[name].paragraph_format
        pf.space_before, pf.space_after = Pt(0), Pt(8)
        pf.line_spacing = 1.25
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st["Compact"].paragraph_format.space_after = Pt(3)
    st["Compact"].paragraph_format.line_spacing = 1.2
    set_style_font(st["Title"], 17, bold=True)
    st["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st["Title"].paragraph_format.space_after = Pt(14)
    for name in ("Author", "Date"):
        set_style_font(st[name], 11)
        st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        st[name].paragraph_format.space_after = Pt(1)
    set_style_font(st["Abstract Title"], 11, bold=True)
    st["Abstract Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st["Abstract Title"].paragraph_format.space_before = Pt(16)
    set_style_font(st["Abstract"], 10.5)
    st["Abstract"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st["Abstract"].paragraph_format.left_indent = Inches(0.4)
    st["Abstract"].paragraph_format.right_indent = Inches(0.4)
    st["Abstract"].paragraph_format.space_after = Pt(6)
    set_style_font(st["Heading 1"], 13, bold=True)
    st["Heading 1"].paragraph_format.space_before, st["Heading 1"].paragraph_format.space_after = Pt(16), Pt(6)
    set_style_font(st["Heading 2"], 11.5, bold=True, italic=False)
    st["Heading 2"].paragraph_format.space_before, st["Heading 2"].paragraph_format.space_after = Pt(11), Pt(4)
    set_style_font(st["Heading 3"], 11, bold=True, italic=True)
    for name in ("Image Caption", "Table Caption", "Caption"):
        set_style_font(st[name], 9.5, italic=False)
        st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        st[name].paragraph_format.space_before, st[name].paragraph_format.space_after = Pt(4), Pt(10)
        st[name].paragraph_format.left_indent = st[name].paragraph_format.right_indent = Inches(0.25)
    st["Table Caption"].paragraph_format.keep_with_next = True
    st["Table Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_style_font(st["Bibliography"], 10)
    st["Bibliography"].paragraph_format.space_after = Pt(3)
    st["Bibliography"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_style_font(st["Block Text"], 11)
    for name in ("Figure", "Captioned Figure"):
        st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        st[name].paragraph_format.keep_with_next = True
    d.save(path)


def _set_cell_border(cell, **edges):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge, size in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)


def _add_field(paragraph, instr: str):
    run_ = paragraph.add_run()
    for kind, text in (("begin", None), (None, instr), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run_._r.append(el)


def postprocess_docx(path: Path) -> None:
    d = docx.Document(path)
    sec = d.sections[0]
    # footer with centred page number
    footer = sec.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_field(p, "PAGE")
    for r in p.runs:
        r.font.size = Pt(10)
        r.font.name = FONT

    # numbered captions: "Figure N." / "Table N." in bold before the caption text
    counters = {"Image Caption": 0, "Table Caption": 0}
    labels = {"Image Caption": "Figure", "Table Caption": "Table"}
    for para in d.paragraphs:
        name = para.style.name
        if name in counters:
            counters[name] += 1
            first = para.runs[0] if para.runs else None
            label = para.add_run(f"{labels[name]} {counters[name]}. ")
            label.bold = True
            para._p.remove(label._r)
            if first is not None:
                first._r.addprevious(label._r)
            else:
                para._p.append(label._r)

    # pictures: scale to the text width
    max_w = sec.page_width - sec.left_margin - sec.right_margin
    for shape in d.inline_shapes:
        if shape.width > max_w * 0.96:
            ratio = (max_w * 0.96) / shape.width
            shape.width, shape.height = int(shape.width * ratio), int(shape.height * ratio)

    # tables: rules above and below the header row and at the bottom (booktabs look), smaller type
    for table in d.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_i, row in enumerate(table.rows):
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.alignment = WD_ALIGN_PARAGRAPH.LEFT if cell is row.cells[0] else WD_ALIGN_PARAGRAPH.CENTER
                    for r in para.runs:
                        r.font.size = Pt(9)
                        r.font.name = FONT
                        if r_i == 0:
                            r.bold = True
                if r_i == 0:
                    _set_cell_border(cell, top=10, bottom=6)
                if r_i == len(table.rows) - 1:
                    _set_cell_border(cell, bottom=10)

    d.core_properties.title = TITLE
    d.core_properties.author = AUTHOR
    d.save(path)


def build_docx() -> Path:
    OUT.mkdir(exist_ok=True)
    ref = OUT / "reference.docx"
    make_reference_docx(ref)
    abstract = abstract_markdown()
    meta = ["---", f'title: "{TITLE}"', "author:", f'  - "{AUTHOR}"']
    meta += [f'  - "{line}"' for line in AFFILIATION] + [f'  - "{EMAIL}"']
    meta += [f'date: "{DATE}"', "abstract: |"] + [("  " + ln) if ln.strip() else "" for ln in abstract.splitlines()]
    meta += ["---", ""]
    (OUT / "meta_docx.yaml").write_text("\n".join(meta), encoding="utf-8")
    body = body_markdown() + "\n# References {.unnumbered}\n\n::: {#refs}\n:::\n"
    (OUT / "body_docx.md").write_text(body, encoding="utf-8")
    target = OUT / "paper.docx"
    run(["pandoc", str(OUT / "meta_docx.yaml"), str(OUT / "body_docx.md"), "-o", str(target), "--citeproc",
         "--bibliography", str(ROOT / "refs.bib"), "--csl", str(ROOT / "ieee.csl"), "--reference-doc", str(ref),
         "--number-sections", "--resource-path", str(ROOT)], cwd=ROOT)
    postprocess_docx(target)
    return target


# ---------------------------------------------------------------------------------------------------------------
# LaTeX and PDF
# ---------------------------------------------------------------------------------------------------------------
PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs,longtable,array,calc,needspace}
\usepackage[labelfont=bf,labelsep=period,font=small,justification=justified,singlelinecheck=false]{caption}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{microtype}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue]{hyperref}
\usepackage{setspace}
\setstretch{1.15}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setkeys{Gin}{width=0.95\linewidth,height=0.45\textheight,keepaspectratio}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\newcommand{\pandocbounded}[1]{#1}
\begin{document}

\title{%(title)s}
\author{%(author)s \\
%(affiliation)s \\
\texttt{%(email)s}}
\date{%(date)s}
\maketitle

\begin{abstract}
%(abstract)s
\end{abstract}

"""
POSTAMBLE = r"""

\bibliographystyle{ieeetr}
\bibliography{refs}

\end{document}
"""


def build_tex() -> Path:
    OUT.mkdir(exist_ok=True)
    (OUT / "body.md").write_text(body_markdown(), encoding="utf-8")
    (OUT / "abstract.md").write_text(abstract_markdown(), encoding="utf-8")
    body = run(["pandoc", str(OUT / "body.md"), "-t", "latex", "--natbib", "--wrap=preserve"], cwd=ROOT).stdout
    abstract = run(["pandoc", str(OUT / "abstract.md"), "-t", "latex", "--wrap=preserve"], cwd=ROOT).stdout
    body = body.replace(r"\begin{figure}", r"\begin{figure}[htbp]")
    # keep each table on one page: ask for the table's height before starting it
    def _need(mo: re.Match) -> str:
        block = mo.group(0)
        rows = block.count("\\\\") + 1
        return rf"\Needspace{{{min(rows * 1.5 + 5, 40):.0f}\baselineskip}}" + "\n" + block
    body = re.sub(r"\\begin\{longtable\}.*?\\end\{longtable\}", _need, body, flags=re.S)
    head = PREAMBLE % dict(title=TITLE, author=AUTHOR, affiliation=r" \\ ".join(AFFILIATION), email=EMAIL,
                           date=DATE, abstract=abstract.strip())
    tex = head + body.strip() + "\n" + POSTAMBLE
    tex = re.sub(r"\\label\{[^}]*\}", "", tex, count=0) if False else tex
    target = OUT / "main.tex"
    target.write_text(tex, encoding="utf-8")
    shutil.copy(ROOT / "refs.bib", OUT / "refs.bib")
    (OUT / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("*.png"):
        shutil.copy(f, OUT / "figures" / f.name)
    return target


def build_pdf() -> Path:
    tex = OUT / "main.tex"
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        res = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
        if res.returncode != 0 and cmd[0] != "bibtex":
            print(res.stdout[-3000:])
            raise SystemExit("LaTeX failed")
    pdf = OUT / "main.pdf"
    target = OUT / "paper.pdf"
    shutil.copy(pdf, target)
    return target


if __name__ == "__main__":
    print("docx:", build_docx())
    print("tex :", build_tex())
    print("pdf :", build_pdf())
    for pattern in ("*.aux", "*.log", "*.bbl", "*.blg", "*.out", "*.toc", "default_reference.docx", "reference.docx",
                    "meta_docx.yaml", "body_docx.md", "body.md", "abstract.md", "main.pdf"):
        for f in OUT.glob(pattern):
            f.unlink()
