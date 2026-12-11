#!/usr/bin/env python3
"""IEEE two-column version of the paper (IEEEtran class), built from the same Markdown sources as build.py.

    python build_ieee.py     ->  build/ieee/main_ieee.tex, refs.bib, figures/, paper_ieee.pdf

Needs the IEEEtran class (texlive-publishers on Debian/Ubuntu, included in MiKTeX and TeX Live).  To change the
layout, edit the \\documentclass line in PREAMBLE: [conference] for a conference paper, [journal] for a journal paper.
"""
from __future__ import annotations

import re
import shutil
import subprocess

from build import (AFFILIATION, AUTHOR, EMAIL, OUT as BUILD, ROOT, TITLE, abstract_markdown, body_markdown, run)

OUT = BUILD / "ieee"
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X"}
WIDE_FIGURES = {"fig_proj_traj", "fig_heat_fields", "fig_proj_hyper", "fig_heat_hyper"}

PREAMBLE = r"""\documentclass[conference,a4paper]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs,array}
\usepackage{cite}
\usepackage{microtype}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=black]{hyperref}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\newcommand{\pandocbounded}[1]{#1}
\hyphenation{physics-informed}
\begin{document}

\title{%(title)s}
\author{\IEEEauthorblockN{%(author)s}
\IEEEauthorblockA{%(affiliation)s \\
Email: %(email)s}}
\maketitle

\begin{abstract}
%(abstract)s
\end{abstract}

\begin{IEEEkeywords}
%(keywords)s
\end{IEEEkeywords}

"""
POSTAMBLE = r"""

\bibliographystyle{IEEEtran}
\bibliography{refs}

\end{document}
"""


def balanced(text: str, start: int) -> tuple[str, int]:
    """Return the text inside the brace group that opens at text[start] == '{' and the index after its closing brace."""
    depth, i = 0, start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1
    raise ValueError("unbalanced braces")


def convert_longtable(block: str) -> str:
    """Turn a pandoc longtable into a full-width IEEE table with a plain tabular."""
    cap_at = block.index(r"\caption{")
    caption, _ = balanced(block, cap_at + len(r"\caption"))
    aligns = re.findall(r">\{\\(raggedright|raggedleft|centering)\\arraybackslash\}", block)
    spec = "".join({"raggedright": "l", "raggedleft": "r", "centering": "c"}[a] for a in aligns)
    head_src = block[block.index(r"\toprule\noalign{}") + len(r"\toprule\noalign{}"):block.index(r"\midrule\noalign{}")]
    cells = re.findall(r"\\begin\{minipage\}\[b\]\{\\linewidth\}\\\w+\s*(.*?)\s*\\end\{minipage\}", head_src, flags=re.S)
    header = " & ".join(c.strip() for c in cells) + r" \\"
    body_src = block[block.index(r"\endlastfoot") + len(r"\endlastfoot"):block.index(r"\end{longtable}")]
    body_src = body_src.replace(r"\bottomrule\noalign{}", "").strip()
    rows = "\n".join(line.strip() for line in body_src.splitlines() if line.strip())
    return (r"\begin{table*}[!t]" + "\n" + rf"\caption{{{caption}}}" + "\n" + r"\centering\footnotesize" + "\n"
            + rf"\begin{{tabular}}{{{spec}}}" + "\n" + r"\toprule" + "\n" + header + "\n" + r"\midrule" + "\n" + rows
            + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table*}")


def convert_figures(body: str) -> str:
    def fix(mo: re.Match) -> str:
        block = mo.group(0)
        name = re.search(r"figures/(\w+)\.png", block).group(1)
        wide = name in WIDE_FIGURES
        width = r"0.8\textwidth" if wide else r"0.95\columnwidth"
        block = re.sub(r"\\includegraphics\[[^\]]*\]", lambda _m: r"\includegraphics[width=" + width + "]", block)
        env = "figure*" if wide else "figure"
        block = block.replace(r"\begin{figure}", rf"\begin{{{env}}}[!t]").replace(r"\end{figure}", rf"\end{{{env}}}")
        return block
    return re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", fix, body, flags=re.S)


def ieee_references(body: str) -> str:
    """Cross-references typed as text: Table 1 -> Table I, Figure 2 -> Fig. 2, Section 4 -> Section IV."""
    body = re.sub(r"Table (\d+)", lambda mo: f"Table~{ROMAN[int(mo.group(1))]}", body)
    body = re.sub(r"Figures (\d+) and (\d+)", r"Figs.~\1 and \2", body)
    body = re.sub(r"Figure (\d+)", r"Fig.~\1", body)
    body = re.sub(r"Section (\d+)", lambda mo: f"Section~{ROMAN[int(mo.group(1))]}", body)
    return body.replace(r"\citep", r"\cite")


def split_wide_equations(body: str) -> str:
    """Two equations are wider than a column; break them over two lines for the IEEE layout."""
    ode = (r"\[ \dot{x} = v_x, \qquad \dot{y} = v_y, \qquad \dot{v}_x = -k\,\lvert v\rvert\, v_x, \qquad "
           r"\dot{v}_y = -g - k\,\lvert v\rvert\, v_y , \]")
    ode_new = (r"\[ \begin{gathered} \dot{x} = v_x, \qquad \dot{y} = v_y, \\ \dot{v}_x = -k\,\lvert v\rvert\, v_x, "
               r"\qquad \dot{v}_y = -g - k\,\lvert v\rvert\, v_y , \end{gathered} \]")
    loss = (r"\[ \mathcal{L}(\theta) = \frac{w_r}{N_r}\sum_{i=1}^{N_r} \lvert r_\theta(z_i)\rvert^2 + "
            r"\frac{w_b}{N_b}\sum_{j=1}^{N_b} \lvert \mathcal{B}[u_\theta](z_j)\rvert^2 + "
            r"\frac{w_d}{N_d}\sum_{k=1}^{N_d} \lvert u_\theta(z_k) - \hat{u}_k\rvert^2 . \]")
    loss_new = (r"\[ \begin{split} \mathcal{L}(\theta) ={}& \frac{w_r}{N_r}\sum_{i=1}^{N_r} \lvert r_\theta(z_i)\rvert^2 + "
                r"\frac{w_b}{N_b}\sum_{j=1}^{N_b} \lvert \mathcal{B}[u_\theta](z_j)\rvert^2 \\ &+ "
                r"\frac{w_d}{N_d}\sum_{k=1}^{N_d} \lvert u_\theta(z_k) - \hat{u}_k\rvert^2 . \end{split} \]")
    for old, new in ((ode, ode_new), (loss, loss_new)):
        if old in body:
            body = body.replace(old, new)
        else:
            print("warning: equation not found for splitting")
    return body


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "body.md").write_text(body_markdown(), encoding="utf-8")
    abstract = abstract_markdown()
    text, _, kw = abstract.partition("**Keywords:**")
    (OUT / "abstract.md").write_text(text.strip(), encoding="utf-8")
    keywords = ", ".join(k.strip() for k in kw.strip().rstrip(".").split(";"))
    body = run(["pandoc", str(OUT / "body.md"), "-t", "latex", "--natbib", "--wrap=preserve"], cwd=ROOT).stdout
    abs_tex = run(["pandoc", str(OUT / "abstract.md"), "-t", "latex", "--wrap=preserve"], cwd=ROOT).stdout
    body = re.sub(r"\\begin\{longtable\}.*?\\end\{longtable\}", lambda mo: convert_longtable(mo.group(0)), body, flags=re.S)
    body = convert_figures(body)
    body = ieee_references(body)
    body = split_wide_equations(body)
    head = PREAMBLE % dict(title=TITLE, author=AUTHOR, affiliation=r" \\ ".join(AFFILIATION), email=EMAIL,
                           abstract=abs_tex.strip(), keywords=keywords)
    (OUT / "main_ieee.tex").write_text(head + body.strip() + "\n" + POSTAMBLE, encoding="utf-8")
    shutil.copy(ROOT / "refs.bib", OUT / "refs.bib")
    (OUT / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("*.png"):
        shutil.copy(f, OUT / "figures" / f.name)
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main_ieee.tex"], ["bibtex", "main_ieee"],
                ["pdflatex", "-interaction=nonstopmode", "main_ieee.tex"],
                ["pdflatex", "-interaction=nonstopmode", "main_ieee.tex"]):
        res = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
        if res.returncode != 0 and cmd[0] != "bibtex":
            print(res.stdout[-3000:])
            raise SystemExit("LaTeX failed")
    shutil.copy(OUT / "main_ieee.pdf", OUT / "paper_ieee.pdf")
    for pattern in ("*.aux", "*.log", "*.bbl", "*.blg", "*.out", "*.toc", "body.md", "abstract.md"):
        for f in OUT.glob(pattern):
            if f.name != "main_ieee.log":
                f.unlink()


if __name__ == "__main__":
    build()
    print("ieee pdf:", OUT / "paper_ieee.pdf")
