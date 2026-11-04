"""Markdown copy of the final report, generated from the LaTeX source after a LaTeX build.

    cd docs && latexmk -pdf final_report.tex && cd .. && python scripts/report_md.py

Section, table, figure and equation numbers are taken from final_report.aux and the reference numbers and
entries from final_report.bbl, so the Markdown copy carries exactly the numbering of the typeset PDF.
Prose is converted with pandoc (pypandoc); tables are rebuilt as Markdown tables; figures use the PNG
versions in docs/figures.
"""

from __future__ import annotations

import re
from pathlib import Path

import pypandoc

DOCS = Path(__file__).resolve().parents[1] / "docs"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
FIG_PNG = {"res_fig3_routing_curves.pdf": "figures/res_fig3_routing_curves.png",
           "res_fig6_decomposition.pdf": "figures/res_fig6_decomposition.png",
           "res_fig8_recovery.pdf": "figures/res_fig8_recovery.png",
           "res_fig9_stream_regret.pdf": "figures/res_fig9_stream_regret.png",
           "fig1_cascade_asrun.png": "figures/fig1_cascade_asrun.png"}
# flattened headers for tables whose LaTeX header has two rows
HEADERS = {
    "tab:routers": ["Router", "AUROC, small wrong (TriviaQA)", "AUROC, escalation helps (TriviaQA)",
                    "NRQ, TriviaQA", "NRQ, PopQA"],
    "tab:lambda": ["λ", "r_S", "L, NQ-Open", "Cap., NQ-Open", "Trans., NQ-Open", "L, HotpotQA",
                   "Cap., HotpotQA", "Trans., HotpotQA"],
    "tab:replication": ["", "Qwen 0.5B → 7B", "Llama 1B → 8B", "Qwen 0.5B → Llama 8B"],
}


def braced(s: str, start: int) -> tuple[str, int]:
    """Content of the brace group starting at s[start] == '{', and the index after it."""
    depth, i = 0, start
    while True:
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:i], i + 1
        i += 1


def command_arg(s: str, name: str) -> str:
    i = s.index("\\" + name + "{") + len(name) + 1
    return braced(s, i)[0]


def inline(tex: str) -> str:
    """Short LaTeX fragments (captions, table cells, notes) to Markdown."""
    md = pypandoc.convert_text(tex, "gfm+tex_math_dollars", format="latex", extra_args=["--wrap=none"]).strip()
    return md.replace("\n", " ")


def marks(tex: str) -> tuple[str, list[str]]:
    """Replace footnote marks ($^\\ast$, $^{a}$, ^{a}) by placeholders that survive pandoc."""
    found: list[str] = []

    def sub(m: re.Match) -> str:
        found.append("\\*" if (m.group(1) or m.group(2)) == "\\ast" else f"<sup>{m.group(1) or m.group(2)}</sup>")
        return f"ZZMARK{len(found) - 1}ZZ"

    return re.sub(r"\$\^\{?(\\ast|[a-d])\}?\$|\^\{([a-d])\}", sub, tex), found


def with_marks(tex: str) -> str:
    t, found = marks(tex.strip())
    md = inline(t) if t else ""
    for i, m in enumerate(found):
        md = md.replace(f"ZZMARK{i}ZZ", m)
    return md


def cell(tex: str) -> str:
    return with_marks(tex)


def table_md(env: str, labels: dict) -> str:
    label = re.search(r"\\label\{([^}]+)\}", env).group(1)
    caption = inline(command_arg(env, "caption"))
    body = env[env.index("\\begin{tabular}"):env.index("\\end{tabular}")]
    body = body.split("\n", 1)[1]
    head, rest = body.split("\\midrule", 1)
    rows = [r for r in (x.strip() for x in rest.split("\\bottomrule")[0].split("\\\\")) if r]
    header = HEADERS.get(label) or [cell(c) for c in head.replace("\\toprule", "").split("\\\\")[0].split("&")]
    cells = [[cell(c) for c in r.split("&")] for r in rows]
    numeric = [all(re.match(r"^[\s\d.,%–/*()$`<>a-z−-]*$", row[j]) and any(ch.isdigit() for ch in row[j])
                   for row in cells) for j in range(len(header))]
    lines = [f"**TABLE {labels[label]}.** {caption}", "", "| " + " | ".join(header) + " |",
             "|" + "|".join("---:" if j and numeric[j] else "---" for j in range(len(header))) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in cells]
    note = re.search(r"\\parbox\{\\columnwidth\}\{\\footnotesize(.*?)\}\s*\n\\end\{table", env, re.S)
    if note:
        lines += ["", "*" + with_marks(note.group(1)) + "*"]
    return "\n".join(lines)


def figure_md(env: str, labels: dict) -> str:
    label = re.search(r"\\label\{([^}]+)\}", env).group(1)
    path = FIG_PNG[re.search(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", env).group(1)]
    caption = inline(command_arg(env, "caption"))
    return f"![Fig. {labels[label]}]({path})\n\n*Fig. {labels[label]}. {caption}*"


def main() -> None:
    tex = (DOCS / "final_report.tex").read_text()
    aux = (DOCS / "final_report.aux").read_text()
    bbl = (DOCS / "final_report.bbl").read_text()
    labels = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{", aux):  # the label's number is the first brace group
        number, _ = braced(aux, m.end())
        labels[m.group(1)] = re.sub(r"\\mbox\s*|[{}]|\s+", "", braced(number, 0)[0] if number.startswith("{") else number)
    keys = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
    cite_no = {k: i + 1 for i, k in enumerate(keys)}

    pre, body = tex.split("\\begin{document}", 1)
    body = body.split("\\bibliographystyle", 1)[0]
    macros = "\n".join(line for line in pre.splitlines() if line.startswith("\\newcommand"))
    title = re.sub(r"\s+", " ", command_arg(body, "title")).strip()
    authors = re.findall(r"\\IEEEauthorblockN\{([^}]+)\}\\IEEEauthorblockA\{([^}]+)\}", body)
    abstract = body.split("\\begin{abstract}", 1)[1].split("\\end{abstract}", 1)[0]
    keywords = body.split("\\begin{IEEEkeywords}", 1)[1].split("\\end{IEEEkeywords}", 1)[0]
    main_text = body.split("\\end{IEEEkeywords}", 1)[1]

    def refs(s: str) -> str:
        s = re.sub(r"\\cite\{([^}]+)\}", lambda m: ", ".join(f"[{cite_no[k.strip()]}]" for k in m.group(1).split(",")), s)
        s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], s)
        s = re.sub(r"\\label\{(eq:[^}]+)\}", lambda m: f"\\tag{{{labels[m.group(1)]}}}", s)
        return re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", r"\\[\1\\]", s, flags=re.S)

    main_text = refs(main_text)
    blocks = {}

    def stash(m: re.Match) -> str:
        key = f"BLOCK{len(blocks)}X"
        env = m.group(0)
        blocks[key] = table_md(env, labels) if env.startswith("\\begin{table") else figure_md(env, labels)
        return f"\n\n{key}\n\n"

    main_text = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", stash, main_text, flags=re.S)
    main_text = re.sub(r"\\appendix\[([^]]+)\]", r"\\section*{Appendix: \1}", main_text)
    md = pypandoc.convert_text(macros + "\n" + main_text, "gfm+tex_math_dollars", format="latex",
                               extra_args=["--wrap=none"])
    sec = sub = 0
    out = []
    for line in md.splitlines():
        if line.startswith("# ") and not line.startswith("# Appendix"):
            sec, sub = sec + 1, 0
            line = f"## {ROMAN[sec - 1]}. {line[2:]}"
        elif line.startswith("# Appendix"):
            line = "## " + line[2:]
        elif line.startswith("## "):
            sub += 1
            line = f"### {chr(64 + sub)}. {line[3:]}"
        out.append(line)
    md = "\n".join(out)
    for key, block in blocks.items():
        md = md.replace(key, block)
    md = re.sub(r'<span id="[^"]*" label="[^"]*"></span>', "", md)

    items = re.findall(r"\\bibitem\{[^}]+\}\n(.*?)(?=\n\n\\bibitem|\n\n\\end\{thebibliography\})", bbl, re.S)
    references = [f"[{i + 1}] " + inline(re.sub(r"\s+", " ", re.sub(r"\\hskip[^\\]*\\relax", " ", it.replace("\\newblock", " ")))) for i, it in enumerate(items)]
    head = [f"# {title}", "", " · ".join(f"{n} ({i})" for n, i in authors), "",
            "**Abstract—**" + inline(re.sub(r"\s+", " ", abstract.strip())), "",
            "**Index Terms—**" + inline(re.sub(r"\s+", " ", keywords.strip())), ""]
    text = "\n".join(head) + "\n" + md.strip() + "\n\n## References\n\n" + "\n\n".join(references) + "\n"
    (DOCS / "final_report.md").write_text(text)
    print(f"wrote {DOCS / 'final_report.md'} ({len(text.split())} words, {len(references)} references)")


if __name__ == "__main__":
    main()
