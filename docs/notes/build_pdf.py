"""Build report.pdf from report.md (standard library only + Microsoft Edge headless).

Usage:  python docs/notes/build_pdf.py [name ...]      (default: report experiment_log)
Reads   docs/notes/<name>.md (figures in docs/notes/fig/)
Writes  docs/notes/<name>.pdf  (the intermediate HTML goes to the system temp folder)
Files whose name starts with "experiment" use the small-table layout.
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: "Microsoft JhengHei", "PMingLiU", sans-serif; font-size: 10.5pt; line-height: 1.55; color: #111; }
h1 { font-size: 18pt; text-align: center; margin: 0 0 6pt; }
h2 { font-size: 14pt; border-bottom: 1px solid #999; padding-bottom: 2pt; margin-top: 16pt; break-after: avoid; }
h3 { font-size: 12pt; margin-top: 12pt; break-after: avoid; }
p.meta { text-align: center; margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; }
th, td { border: 1px solid #888; padding: 2pt 4pt; vertical-align: top; word-break: break-word; }
th { background: #e8e8e8; }
tr { break-inside: avoid; }
td.num { text-align: right; white-space: nowrap; }
td.nowrap { white-space: nowrap; }
.appendix table { font-size: 8pt; }
code { font-family: Consolas, "Microsoft JhengHei", monospace; font-size: 0.92em; background: #f2f2f2; padding: 0 2px; }
pre { background: #f2f2f2; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
img { display: block; max-width: 85%; max-height: 72mm; margin: 6pt auto 2pt; }
p.caption { text-align: center; font-size: 9pt; color: #333; margin-top: 0; }
hr { border: none; border-top: 1px solid #bbb; margin: 12pt 0; }
ul, ol { margin: 3pt 0 6pt; padding-left: 20pt; }
li { margin: 1pt 0; }
"""


def inline(text: str) -> str:
    codes = []

    def keep(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"(?<![\"=>])(https?://[^\s<）)]+)", r'<a href="\1">\1</a>', text)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(md: str) -> str:
    lines = md.split("\n")
    out, i, appendix = [], 0, False
    list_stack: list[tuple[int, str]] = []  # (indent, tag)

    def close_lists(to_indent=-1):
        while list_stack and list_stack[-1][0] > to_indent:
            out.append(f"</li></{list_stack.pop()[1]}>")

    while i < len(lines):
        line = lines[i]
        m_list = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if not m_list and list_stack and line.strip() and line.startswith("  "):
            out[-1] += " " + inline(line.strip())  # continuation of a list item
            i += 1
            continue
        if not m_list:
            close_lists()
        if line.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            if level == 2 and m.group(2).startswith("附錄") and not appendix:
                appendix = True
                out.append('<div class="appendix" style="break-before: page">')
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue
        if line.strip() == "---":
            if not (i + 2 < len(lines) and lines[i + 2].startswith("## 附錄")):
                out.append("<hr>")
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            head = split_row(rows[0])
            short_first = max(len(split_row(r)[0]) for r in [rows[0]] + rows[2:]) <= 6
            aligns = ["num" if c.strip().endswith(":") else "" for c in split_row(rows[1])]
            t = ["<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"]
            for r in rows[2:]:
                cells = split_row(r)
                t.append("<tr>" + "".join(
                    f'<td class="{aligns[k] if k < len(aligns) else ""}{" nowrap" if k == 0 and short_first else ""}">{inline(c)}</td>'
                    for k, c in enumerate(cells)) + "</tr>")
            out.append("".join(t) + "</tbody></table>")
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line)
        if m:
            out.append(f'<img src="{html.escape(m.group(2))}" alt="{html.escape(m.group(1))}">')
            i += 1
            continue
        if m_list:
            indent, marker, text = len(m_list.group(1)), m_list.group(2), m_list.group(3)
            tag = "ol" if marker[0].isdigit() else "ul"
            if list_stack and indent < list_stack[-1][0]:
                close_lists(indent)
            if not list_stack or indent > list_stack[-1][0]:
                start = f' start="{marker[:-1]}"' if tag == "ol" and marker != "1." else ""
                out.append(f"<{tag}{start}><li>{inline(text)}")
                list_stack.append((indent, tag))
            else:
                out.append(f"</li><li>{inline(text)}")
            i += 1
            continue
        if line.startswith(">"):
            out.append("<blockquote>" + inline(line.lstrip("> ")) + "</blockquote>")
            i += 1
            continue
        if not line.strip():
            i += 1
            continue
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|```|---|\s*([-*]|\d+\.)\s)", lines[i]):
            para.append(lines[i])
            i += 1
        text = " ".join(p.strip() for p in para)
        cls = ""
        if re.fullmatch(r"\*圖 \d.*\*", text):
            cls = ' class="caption"'
        elif len(out) <= 3 and len(text) < 40 and not text.startswith("**"):
            cls = ' class="meta"'
        out.append(f"<p{cls}>{inline(text)}</p>")
    close_lists()
    if appendix:
        out.append("</div>")
    return "\n".join(out)


def build(name: str):
    md = (HERE / f"{name}.md").read_text(encoding="utf-8")
    body = convert(md)
    if name.startswith("experiment"):
        body = f'<div class="appendix">{body}</div>'
    title = re.search(r"^# (.*)$", md, re.M).group(1)
    doc = (f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">'
           f'<base href="{HERE.as_uri()}/"><title>{html.escape(title)}</title>'
           f"<style>{CSS}</style></head><body>{body}</body></html>")
    tmp = Path(tempfile.gettempdir()) / f"meter_{name}_build.html"
    tmp.write_text(doc, encoding="utf-8")
    edge = next(p for p in EDGE if p.exists())
    pdf = HERE / f"{name}.pdf"
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, timeout=120)
    n = len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))
    print(f"wrote {pdf} ({n} pages); html: {tmp}")


def main():
    for name in sys.argv[1:] or ["report", "experiment_log"]:
        build(name)


if __name__ == "__main__":
    main()
