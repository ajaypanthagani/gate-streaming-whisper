"""Build the arXiv source package for paper/main.tex.

    uv run --no-project --with pypdf python scripts/make_arxiv.py

arXiv publishes the LaTeX source, so the package
  - strips every comment (author notes, TODOs, file paths stay private);
  - inlines the bibliography (main.bbl) in place of \\bibliography, so arXiv
    needs no BibTeX and refs.bib is not shipped;
  - holds only main.tex and the figures it \\includegraphics.
It then fails on anything that should not be published (TODO, VERIFY, FIXME,
local paths, the word "anonymous"), compiles the package on its own in a clean
folder and checks the page count and that no citation or reference is undefined.

Output: paper/arxiv/src/ (the package), paper/arxiv/arxiv-source.tar.gz (upload
this), paper/arxiv/main.pdf (what arXiv should produce).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# tectonic (https://tectonic-typesetting.github.io): $TECTONIC, else on PATH, else ~/.local/tectonic/
TECTONIC = Path(os.environ.get("TECTONIC") or shutil.which("tectonic")
                or Path.home() / ".local" / "tectonic" / ("tectonic.exe" if os.name == "nt" else "tectonic"))
PAPER = Path(__file__).resolve().parent.parent / "paper"
OUT = PAPER / "arxiv"
# Note markers are upper case (the text may say "verify"); paths and "anonymous" in any case.
BLOCK = re.compile(r"TODO|VERIFY|FIXME|XXX|(?i:[A-Za-z]:[\\/]Users|anonymous)")


def strip_comments(tex: str) -> str:
    if re.search(r"\\begin\{(verbatim|lstlisting|minted)\}|\\verb", tex):
        raise SystemExit("verbatim content: comment stripping would be unsafe here")
    out = []
    for line in tex.splitlines():
        i = _comment_start(line)
        if i is None:
            out.append(line.rstrip())
        elif line[:i].strip():
            out.append(line[: i + 1])          # keep the % so line joining is unchanged
        # a line that is only a comment is dropped: LaTeX ignores it anyway
    text = "\n".join(out) + "\n"
    return re.sub(r"\n{3,}", "\n\n", text)


def _comment_start(line: str) -> int | None:
    for m in re.finditer("%", line):
        k, j = 0, m.start() - 1
        while j >= 0 and line[j] == "\\":
            k, j = k + 1, j - 1
        if k % 2 == 0:                          # not escaped (\% is a literal percent)
            return m.start()
    return None


def plain_abstract(tex: str) -> str:
    """The abstract as plain text for arXiv's abstract field (no LaTeX macros)."""
    a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    for pat, rep in [(r"\\gate\{\}", "GATE"), (r"\\(?:emph|textbf|textit|textsc)\{([^}]*)\}", r"\1"),
                     (r"\\[,;:!]|~", " "), (r"\\%", "%"), (r"\$([^$]*)\$", r"\1"), (r"\{\}", ""),
                     (r"--", "-"), (r"\s+", " ")]:
        a = re.sub(pat, rep, a)
    if "\\" in a or "{" in a:
        raise SystemExit(f"abstract still has LaTeX: {a}")
    return a.strip()


def compile_(folder: Path) -> tuple[int, str]:
    r = subprocess.run([str(TECTONIC), "-X", "compile", "--keep-intermediates", "--keep-logs", "main.tex"],
                       cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = r.stdout + r.stderr + ((folder / "main.log").read_text(encoding="utf-8", errors="replace")
                                 if (folder / "main.log").exists() else "")
    if r.returncode:
        raise SystemExit(f"compile failed in {folder}:\n{log[-3000:]}")
    from pypdf import PdfReader
    return len(PdfReader(str(folder / "main.pdf")).pages), log


def main() -> None:
    tex = strip_comments((PAPER / "main.tex").read_text(encoding="utf-8"))
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "main.tex").write_text(tex, encoding="utf-8")
        shutil.copy(PAPER / "refs.bib", t)
        for f in figs:
            (t / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(PAPER / f, t / f)
        pages_ref, _ = compile_(t)
        bbl = (t / "main.bbl").read_text(encoding="utf-8")
    tex = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\n?", "", tex)
    tex, n = re.subn(r"\\bibliography\{[^}]*\}", lambda _: bbl.strip(), tex)
    if n != 1:
        raise SystemExit(f"expected one \\bibliography, found {n}")
    bad = sorted(set(m.group(0) for m in BLOCK.finditer(tex)))
    if bad:
        raise SystemExit(f"not publishable yet, found: {bad}")

    if OUT.exists():
        shutil.rmtree(OUT)
    src = OUT / "src"
    src.mkdir(parents=True)
    (src / "main.tex").write_text(tex, encoding="utf-8")
    for f in figs:
        (src / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PAPER / f, src / f)
    with tarfile.open(OUT / "arxiv-source.tar.gz", "w:gz") as tar:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                tar.add(p, arcname=p.relative_to(src).as_posix())

    with tempfile.TemporaryDirectory() as tmp:        # the package alone, as arXiv sees it
        t = Path(tmp)
        with tarfile.open(OUT / "arxiv-source.tar.gz") as tar:
            tar.extractall(t, filter="data")
        pages, log = compile_(t)
        shutil.copy(t / "main.pdf", OUT / "main.pdf")
    undefined = re.findall(r"(?:Citation|Reference) `[^']+' .*?undefined", log)
    if undefined or pages != pages_ref:
        raise SystemExit(f"package build differs: pages {pages} vs {pages_ref}; undefined {undefined}")
    abstract = plain_abstract(tex)
    (OUT / "abstract.txt").write_text(abstract + "\n", encoding="utf-8")
    if len(abstract) > 1920:
        raise SystemExit(f"abstract is {len(abstract)} characters; arXiv allows 1920")
    print(f"abstract: {len(abstract)} characters -> {OUT / 'abstract.txt'}")
    files = [p.relative_to(src).as_posix() for p in sorted(src.rglob("*")) if p.is_file()]
    size = (OUT / "arxiv-source.tar.gz").stat().st_size
    print(f"ok: {pages} pages, files {files}, {size / 1024:.0f} KiB -> {OUT / 'arxiv-source.tar.gz'}")


if __name__ == "__main__":
    sys.exit(main())
