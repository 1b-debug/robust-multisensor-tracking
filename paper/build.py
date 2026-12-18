"""XeLaTeX + BibTeX. Build both versions from shared tables and sources."""

from pathlib import Path
import subprocess
import os

os.chdir(Path(__file__).resolve().parent)
for lang in ("zh", "en"):
    for tool in ("xelatex", "bibtex", "xelatex", "xelatex"):
        cmd = (
            [tool, lang]
            if tool == "bibtex"
            else [
                tool,
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                lang + ".tex",
            ]
        )
        print(tool, lang, flush=True)
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            print(result.stdout.decode(errors="replace")[-1600:])
            raise SystemExit(result.returncode)
    for line in Path(lang + ".log").read_text(errors="replace").splitlines():
        if any(
            w in line
            for w in ("Overfull", "undefined", "Missing character", "Warning", "Output written")
        ):
            print(line)
