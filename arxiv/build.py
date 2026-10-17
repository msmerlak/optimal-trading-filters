"""Build the manuscript with BibTeX and reject layout/reference errors."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
STEM = "optimal-trading-filters"


def run(command, directory):
    env = os.environ.copy()
    env["PATH"] = env.get("PATH", "") + os.pathsep + "/Library/TeX/texbin"
    result = subprocess.run(command, cwd=directory, env=env, capture_output=True,
                            text=True, errors="replace", timeout=120)
    if result.returncode:
        raise RuntimeError(" ".join(command) + "\n" + result.stdout[-12000:]
                           + result.stderr[-2000:])


def check_log(path):
    log = path.read_text(errors="replace")
    issues = re.findall(r"[^\n]*(?:Overfull|undefined|multiply defined|"
                        r"Rerun to get|Label\(s\) may have changed)[^\n]*", log)
    if issues:
        raise RuntimeError("\n".join(issues))
    return log


def main():
    build = ROOT / ".build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="latex-", dir=build) as directory:
        directory = Path(directory)
        shutil.copy2(ROOT / "references.bib", directory / "references.bib")
        latex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                 "-halt-on-error", "-output-directory=" + str(directory), STEM + ".tex"]
        run(latex, ROOT)
        run(["bibtex", STEM], directory)
        for _ in range(3):
            run(latex, ROOT)
        check_log(directory / (STEM + ".log"))
        for suffix in (".pdf", ".bbl", ".log"):
            shutil.copy2(directory / (STEM + suffix), build / (STEM + suffix))
        for suffix in (".pdf", ".bbl"):
            shutil.copy2(directory / (STEM + suffix), ROOT / (STEM + suffix))
    print("PASS: clean LaTeX build:", ROOT / (STEM + ".pdf"))


if __name__ == "__main__":
    main()
