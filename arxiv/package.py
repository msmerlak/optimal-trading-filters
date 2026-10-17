"""Build an arXiv source ZIP and compile the extracted archive in isolation."""
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import build


def main():
    build.main()
    root, stem = build.ROOT, build.STEM
    source = root / (stem + ".tex")
    text = re.sub(r"(?<!\\)%[^\n]*", "", source.read_text())
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
    files = [source.name, stem + ".bbl", "references.bib", *sorted(set(figures))]
    for name in files:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError("Missing or unsafe source asset: " + name)

    output = root / (stem + "-arxiv.zip")
    with tempfile.TemporaryDirectory(prefix="submission-", dir=root / ".build") as tmp:
        tmp = Path(tmp)
        candidate = tmp / output.name
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as archive:
            for name in files:
                archive.write(root / name, arcname=name)
        extracted = tmp / "extracted"
        with ZipFile(candidate) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("ZIP integrity check failed")
            archive.extractall(extracted)
        # Verify the bundled bibliography without invoking BibTeX.
        for _ in range(3):
            build.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                       "-halt-on-error", stem + ".tex"], extracted)
        build.check_log(extracted / (stem + ".log"))
        candidate.replace(output)
    print("PASS: extracted ZIP compiles without reference or layout errors")
    print("Archive:", output)
    for name in files:
        print(" ", name)


if __name__ == "__main__":
    main()
