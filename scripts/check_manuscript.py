"""Check references, citations, environments, and figures in the final manuscript."""
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def check(tex):
    source = tex.read_text()
    databases = [key.strip() for group in re.findall(r"\\bibliography\{([^}]+)\}", source)
                 for key in group.split(",")]
    bib = "\n".join((tex.parent / name).with_suffix(".bib").read_text() for name in databases)
    bbl = tex.with_suffix(".bbl").read_text()
    labels = re.findall(r"\\label\{([^}]+)\}", source)
    refs = re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", source)
    citations = {
        key.strip()
        for group in re.findall(r"\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}", source)
        for key in group.split(",")
    }
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,]+)", bib))
    errors = [f"duplicate label: {key}" for key, count in Counter(labels).items() if count != 1]
    errors += [f"undefined reference: {key}" for key in sorted(set(refs) - set(labels))]
    errors += [f"missing bibliography key: {key}" for key in sorted(citations - bib_keys)]
    for key in sorted(citations):
        if not re.search(r"\\bibitem\s*(?:\[[\s\S]*?\]\s*)?\{" + re.escape(key) + r"\}", bbl):
            errors.append(f"citation absent from bundled bbl: {key}")

    stack = []
    for operation, environment in re.findall(r"\\(begin|end)\{([^}]+)\}", source):
        if operation == "begin":
            stack.append(environment)
        elif not stack or stack.pop() != environment:
            errors.append(f"unmatched environment end: {environment}")
    if stack:
        errors.append(f"unclosed environments: {stack}")
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source):
        if not any((folder / name).with_suffix(".pdf").is_file()
                   for folder in (tex.parent, tex.parent / "figures")):
            errors.append(f"missing PDF figure: {name}")
    if errors:
        raise SystemExit(str(tex.relative_to(ROOT)) + ":\n" + "\n".join(errors))
    print(f"PASS: {tex.relative_to(ROOT)}: {len(labels)} labels, {len(citations)} citations, "
          "environments, and figure assets")


if __name__ == "__main__":
    check(ROOT / "arxiv/optimal-trading-filters.tex")
