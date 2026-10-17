"""LaTeX typography and PDF/PNG export for the manuscript figures."""
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt


def use_latex_fonts():
    plt.rcParams.update({
        'text.usetex': True,
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman'],
        'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}',
        'pgf.texsystem': 'pdflatex',
        'pgf.rcfonts': False,
        'pgf.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}',
    })


def save_figure(fig, stem, dpi, backend="pgf"):
    """Keep the vector PDF and raster preview on the same LaTeX font path."""
    stem = Path(stem)
    pdf = stem.with_suffix('.pdf')
    fig.savefig(pdf, backend=backend)
    subprocess.run(['pdftoppm', '-singlefile', '-r', str(dpi), '-png',
                    str(pdf), str(stem)], check=True)
