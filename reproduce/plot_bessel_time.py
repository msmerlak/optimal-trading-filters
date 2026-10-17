"""Time-domain Bessel kernels in the manuscript's (theta, alpha) convention."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from check_and_plot import kernel
from figure_style import use_latex_fonts, save_figure

from paths import ADDITIONAL as ROOT


def main():
    use_latex_fonts()
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    t = np.geomspace(1e-3, 10, 700)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.1), sharex=True, sharey=True)
    colors = ['#5e3c99', '#3288bd', '#1b9e77', '#d99516', '#d95f02', '#b2182b']
    for alpha, color in zip([-.25, 0, .25, .5, .75, .9], colors):
        y = np.array([kernel(x, alpha, 1.) for x in t])
        axes[0].loglog(t, y, color=color, lw=1.8,
                       label=rf'$\alpha={alpha:g}$')
    for theta, color in zip([0, .1, .3, 1], colors[1:]):
        y = np.array([kernel(x, .75, theta) for x in t])
        axes[1].loglog(t, y, color=color, lw=1.8,
                       ls='--' if theta == 0 else '-', label=rf'$\theta={theta:g}$')
    axes[0].set_title(r'(a) Varying $\alpha$, with $\theta=1$', pad=12)
    axes[1].set_title(r'(b) Varying $\theta$, with $\alpha=3/4$', pad=12)
    axes[0].set_ylabel(r'$b^{(\theta,\alpha)}(t)$')
    for ax in axes:
        ax.set_xlabel(r'Time $t$')
        ax.set_xlim(t[0], t[-1])
        ax.grid(True, which='major', color='#dddddd', lw=.6)
        ax.legend(frameon=False, loc='lower left', ncol=2)
    fig.text(.5, .045,
             r'Unnormalized kernels; $b^{(\theta,\alpha)}(-t)=b^{(\theta,\alpha)}(t)$. '
             r'At $t=0$: finite for $\alpha<1/2$, logarithmic at $1/2$, '
             r'power singularity above $1/2$.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.085, right=.985, top=.90, bottom=.18, wspace=.13)
    save_figure(fig, ROOT / 'bessel-time-kernels', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
