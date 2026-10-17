"""Local value preferences at fixed signal variance and market parameters.

Positive derivatives with respect to alpha_s and log(theta_s/beta) mean
rougher and faster signals, respectively. These are coordinatewise comparisons.
"""
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_value_heatmap import exponential_values, value_row
from check_bessel_predictors import BesselCase
from check_and_plot import kernel
from figure_style import use_latex_fonts, save_figure

from paths import ADDITIONAL as ROOT
COLORS = ['#8173ac', '#75add0', '#eab577', '#85c4a0']
LABELS = ['Smoother, slower', 'Smoother, faster',
          'Rougher, slower', 'Rougher, faster']
MARKETS = [('Exponential: $\\theta_m/\\beta=1/2$', .5),
           ('Exponential: $\\theta_m/\\beta=2$', 2.),
           ('Power-law: $\\alpha_m=3/4$', None)]


def values(alpha, speeds, cutoff, order=384, alpha_m=None):
    if alpha_m is not None:
        return value_row(alpha, speeds, order=order, alpha_m=alpha_m,
                         cutoff=cutoff, strength=(1+cutoff**2)**(1-alpha_m))
    if cutoff is None:
        return value_row(alpha, speeds, order=order)
    return exponential_values(alpha, speeds, cutoff=cutoff,
                              strength=1+cutoff**2)[0]


def derivatives(alpha, speeds, cutoff, step=2e-4, order=384, alpha_m=None):
    # Log-value derivatives have the same sign as value derivatives, while
    # remaining comparable across markets with different value scales.
    da = (np.log(values(alpha+step, speeds, cutoff, order, alpha_m))
          - np.log(values(alpha-step, speeds, cutoff, order, alpha_m)))/(2*step)
    dr = (np.log(values(alpha, speeds*np.exp(step), cutoff, order, alpha_m))
          - np.log(values(alpha, speeds*np.exp(-step), cutoff, order, alpha_m)))/(2*step)
    return da, dr


def make_data(tempered=False):
    speeds = np.geomspace(.01, 10, 151)
    alphas = np.linspace(-.49, .48, 101)
    markets = []
    specifications = ([(rf'$\alpha_m=3/4,\quad\theta_m/\beta={k:g}$', k, .75)
                       for k in [.1, .4, .6]] if tempered else
                      [(title, cutoff, None) for title, cutoff in MARKETS])
    for title, cutoff, alpha_m in specifications:
        rows = [derivatives(a, speeds, cutoff, alpha_m=alpha_m) for a in alphas]
        da, dr = np.array([x[0] for x in rows]), np.array([x[1] for x in rows])
        assert np.all(np.isfinite(da)) and np.all(np.isfinite(dr))
        for a in [-.49, -.3, 0., .3, .48]:
            sample = np.geomspace(.01, 10, 13)
            coarse = derivatives(a, sample, cutoff, alpha_m=alpha_m)
            refined = derivatives(a, sample, cutoff, step=1e-4, order=768, alpha_m=alpha_m)
            np.testing.assert_allclose(coarse, refined, rtol=2e-4, atol=2e-5)
        # On the OU slice the speed derivative is elementary.
        _, ou_speed = derivatives(0., speeds, cutoff, alpha_m=alpha_m)
        market_alpha = alpha_m if alpha_m is not None else (.75 if cutoff is None else 0.)
        market_cutoff = 0. if cutoff is None else cutoff
        expected = 2*speeds*((1-market_alpha)/(speeds+market_cutoff)-1/(speeds+1))
        np.testing.assert_allclose(ou_speed, expected, rtol=2e-6, atol=2e-7)
        phases = 2*(da > 0).astype(int)+(dr > 0).astype(int)
        if tempered:
            for a in [-.4, 0., .3]:
                sample = np.array([.01, .1, 1., 10.])
                reference = [BesselCase(.5-a, alpha_m, r, 1., cutoff, 1.,
                             (1+cutoff**2)**(1-alpha_m)).frequency_value() for r in sample]
                np.testing.assert_allclose(values(a, sample, cutoff, alpha_m=alpha_m),
                                           reference, rtol=3e-7, atol=2e-9)
        markets.append(dict(title=title, theta_m=market_cutoff,
                            alpha_m=market_alpha,
                            d_log_value_d_alpha_s=da.tolist(),
                            d_log_value_d_log_speed=dr.tolist(),
                            phase=phases.tolist()))
        print(f'PASS: derivative refinement and OU speed slope: {title}', flush=True)
        print('Regions:', [LABELS[i] for i in np.unique(phases)], flush=True)
    # Matched exponential rates give a flat surface for every predictor.
    for a in [-.4, 0., .4]:
        np.testing.assert_allclose(derivatives(a, speeds, 1.), 0., atol=1e-9)
    boundaries = []
    for a in [-.4, 0., .3]:
        roots = [np.exp(brentq(lambda x: derivatives(
            a, np.array([np.exp(x)]), None, order=512)[i][0], -9, 3))
                 for i in [0, 1]]
        for i, root in enumerate(roots):
            residual = derivatives(a, np.array([root]), None,
                                   step=1e-4, order=768)[i][0]
            assert abs(residual) < 2e-6
        assert roots[0] < roots[1]
        boundaries.append(dict(alpha_s=a, roughness_switch=roots[0],
                               speed_switch=roots[1]))
    data = dict(theta_s_over_beta=speeds.tolist(), alpha_s=alphas.tolist(),
                beta=1., signal_variance=1., eta=0., inventory_risk=0.,
                strength_normalization='gamma * ghat(beta) = 1',
                phase_labels=LABELS, markets=markets, power_law_boundaries=boundaries)
    data['stem'] = 'tempered-value-phases' if tempered else 'value-phases'
    (ROOT/(data['stem']+'-data.json')).write_text(json.dumps(data, indent=2)+'\n')
    return data


def plot(data):
    use_latex_fonts()
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11})
    tempered = data.get('stem') == 'tempered-value-phases'
    if tempered:
        fig, ax = plt.subplots(figsize=(4.8, 4.6))
        axes = [ax]
        fig.subplots_adjust(left=.16, right=.97, top=.90, bottom=.30)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.2), sharex=True, sharey=True)
        fig.subplots_adjust(left=.075, right=.99, top=.87, bottom=.30, wspace=.12)
    speeds, alphas = np.array(data['theta_s_over_beta']), np.array(data['alpha_s'])
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(-.5, 4.5), cmap.N)
    for i, (ax, market) in enumerate(zip(axes, data['markets'][:1] if tempered else data['markets'])):
        ax.pcolormesh(speeds, alphas, market['phase'], cmap=cmap, norm=norm,
                      shading='nearest', rasterized=True)
        for field, style in [('d_log_value_d_alpha_s', '-'),
                             ('d_log_value_d_log_speed', '--')]:
            z = np.array(market[field])
            if z.min() < 0 < z.max():
                ax.contour(speeds, alphas, z, levels=[0], colors=['#222222'],
                           linewidths=1.5, linestyles=style)
        ax.axhline(0, color='white', lw=.7, alpha=.65)
        ax.set_xscale('log')
        ax.set_xlim(speeds[0], speeds[-1])
        ax.set_ylim(alphas[0], alphas[-1])
        ax.set_yticks([-.4, -.2, 0, .2, .4])
        ax.set_xlabel(r'Signal decay rate $\theta_s/\beta$')
        if tempered:
            ax.set_title(market['title'], fontsize=11, pad=10)
        else:
            ax.set_title(f'({chr(97+i)}) '+market['title'], fontsize=11, pad=10)
    axes[0].set_ylabel(r'Predictor exponent $\alpha_s$')
    handles = [Patch(facecolor=c, label=l) for c, l in zip(COLORS, LABELS)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .065 if tempered else .10),
               ncol=2 if tempered else 4, frameon=False, fontsize=10)
    fig.legend(handles=[Line2D([], [], color='#222222', lw=1.5,
                              label=r'$\partial_{\alpha_s}v^\star=0$'),
                        Line2D([], [], color='#222222', lw=1.5, ls='--',
                              label=r'$\partial_{\log\theta_s}v^\star=0$')],
               loc='lower center', bbox_to_anchor=(.5, .015), ncol=2, frameon=False)
    save_figure(fig, ROOT/data.get('stem', 'value-phases'), 180)
    plt.close(fig)
    print('PASS: value preference diagram exported', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tempered', action='store_true', help='Plot the phase diagram at alpha_m=3/4 and theta_m/beta=0.1')
    plot(make_data(tempered=parser.parse_args().tempered))
