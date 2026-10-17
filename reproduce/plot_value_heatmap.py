"""Adapted Bessel predictor value at fixed exposure decay and power-law impact."""
from pathlib import Path
import json
import numpy as np
from scipy.special import beta as beta_function, gamma, hyp2f1, roots_legendre
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from check_bessel_predictors import BesselCase
from figure_style import use_latex_fonts, save_figure

from paths import DATA, FIGURES
BETA = STRENGTH = VARIANCE = 1.0
ALPHA_M = 0.75
EXP_CUTOFF = .5
EXP_STRENGTH = 1 + EXP_CUTOFF**2  # Match gamma * ghat(beta) = 1.


def exponential_values(alpha_s, speeds, cutoff=EXP_CUTOFF, strength=EXP_STRENGTH):
    """Closed anticipative value minus the norm of the unavailable innovations."""
    r = np.asarray(speeds)/BETA
    rm = cutoff/BETA
    c = np.sqrt(np.pi)*gamma(1-alpha_s)/gamma(.5-alpha_s)
    t = (1-2*alpha_s)/(2-2*alpha_s)*hyp2f1(1, .5, 2-alpha_s, 1-r*r)
    anticipative = VARIANCE/(2*strength)*(1+(rm*rm-1)*t)
    gap = VARIANCE/(2*strength)*c*(rm-1)**2*r**(1-2*alpha_s)/(1+r)**(2-2*alpha_s)
    return anticipative-gap, anticipative


def value_row(alpha_s, speeds, order=512, alpha_m=ALPHA_M, cutoff=0., strength=STRENGTH):
    """Integrate |Q(-i omega)|^2 on a logarithmic frequency grid."""
    nodes, weights = roots_legendre(order)
    log_w = 28 * nodes + 4  # [-24, 32], relative to each signal cutoff
    speeds = np.asarray(speeds)
    omega = speeds[:, None] * np.exp(log_w)
    s = -1j * omega
    nu = 1 - alpha_s
    amplitude = np.sqrt(2*np.sqrt(np.pi)*gamma(nu)/gamma(nu-.5)
                        * VARIANCE * speeds**(2*nu-1))
    prefactor = (amplitude * gamma(nu+alpha_m)
                 / (gamma(nu)*gamma(1+alpha_m)*(speeds+cutoff)**(nu+alpha_m)))
    phi = (prefactor[:, None] * (speeds[:, None]+cutoff)/(speeds[:, None]+s)
           * hyp2f1(1, 1-nu, 1+alpha_m, (s-cutoff)/(s+speeds[:, None])))
    phi_beta = (prefactor*(speeds+cutoff)/(speeds+BETA)
                * hyp2f1(1, 1-nu, 1+alpha_m, (BETA-cutoff)/(BETA+speeds)))
    q = ((cutoff-s)*phi-(cutoff-BETA)*phi_beta[:, None]) / (np.sqrt(strength)*(BETA-s))
    return np.sum(abs(q)**2 * omega * (28*weights), axis=1)/(2*np.pi)


def anticipative_row(alpha_s, speeds):
    """Closed Gauss-function value for the pure power-law impact case."""
    speeds = np.asarray(speeds)
    return (VARIANCE * speeds**(2-2*ALPHA_M)/(2*STRENGTH*BETA**2)
            * beta_function(1.5-ALPHA_M, .5+ALPHA_M-alpha_s)
            / beta_function(.5, .5-alpha_s)
            * hyp2f1(1, 1.5-ALPHA_M, 2-alpha_s, 1-speeds**2/BETA**2))


def make_data():
    speeds = np.geomspace(.01, 10, 151)
    exponents = np.linspace(-2., .48, 151)
    values = np.array([value_row(alpha_s, speeds) for alpha_s in exponents])
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise AssertionError('Invalid heat-map values')
    for alpha_s in [-2., -1.3, -1., -.5, 0, .3, .48]:
        selected = np.array([.01, 1/3, .65, 10.])
        actual = value_row(alpha_s, selected)
        fine = value_row(alpha_s, selected, order=768)
        reference = np.array([BesselCase(.5-alpha_s, ALPHA_M, speed, BETA,
                              0., VARIANCE, STRENGTH).frequency_value()
                              for speed in selected])
        np.testing.assert_allclose(actual, fine, rtol=2e-7, atol=2e-9)
        np.testing.assert_allclose(actual, reference, rtol=2e-7, atol=2e-9)
        anticipative = anticipative_row(alpha_s, selected)
        reference_ant = []
        for speed in selected:
            case = BesselCase(.5-alpha_s, ALPHA_M, speed, BETA,
                             0., VARIANCE, STRENGTH)
            integral = quad(lambda w: case.spectrum(w) * w**(2-2*ALPHA_M)
                            / (STRENGTH*(BETA**2+w**2)),
                            0, np.inf, epsabs=1e-10, epsrel=1e-9)[0]/(2*np.pi)
            reference_ant.append(integral)
        np.testing.assert_allclose(anticipative, reference_ant, rtol=2e-7, atol=2e-9)
    anticipative = np.array([anticipative_row(a, speeds) for a in exponents])
    loss = 1-values/anticipative
    assert np.all(np.isfinite(loss)) and np.all((loss >= -1e-8) & (loss <= 1))
    print('PASS: adapted and anticipative values against independent integrals', flush=True)
    ridge = []
    for alpha_s in exponents:
        result = minimize_scalar(lambda log_speed: -value_row(
            alpha_s, [np.exp(log_speed)], order=256)[0],
            bounds=(-8, 3), method='bounded')
        assert result.success
        ridge.append(np.exp(result.x))
    np.testing.assert_allclose(value_row(0, speeds),
        .5*speeds**(2-2*ALPHA_M)/(speeds+BETA)**2, rtol=2e-7)
    print('PASS: OU slice against the closed-form value', flush=True)
    exp_pairs = [exponential_values(a, speeds) for a in exponents]
    exp_value = np.array([pair[0] for pair in exp_pairs])
    exp_ant = np.array([pair[1] for pair in exp_pairs])
    exp_loss = 1-exp_value/exp_ant
    for a in [-2., -1.3, -1., -.5, 0., .3, .48]:
        selected = [.01, 1/3, .65, 10.]
        closed, ant = exponential_values(a, selected)
        for i, speed in enumerate(selected):
            case = BesselCase(.5-a, 0., speed, BETA, EXP_CUTOFF, VARIANCE, EXP_STRENGTH)
            np.testing.assert_allclose(closed[i], case.frequency_value(), rtol=2e-7, atol=2e-9)
            direct = quad(lambda w: case.spectrum(w)*(EXP_CUTOFF**2+w*w)
                          /(EXP_STRENGTH*(BETA**2+w*w)), 0, np.inf,
                          epsabs=1e-9)[0]/(2*np.pi)
            np.testing.assert_allclose(ant[i], direct, rtol=2e-7, atol=2e-9)
        equal, equal_ant = exponential_values(a, selected, cutoff=BETA)
        np.testing.assert_allclose(equal, VARIANCE/(2*EXP_STRENGTH))
        np.testing.assert_allclose(equal, equal_ant)
    assert np.all((exp_loss >= -1e-8) & (exp_loss <= 1))
    print('PASS: exponential-market values, information gaps, and matched-rate cancellation', flush=True)
    data = dict(theta_s=speeds.tolist(), alpha_s=exponents.tolist(),
                value=values.tolist(), anticipative_value=anticipative.tolist(),
                causality_loss_fraction=loss.tolist(), preferred_theta_s=ridge,
                beta=BETA, gamma=STRENGTH, signal_variance=VARIANCE,
                alpha_m=ALPHA_M, theta_m=0, eta=0, inventory_risk=0,
                signal_domain='nu_s < 1/2, with no lower bound',
                alpha_s_lower_endpoint='display boundary only; ordinary member of the family',
                value_bound=VARIANCE/(2*STRENGTH*BETA**(2*ALPHA_M))
                            * ALPHA_M**ALPHA_M*(1-ALPHA_M)**(1-ALPHA_M),
                exponential=dict(value=exp_value.tolist(), anticipative_value=exp_ant.tolist(),
                                 causality_loss_fraction=exp_loss.tolist(),
                                 theta_m=EXP_CUTOFF, alpha_m=0., gamma=EXP_STRENGTH,
                                 value_bound=VARIANCE/(2*EXP_STRENGTH)))
    (DATA / 'value-heatmap-data.json').write_text(json.dumps(data, indent=2)+'\n')
    return data


def validate_plot_data(data):
    """Check saved fields and their identities without recomputing model values."""
    speed = np.asarray(data['theta_s'])
    exponent = np.asarray(data['alpha_s'])
    assert np.all(np.diff(speed) > 0) and np.all(speed > 0)
    assert np.all(np.diff(exponent) > 0)
    ridge = np.asarray(data['preferred_theta_s'])
    assert ridge.shape == exponent.shape and np.all(np.isfinite(ridge))
    assert np.all(ridge > 0)
    for name, market in [('Exponential', data['exponential']), ('Power-law', data)]:
        value = np.asarray(market['value'])
        ant = np.asarray(market['anticipative_value'])
        loss = np.asarray(market['causality_loss_fraction'])
        assert value.shape == ant.shape == loss.shape == (len(exponent), len(speed))
        assert all(np.all(np.isfinite(a)) for a in (value, ant, loss))
        assert np.all(ant > 0) and np.all(value >= 0)
        assert np.all(value <= ant + 1e-8)
        assert np.all(ant <= market['value_bound'] + 1e-8)
        np.testing.assert_allclose(loss, 1-value/ant, rtol=1e-12, atol=1e-12)
        assert np.all((loss >= -1e-8) & (loss <= 1+1e-8))
        print(f'PASS: {name} saved value/bound/loss identities', flush=True)


def plot(data):
    """Two value heatmaps with contours of the saved causality-loss fraction.

    Cell colors use nearest-cell shading, without smoothing. Contours use
    Matplotlib's interpolation on the unchanged stored grid. Model integrals
    and optimizers are not run in this function.
    """
    from matplotlib import patheffects
    from matplotlib.lines import Line2D

    validate_plot_data(data)
    use_latex_fonts()
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.90, bottom=.24, top=.88, wspace=.10)
    speed = np.asarray(data['theta_s'])/data['beta']
    exponent = np.asarray(data['alpha_s'])
    requested_levels = [.05, .10, .25, .50, .75]
    contour_effect = [patheffects.Stroke(linewidth=1.6, foreground='white'),
                      patheffects.Normal()]
    ridge_effect = [patheffects.Stroke(linewidth=2.2, foreground='#333333'),
                    patheffects.Normal()]
    for panel, (ax, market) in enumerate(zip(axes, [data['exponential'], data])):
        values = np.asarray(market['value'])/market['value_bound']
        loss = np.asarray(market['causality_loss_fraction'])
        mesh = ax.pcolormesh(speed, exponent, values, shading='nearest',
                            cmap='viridis', vmin=0, vmax=1, rasterized=True)
        ax.set_xscale('log')
        ax.set_xlim(speed[0], speed[-1])
        ax.set_ylim(exponent[0], exponent[-1])
        ax.set_xlabel(r'Signal decay rate $\theta_s/\beta$')
        ax.set_yticks([-2., -1.5, -1., -.5, 0.])
        ax.axhline(0, color='white', alpha=.55, lw=.7)
        levels = [x for x in requested_levels if loss.min() < x < loss.max()]
        contours = ax.contour(speed, exponent, loss, levels=levels,
                              colors='#252525', linewidths=.65,
                              linestyles='solid', zorder=3)
        contours.set_path_effects(contour_effect)
        labels = ax.clabel(contours, fmt=lambda x: rf'${100*x:g}\%$',
                           fontsize=8, inline=True, inline_spacing=4)
        for label in labels:
            label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=.85, pad=.4))
        if panel == 1:
            ax.plot(np.asarray(data['preferred_theta_s'])/data['beta'], exponent,
                    color='white', lw=1.5, ls='--', zorder=4,
                    path_effects=ridge_effect)
            ou_speed = (1-data['alpha_m'])/data['alpha_m']
            ax.scatter([ou_speed], [0], s=34, color='#e66101',
                       edgecolor='white', zorder=5)
        name = 'Exponential' if panel == 0 else 'Power-law'
        ax.set_title(f'({chr(97+panel)}) {name} impact', pad=8)
        print(f'{name} loss contours: {levels}', flush=True)
    axes[0].set_ylabel(r'Predictor exponent $\nu_s$')
    cax = fig.add_axes([.92, .24, .018, .64])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(r'Value / bound $v^\star/v_{\max}$')
    cb.set_ticks(np.linspace(0, 1, 6))
    handles = [
        Line2D([], [], color='#252525', lw=.65,
               label='Causality loss (percent)'),
        Line2D([], [], color='#333333', lw=1.5, ls='--',
               label=r'Value-maximizing $\theta_s$'),
        Line2D([], [], color='#e66101', marker='o', ls='none', markersize=5,
               label='OU optimum'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.49, .015),
               ncol=3, frameon=False, fontsize=9)
    assert len(fig.axes) == 3  # Two market panels and one shared colorbar.
    save_figure(fig, FIGURES / 'value-heatmap', 180)
    plt.close(fig)
    print('PASS: two-panel value/loss figure exported from saved fields', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only', action='store_true',
                        help='Replot saved JSON; do not recompute values or maxima.')
    args = parser.parse_args()
    data = (json.loads((DATA / 'value-heatmap-data.json').read_text())
            if args.plot_only else make_data())
    plot(data)
