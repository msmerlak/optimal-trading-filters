"""Stationary position filters with an explicit spectral cutoff and exposure decay."""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre
from matplotlib.patches import Patch

from check_bessel_predictors import BesselCase, beta_quadrature
from figure_style import use_latex_fonts, save_figure

from paths import DATA, FIGURES
SPEEDS = (.1, 1., 10.)
COLORS = ('#3776a3', '#bc7841', '#72549a')
STYLES = ('-', '--', ':')
MARKETS = ((0., .5), (.75, 0.))
RISK = 0.
BLEEDING = .01
LOCAL_COST = .01
BAND_COLORS = ('#cfdef0', '#dfebce', '#f3d9c9')
BAND_LABELS = ('Replenishment dominated', 'Transient impact dominated', 'Instantaneous costs dominated')

# High-frequency magnitude tails under positive local execution cost.
SCALING_GUIDES = [
    [(100., 1000., .045, -1., r'$-1$')],
    [(1e4, 8e4, .002, -1., r'$-1$')],
    [(1e3, 1e4, .32, -.6, r'$-(1+\nu_s)$')],
    [(1e4, 8e4, .06, -.6, r'$-(1+\nu_s)$')],
]


def cutoff_frequency(alpha, theta_m):
    # Match the full execution spectrum c(omega_0)=1 at omega_0=1.
    return np.sqrt((theta_m**2+1)*LOCAL_COST**(-1/(1-alpha))-1)


def execution_spectrum(case, omega):
    omega = np.asarray(omega)
    upper = cutoff_frequency(case.alpha, case.kappa)
    return LOCAL_COST*((upper**2+omega**2)/(case.kappa**2+omega**2))**(1-case.alpha)


def cost_bands(case, data):
    """Largest of replenishment, transient adjustment, instantaneous adjustment."""
    alpha, theta_m, upper = case['alpha_m'], case['theta_m'], case['Omega']
    lo, hi = data['omega'][0], data['omega'][-1]
    def c(w):
        return LOCAL_COST*((upper**2+w*w)/(theta_m**2+w*w))**(1-alpha)
    first = np.exp(brentq(lambda x: np.log(BLEEDING**2*c(np.exp(x)))
        -np.log(np.exp(2*x)*(c(np.exp(x))-LOCAL_COST)), np.log(lo), np.log(upper)))
    ratio = 2**(1/(1-alpha))
    second = np.sqrt((upper**2-ratio*theta_m**2)/(ratio-1))
    edges = [lo, first, second, hi]
    assert lo < first < second < hi
    for dominant, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        w = np.geomspace(left*1.000001, right/1.000001, 25)
        costs = np.array([BLEEDING**2*c(w), w*w*(c(w)-LOCAL_COST), LOCAL_COST*w*w])
        assert np.all(np.argmax(costs, axis=0) == dominant)
    return edges


def exponential_rates(case):
    return BLEEDING, cutoff_frequency(case.alpha, case.kappa)


def factor(case, z):
    """Explicit normalized causal factor."""
    z = np.asarray(z)
    upper = cutoff_frequency(case.alpha, case.kappa)
    return np.sqrt(LOCAL_COST)*(BLEEDING-1j*z)*((upper-1j*z)/(case.kappa-1j*z))**(1-case.alpha)


def projected(case, omega, order=160):
    """Independent exponential-mixture projection for nu in [1,2).

    t**d = d/Gamma(1-d) * integral (1-exp(-r*t))*r**(-1-d) dr.
    A beta quadrature handles both endpoint singularities after substitution.
    """
    omega = np.asarray(omega)
    s = -1j*omega
    ftheta = factor(case, 1j*case.theta)
    if case.nu == 1:
        return case.amplitude/(ftheta*(case.theta+s))
    d = case.nu-1
    assert 0 < d < 1
    u, weights = beta_quadrature(1-d, d, order)
    rates = case.theta/(1-u)
    frates = factor(case, 1j*rates)
    difference = (1/(ftheta*(case.theta+s[..., None]))
                  - 1/(frates*(rates+s[..., None]))) / u
    return case.amplitude*case.theta**(-d)*np.sum(weights*difference, axis=-1)


def transfer(case, omega, order=160):
    psi = case.amplitude*(case.theta-1j*np.asarray(omega))**(-case.nu)
    return projected(case, omega, order)/(factor(case, omega)*psi)


def exponential_transfer(case, omega):
    # Partial fractions of the inverse outer factor give two exponential tails.
    b1, b2 = exponential_rates(case)
    c1, c2 = (case.kappa-b1)/(b2-b1), (b2-case.kappa)/(b2-b1)
    s = -1j*np.asarray(omega)
    psi = case.amplitude*(case.theta+s)**(-case.nu)
    q = sum(c*(psi-case.amplitude*(case.theta+b)**(-case.nu))/(b-s)
            for b, c in [(b1,c1),(b2,c2)])/np.sqrt(LOCAL_COST)
    return q/(factor(case, omega)*psi)


def make_data():
    omega = np.geomspace(.001, 1e5, 601)
    rows = []
    for alpha_s in (0., -.4):
        for alpha_m, theta_m in MARKETS:
            strength = LOCAL_COST*cutoff_frequency(alpha_m, theta_m)**(2*(1-alpha_m))
            shapes = []
            for theta_s in SPEEDS:
                case = BesselCase(.5-alpha_s, alpha_m, theta_s, BLEEDING, theta_m, 1., strength)
                k = transfer(case, omega)
                gain = abs(transfer(case, 1.))
                assert np.all(np.isfinite(k)) and gain > 0
                sample = np.geomspace(.001, 1e5, 41)
                np.testing.assert_allclose(transfer(case, sample),
                    transfer(case, sample, order=320), rtol=2e-5, atol=2e-7)
                if alpha_m == 0:
                    np.testing.assert_allclose(k, exponential_transfer(case, omega),
                                              rtol=2e-5, atol=2e-7)
                # Independent Poisson integral fixes the factor on the imaginary axis.
                upper = cutoff_frequency(alpha_m, theta_m)
                log_factor = quad(lambda y: np.log((BLEEDING**2+(theta_s*np.exp(y))**2)
                    *execution_spectrum(case, theta_s*np.exp(y)))/(2*np.pi*np.cosh(y)),
                    -60, 60, points=[np.log(BLEEDING/theta_s), np.log(upper/theta_s)],
                    epsabs=1e-11, epsrel=1e-11)[0]
                np.testing.assert_allclose(factor(case, 1j*theta_s), np.exp(log_factor), rtol=1e-9)
                normalized = k/gain
                shapes.append(normalized)
                # Resolve the objective and innovation norm on a broad logarithmic grid.
                nodes, weights = roots_legendre(640)
                w = theta_s*np.exp(28*nodes+4)
                kw = transfer(case, w)
                friction = (BLEEDING**2+w*w)*execution_spectrum(case, w)
                np.testing.assert_allclose(abs(factor(case, w))**2, friction, rtol=2e-13)
                measure = w*(28*weights)/np.pi
                objective = np.sum((kw.real-.5*friction*abs(kw)**2)*case.spectrum(w)*measure)
                value = .5*np.sum(abs(projected(case, w))**2*measure)
                np.testing.assert_allclose(objective, value, rtol=8e-5, atol=2e-7)
                if alpha_s == 0:
                    np.testing.assert_allclose(value, .5/factor(case, 1j*theta_s)**2,
                                               rtol=2e-7, atol=2e-9)
                rows.append(dict(alpha_s=alpha_s, alpha_m=alpha_m, theta_s=theta_s,
                                 theta_m=theta_m, Omega=cutoff_frequency(alpha_m, theta_m),
                                 gamma=LOCAL_COST*cutoff_frequency(alpha_m, theta_m)**(2*(1-alpha_m)),
                                 reference_gain=float(gain),
                                 value=float(value), magnitude=abs(normalized).tolist(),
                                 phase=np.angle(normalized).tolist()))
            if alpha_s == 0:
                for shape in shapes[1:]:
                    np.testing.assert_allclose(shape, shapes[0], rtol=2e-11, atol=1e-12)
            else:
                assert np.max(abs(shapes[0]-shapes[-1])) > .1
            print(f'PASS: position filters, projection refinement, and objective: alpha_s={alpha_s}, alpha_m={alpha_m}', flush=True)
    data = dict(omega=omega.tolist(), reference_frequency=1., beta=BLEEDING, variance=1., eta=LOCAL_COST, risk=RISK,
                response='stationary signal-to-position transfer',
                impact_normalization='full execution spectrum c(reference_frequency) = 1', cases=rows)
    (DATA / 'four-case-filters-data.json').write_text(json.dumps(data, indent=2)+'\n')
    return data


def plot(data):
    use_latex_fonts()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig = plt.figure(figsize=(9.5, 7.2), layout='constrained')
    outer = fig.add_gridspec(3, 2, height_ratios=[1, 1, .065], hspace=.1, wspace=.04)
    omega = np.array(data['omega'])
    titles = ['(a) OU / exponential', '(b) OU / power-law',
              r"(c) Fractional Mat\'ern / exponential", r"(d) Fractional Mat\'ern / power-law"]
    for panel in range(4):
        row, col = divmod(panel, 2)
        grid = outer[row, col].subgridspec(2, 1, height_ratios=[1.7, 1], hspace=.02)
        mag = fig.add_subplot(grid[0])
        phase = fig.add_subplot(grid[1], sharex=mag)
        edges = cost_bands(data['cases'][3*panel], data)
        for ax in (mag, phase):
            for left, right, color in zip(edges[:-1], edges[1:], BAND_COLORS):
                ax.axvspan(left, right, color=color, alpha=.6, zorder=-2, lw=0)
            for boundary in edges[1:-1]:
                ax.axvline(boundary, color='#888888', lw=.6, ls=':', zorder=-1)
        for case, color, style in zip(data['cases'][3*panel:3*panel+3], COLORS, STYLES):
            label = rf'$\theta_s/\omega_0={case["theta_s"]:g}$'
            mag.loglog(omega, case['magnitude'], color=color, ls=style, lw=1.7, label=label)
            phase.semilogx(omega, np.array(case['phase'])/np.pi,
                          color=color, ls=style, lw=1.7)
        mag.set_title(titles[panel], fontsize=11, pad=8)
        mag.set_ylabel(r'$|\widehat k(\omega)|/|\widehat k(\omega_0)|$')
        phase.set_ylabel(r'$\arg\widehat k/\pi$')
        phase.set_xlabel(r'Frequency $\omega/\omega_0$')
        mag.tick_params(labelbottom=False)
        phase.set_ylim(-.5, 1.)
        phase.set_yticks([-.5, 0, .5, 1.])
        phase.axhline(0, color='#bbbbbb', lw=.6)
        for ax in (mag, phase):
            ax.set_xlim(omega[0], omega[-1])
            ax.grid(alpha=.18, which='major')
        if panel == 0:
            mag.legend(frameon=False, fontsize=8, loc='upper right')
        for x0, x1, y0, exponent, label in SCALING_GUIDES[panel]:
            x = np.array([x0, x1])
            mag.plot(x, y0*(x/x0)**exponent, color='#555555', ls='--', lw=.85)
            below = panel == 0
            right_edge = panel == 3 and x0 >= 1e4
            mag.annotate(label, (x1 if right_edge else np.sqrt(x0*x1), y0*(x1/x0)**(exponent/2)),
                         xytext=(0, -12 if below else 5), textcoords='offset points',
                         ha='right' if right_edge else 'center', va='top' if below else 'bottom', fontsize=8)
        mag.set_ylim(top=65.)
        phase_limit = .5 if row == 0 else .3
        phase.plot([1e4, 1e5], [phase_limit]*2, color='#555555', ls='--', lw=.85)
        phase.text(8e4, phase_limit+.12,
                   r'$1/2$' if row == 0 else r'$(1+\nu_s)/2$',
                   ha='right', fontsize=8)
    legend = fig.add_subplot(outer[2, :])
    legend.set_axis_off()
    legend.legend(handles=[Patch(facecolor=c, alpha=.6, label=label)
                           for c, label in zip(BAND_COLORS, BAND_LABELS)],
                  loc='center', ncol=3, frameon=False, fontsize=9)
    data['friction_bands'] = [dict(alpha_m=data['cases'][i]['alpha_m'],
        theta_m=data['cases'][i]['theta_m'], boundaries=cost_bands(data['cases'][i], data)[1:-1],
        labels=BAND_LABELS) for i in [0, 3]]
    data['scaling_guides'] = [dict(panel=i, guides=[dict(frequency_from=x0,
        frequency_to=x1, reference_gain=y0, exponent=exponent, label=label)
        for x0, x1, y0, exponent, label in guides]) for i, guides in enumerate(SCALING_GUIDES)]
    (DATA / 'four-case-filters-data.json').write_text(json.dumps(data, indent=2)+'\n')
    save_figure(fig, FIGURES / 'four-case-filters', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    plot(make_data())
