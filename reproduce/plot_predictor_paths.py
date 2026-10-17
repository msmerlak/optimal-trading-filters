"""Equal-variance predictor paths, spectra, and stationary trading values."""
from pathlib import Path
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gamma, kv
from plot_value_heatmap import value_row, anticipative_row
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from figure_style import use_latex_fonts, save_figure


from paths import DATA, FIGURES
ALPHA = .75
BETA = GAMMA = VARIANCE = 1.
SEED = 20260916
THETA_STAR = BETA * (1 - ALPHA) / ALPHA
OMEGA_STAR = BETA * np.sqrt((1 - ALPHA) / ALPHA)


def friction(omega):
    return GAMMA * (BETA**2 + np.asarray(omega)**2) * np.asarray(omega)**(2 * ALPHA - 2)


VALUE_BOUND = VARIANCE / (2 * friction(OMEGA_STAR))


def ou_values(theta):
    """Closed forms for the natural-filtration OU value and its benchmark."""
    ratio = theta / BETA
    scale = VARIANCE / (2 * GAMMA * BETA**(2 * ALPHA))
    causal = scale * ratio**(2 - 2 * ALPHA) / (1 + ratio)**2
    if np.isclose(ratio, 1):
        anticipative = scale * (1 - 2 * ALPHA) / (2 * np.cos(np.pi * ALPHA))
    else:
        anticipative = (scale / np.cos(np.pi * ALPHA)
                       * (ratio**(2 - 2 * ALPHA) - ratio) / (ratio**2 - 1))
    return causal, anticipative


def spectral_mass_per_log_frequency(omega, theta):
    """Positive-frequency variance density with respect to d log(omega)."""
    return 2 * theta * omega / (np.pi * (theta**2 + omega**2))


def matern_spectrum(omega, nu_s, theta):
    amplitude2 = (2*np.sqrt(np.pi)*gamma(1-nu_s)/gamma(.5-nu_s)
                  * VARIANCE * theta**(1-2*nu_s))
    return amplitude2/(theta**2+np.asarray(omega)**2)**(1-nu_s)


def matern_path(nu_s, theta, time):
    """Stationary Gaussian draws on the time grid by covariance embedding.

    Positive circulant embedding reproduces the target grid covariance; no
    realized-path centering or variance rescaling is performed.
    """
    dt = time[1]-time[0]
    size = 2**int(np.ceil(np.log2(2*(len(time)-1))))
    h = .5-nu_s
    for _ in range(8):
        z = theta*dt*np.arange(size//2+1)
        covariance = np.empty(len(z))
        covariance[0] = VARIANCE
        covariance[1:] = (VARIANCE*2**(1-h)/gamma(h)
                          * z[1:]**h*kv(h,z[1:]))
        embedding = np.r_[covariance, covariance[-2:0:-1]]
        eigenvalues = np.fft.rfft(embedding).real
        if eigenvalues.min() >= 0:
            break
        size *= 2
    else:
        raise ValueError('Positive circulant embedding not found')
    rng = np.random.default_rng(SEED+1)
    white = rng.standard_normal(size)
    path = np.fft.irfft(np.fft.rfft(white)*np.sqrt(eigenvalues),n=size)
    error = np.max(abs(np.fft.irfft(eigenvalues,n=size)-embedding))
    return path[:len(time)], dict(method='positive circulant covariance embedding',
        seed=SEED+1, embedding_size=size, minimum_eigenvalue=float(eigenvalues.min()),
        covariance_reconstruction_error=float(error), sample_rescaling=False)


def make_data():
    rng = np.random.default_rng(SEED)
    time = np.linspace(0, 60 / BETA, 6001)
    dt = time[1] - time[0]
    frequency = BETA * np.logspace(-3, 2, 2000)
    # The common initial draw and innovations couple the illustrations without
    # changing any marginal OU law. No path is demeaned or variance-rescaled.
    initial = rng.normal(scale=np.sqrt(VARIANCE))
    innovations = rng.normal(size=len(time) - 1)
    rows = []
    specifications = [
        ('Slow OU', THETA_STAR / 10, r'$\theta_s/\beta=1/30$', '#3776a3'),
        ('Optimal OU rate', THETA_STAR, r'$\theta_s/\beta=1/3$', '#43856c'),
        ('Fast OU', 10 * THETA_STAR, r'$\theta_s/\beta=10/3$', '#bc7841'),
    ]
    for name, theta, parameter, color in specifications:
        persistence = np.exp(-theta * dt)
        innovation_scale = np.sqrt(VARIANCE * -np.expm1(-2 * theta * dt))
        path = np.empty(len(time))
        path[0] = initial
        for i, innovation in enumerate(innovations, 1):
            path[i] = persistence * path[i - 1] + innovation_scale * innovation
        causal, anticipative = ou_values(theta)
        rows.append(dict(
            name=name, family='OU', comparison='speed', theta=theta, parameter=parameter, color=color,
            path=path.tolist(),
            mass_per_log_frequency=spectral_mass_per_log_frequency(frequency, theta).tolist(),
            causal=causal, anticipative=anticipative,
            causal_fraction=causal / VALUE_BOUND,
            anticipative_fraction=anticipative / VALUE_BOUND,
        ))

    for name, nu_s, color in [
        ('Rougher', .3, '#a47796'),
        ('OU reference', 0., '#43856c'),
        ('Smoother', -2., '#4c3e6d'),
    ]:
        if nu_s == 0:
            theta = THETA_STAR
            causal, anticipative = ou_values(theta)
            path = np.asarray(rows[1]['path'])
            provenance = dict(method='same stationary OU draw as group (a)', seed=SEED)
        else:
            result = minimize_scalar(lambda x: -value_row(nu_s,[np.exp(x)])[0],
                                     bounds=(-8,3),method='bounded')
            if not result.success:
                raise RuntimeError(result.message)
            theta = float(np.exp(result.x))
            causal = float(value_row(nu_s,[theta])[0])
            anticipative = float(anticipative_row(nu_s,[theta])[0])
            path, provenance = matern_path(nu_s,theta,time)
        rows.append(dict(name=name, family='Matern', comparison='optimized smoothness',
            nu_s=nu_s, theta=theta, color=color,
            parameter=rf'$\nu_s={nu_s:g},\quad\theta_s^*/\beta={theta/BETA:.3f}$',
            path=path.tolist(), path_generation=provenance,
            mass_per_log_frequency=(frequency*matern_spectrum(frequency,nu_s,theta)
                                   /(np.pi*VARIANCE)).tolist(),
            causal=causal, anticipative=anticipative,
            causal_fraction=causal/VALUE_BOUND, anticipative_fraction=anticipative/VALUE_BOUND))
    return dict(
        parameters=dict(alpha=ALPHA, alpha_m=ALPHA, alpha_convention='alpha = manuscript nu_m',
                        beta=BETA,gamma=GAMMA,kappa=0.,eta=0.,risk=0.,variance=VARIANCE,seed=SEED),
        time=time.tolist(), frequency=frequency.tolist(),
        minimizing_frequency=OMEGA_STAR,value_bound=VALUE_BOUND,predictors=rows,
        value_interpretation='Stationary expected values, not path estimates; Matern values use forecast quadrature.',
        spectrum_interpretation='omega*S_alpha(omega)/(pi*variance), density per log frequency.',
        benchmark_interpretation='Separate all-signal sinusoid bound; not a Matern smoothness endpoint.',
        smoothness_comparison='Decay rate optimized separately for each nu_s; fixed variance and market costs.')


def check(data):
    """Checks restricted to this figure's new data and normalization."""
    frequency=np.asarray(data['frequency'])
    np.testing.assert_allclose(matern_spectrum(frequency,0,THETA_STAR),
        2*VARIANCE*THETA_STAR/(THETA_STAR**2+frequency**2),rtol=1e-12)
    for row in data['predictors']:
        assert 0 < row['causal'] <= row['anticipative'] < VALUE_BOUND
    for row in data['predictors'][3:]:
        nu_s, theta = row['nu_s'],row['theta']
        refined=float(value_row(nu_s,[theta],order=768)[0])
        np.testing.assert_allclose(row['causal'],refined,rtol=2e-7,atol=2e-9)
        mass=quad(lambda x: np.exp(x)*matern_spectrum(np.exp(x),nu_s,theta),
                  -40,45,epsabs=1e-9)[0]/(np.pi*VARIANCE)
        np.testing.assert_allclose(mass,1.,atol=1e-7)
        nearby=value_row(nu_s,[theta*.98,theta*1.02])
        assert np.max(nearby)<=refined+2e-9
        if nu_s:
            assert row['path_generation']['minimum_eigenvalue']>=0
            assert row['path_generation']['covariance_reconstruction_error']<1e-10
    assert data['predictors'][3]['causal'] < data['predictors'][4]['causal'] < data['predictors'][5]['causal']
    np.testing.assert_array_equal(data['predictors'][1]['path'],data['predictors'][4]['path'])
    print('PASS: figure-only spectrum, covariance, quadrature, optimal-rate and benchmark checks')


def plot(data):
    plt.rcParams.update({
        'font.size': 10, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .6, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    })
    use_latex_fonts()
    fig = plt.figure(figsize=(9.3, 9.1))
    grid = fig.add_gridspec(7, 3, left=.065, right=.985, top=.875, bottom=.075,
                           height_ratios=[1, 1, 1, .42, 1, 1, 1],
                           width_ratios=[2.25, 1.2, 1.22], hspace=.46, wspace=.27)
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)]
                     for i in [0, 1, 2, 4, 5, 6]])
    time = np.array(data['time']) * BETA
    frequency = np.array(data['frequency']) / BETA
    path_limit = max(3., np.ceil(max(np.max(np.abs(row['path']))
                                    for row in data['predictors']) * 2) / 2)
    for i, row in enumerate(data['predictors']):
        path_ax, spectrum_ax, value_ax = axes[i]
        color = row['color']
        path_ax.plot(time, np.array(row['path']) / np.sqrt(VARIANCE), color=color, lw=.8, rasterized=True)
        path_ax.axhline(0, color='#aaaaaa', lw=.5, zorder=0)
        path_ax.set(xlim=(0, 60), ylim=(-path_limit, path_limit),
                    xticks=[0, 20, 40, 60], yticks=[-2, 0, 2])
        path_ax.set_title(row['name'] + '  ' + row['parameter'],
                          loc='left', fontsize=9.5, color=color, pad=5)

        # Spectral scales are shared within each comparison.
        spectral_limit = .65
        spectrum_ax.set(xscale='log', xlim=(1e-3, 1e2), ylim=(0, spectral_limit),
                        xticks=[.01, 1, 100], yticks=[0, .3, .6])
        spectrum_ax.axvline(OMEGA_STAR / BETA, color='#777777', lw=.8, ls=':')
        density = np.array(row['mass_per_log_frequency'])
        spectrum_ax.fill_between(frequency, density, color=color, alpha=.12, rasterized=True)
        spectrum_ax.plot(frequency, density, color=color, lw=1.5, rasterized=True)
        spectrum_ax.grid(axis='x', alpha=.12)

        for y, kind in [(.23, 'causal'), (-.23, 'anticipative')]:
            fraction = row[kind + '_fraction']
            value_ax.barh(y, fraction, height=.30, edgecolor=color,
                          facecolor=color if kind == 'causal' else 'white', linewidth=1.15)
            value_ax.text(fraction + .035, y, f'{fraction:.2f}', va='center',
                          color=color, fontsize=9, zorder=4,
                          bbox=dict(facecolor='white', edgecolor='none', pad=.3))
        value_ax.axvline(1, color='#777777', lw=.8, ls=':', zorder=0)
        value_ax.set(xlim=(0, 1.24), ylim=(-.57, .57),
                     xticks=[0, .5, 1], yticks=[])
        value_ax.spines['left'].set_visible(False)
        value_ax.set_axisbelow(True)
        value_ax.grid(axis='x', alpha=.12, zorder=0)

        if i not in [2, 5]:
            for ax in axes[i]:
                ax.tick_params(labelbottom=False)
        else:
            path_ax.set_xlabel(r'Time $\beta t$')
            spectrum_ax.set_xlabel(r'Frequency $\omega/\beta$')
            value_ax.set_xlabel(r'Value / $v_{\max}$')

    for col, title in enumerate(['Predictor paths', 'Spectral content', 'Trading value']):
        box = axes[0, col].get_position()
        fig.text(box.x0, .976, r'\textbf{' + title + '}', ha='left', fontsize=11)
    box = axes[0, 1].get_position()
    fig.text(box.x0, .947, r'$\omega S_\alpha/(\pi s_\alpha^2)$; dotted: $\omega_*$', fontsize=9)
    box = axes[0, 0].get_position()
    fig.text(box.x0, .947, r'$\alpha_t/s_\alpha$; same axes and stationary variance', fontsize=9)
    fig.text(box.x0, .915, r'\textbf{(a) Mean reversion: OU predictors}', fontsize=10.5)
    smoothness_box = axes[3, 0].get_position()
    fig.text(smoothness_box.x0, smoothness_box.y1 + .04,
             r'\textbf{(b) Mat\'ern smoothness: rate optimized}', fontsize=10.5)
    box = axes[0, 2].get_position()
    fig.legend(handles=[Patch(facecolor='#666666', edgecolor='#666666', label='Adapted'),
                        Patch(facecolor='white', edgecolor='#666666', label='Anticipative')],
               loc='upper left', bbox_to_anchor=(box.x0, .957), frameon=False,
               fontsize=8.5, handlelength=1.2, borderaxespad=0, labelspacing=.25)
    fig.text(.5, .012,
             r'Power-law impact: $\nu_m=3/4$, $\beta=\gamma=s_\alpha^2=1$, '
             r'$\theta_m=\eta=\lambda=0$; $v_{\max}=0.285$ (sinusoid benchmark)',
             ha='center', fontsize=9)
    # Rasterize dense paths while retaining LaTeX text and axes as vectors.
    with plt.rc_context({'savefig.dpi': 300}):
        save_figure(fig, FIGURES / 'predictor-paths-values', dpi=190)
    plt.close(fig)


if __name__ == '__main__':
    data = make_data()
    check(data)
    plot(data)
    (DATA / 'predictor-paths-data.json').write_text(json.dumps(data, indent=2) + '\n')
    for row in data['predictors']:
        print(f'{row["name"]}: v={row["causal"]:.6f}, '
              f'v_ant={row["anticipative"]:.6f}, v/v_max={row["causal_fraction"]:.4f}')
    print('PASS: predictor paths, spectra, values, and reproduction data written')
