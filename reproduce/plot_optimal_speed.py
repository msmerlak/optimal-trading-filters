"""Preferred OU speeds and maximal signal values at fixed bleeding."""
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from check_and_plot import values, comparison_data
from figure_style import use_latex_fonts, save_figure

from paths import ADDITIONAL as ROOT


def check():
    # Optimize independent spectral-integral values, at fixed signal variance.
    def spectral_value(theta, alpha, beta):
        log_factor = theta/np.pi*quad(
            lambda w: (np.log(beta*beta+w*w)-2*(1-alpha)*np.log(w))
            /(theta*theta+w*w), 0, np.inf, epsabs=1e-9, limit=200)[0]
        return .5*np.exp(-2*log_factor)

    for beta in [.4, 1., 2.5]:
        for alpha in [.95, .75, .51]:
            fit = minimize_scalar(
                lambda log_ratio: -spectral_value(beta*np.exp(log_ratio), alpha, beta),
                bounds=(-10, 3), method='bounded', options={'xatol': 1e-8})
            assert fit.success
            np.testing.assert_allclose(np.exp(fit.x), (1-alpha)/alpha, rtol=2e-5)
        for ratio in [.4, 1., 1.6]:
            sample = np.array([values(beta*r, 0, beta*ratio, beta=beta)[0]
                               for r in [.001, .01, .1, 1., 10., 100., 1000.]])
            if ratio < 1:
                assert np.all(np.diff(sample) > 0)
            elif ratio > 1:
                assert np.all(np.diff(sample) < 0)
            else:
                np.testing.assert_allclose(sample, .5, rtol=1e-8)
    print('PASS: preferred speeds and exponential regimes against spectral values')


def check_eta_speed():
    """Compare the implicit speed with optimization of the full spectral value."""
    for alpha, beta, strength in [(.6, .4, 1.3), (.75, 1., 1.), (.9, 2., .7)]:
        p = 2*(1-alpha)

        def B(z):
            return 2/np.pi*quad(
                lambda t: 1/(1+z*np.tan(t)**p), 0, np.pi/2,
                epsabs=1e-11)[0]

        previous = np.inf
        for relative_eta in [0., .1, 1., 10., 100.]:
            eta = relative_eta*strength/beta**p
            root = brentq(
                lambda r: r/(1+r)-(1-alpha)*B(relative_eta*r**p),
                1e-12, (1-alpha)/alpha+1e-10, xtol=1e-13)
            fit = minimize_scalar(
                lambda log_r: -np.log(values(
                    beta*np.exp(log_r), alpha, 0., strength,
                    beta=beta, eta=eta)[0]),
                bounds=(-14., 3.), method='bounded',
                options={'xatol': 1e-8})
            assert fit.success
            np.testing.assert_allclose(np.exp(fit.x), root, rtol=2e-5)
            assert 0 < root < previous
            previous = root

        # Check the coefficient controlling the large-cost asymptotic.
        scaled = 2/np.pi*quad(
            lambda t: 1/(1e-12+np.tan(t)**p), 0, np.pi/2,
            epsabs=1e-9)[0]
        np.testing.assert_allclose(scaled, 1/np.cos(np.pi*p/2), rtol=2e-6)
    print('PASS: instantaneous-cost speed condition, monotonicity, and asymptotic coefficient')


def check_maximal_signal():
    """Check the optimum and its approach through feasible causal positions."""
    variance = 1.4
    for alpha, beta, strength in [(.6, .4, 1.3), (.75, 1., 1.), (.9, 2., .7)]:
        p = 2*(1-alpha)
        previous = np.inf
        for eta in [0., .1, 1., 10., 100.]:
            omega = brentq(
                lambda w: eta*w**(p+2)+alpha*strength*w*w
                -(1-alpha)*strength*beta*beta,
                1e-12, beta*np.sqrt((1-alpha)/alpha)+1e-10)
            assert 0 < omega < previous
            previous = omega
            for risk in [0., .6]:
                def friction(w):
                    return risk+(beta*beta+w*w)*(eta+strength*w**(-p))

                fit = minimize_scalar(
                    lambda logw: np.log(friction(np.exp(logw))),
                    bounds=(-12., 6.), method='bounded',
                    options={'xatol': 1e-9})
                assert fit.success
                np.testing.assert_allclose(np.exp(fit.x), omega, rtol=2e-6)
                bound = variance/(2*friction(omega))
                if eta == 0:
                    pure = variance/(2*(risk+strength*beta**(2*alpha)
                        /(alpha**alpha*(1-alpha)**(1-alpha))))
                    np.testing.assert_allclose(bound, pure, rtol=1e-10)

                fractions = []
                for relative_damping in [.1, .01, .001]:
                    damping = relative_damping*omega

                    def spectrum(w):
                        return (4*damping*omega**2*variance
                            /((omega**2-w*w)**2+4*damping*damping*w*w))

                    edges = [0., max(omega-20*damping, omega*.5),
                             omega, omega+20*damping, np.inf]

                    def integral(fun):
                        return sum(quad(fun, a, b, epsabs=1e-9, limit=300)[0]
                                   for a, b in zip(edges[:-1], edges[1:]))/np.pi

                    np.testing.assert_allclose(integral(spectrum), variance, rtol=1e-7)
                    cost = integral(lambda w: friction(w)*spectrum(w))
                    feasible = variance**2/(2*cost)
                    assert feasible <= bound*(1+1e-7)
                    fractions.append(feasible/bound)
                assert fractions[0] < fractions[1] < fractions[2]
                assert fractions[-1] > .995
    print('PASS: maximal signal with finite local cost and risk, and innovations approximation')


def plot():
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    use_latex_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.8), layout='constrained')
    ax, power = axes[0]
    value_ax, gap_ax = axes[1]
    fig.suptitle(r'Pure impact: optimal speed, predictor value, and information loss', fontsize=11)
    blue, orange, ink = '#3776a3', '#bc7841', '#222222'

    # The left panel is a regime diagram: its vertical positions are categorical.
    ax.axvspan(0, 1, color=blue, alpha=.08)
    ax.axvspan(1, 2, color=orange, alpha=.08)
    ax.plot([0, 1], [1, 1], color=blue, lw=2.2)
    ax.plot([1, 2], [0, 0], color=orange, lw=2.2)
    ax.scatter([0, 1], [1, 1], facecolors='white', edgecolors=blue, zorder=4)
    ax.scatter([1], [0], facecolors='white', edgecolors=orange, zorder=4)
    ax.plot([1, 1], [0, 1], ls='--', color=ink, lw=1.3)
    ax.text(.47, .73, 'Faster signals\nmaximize value', ha='center', color=blue)
    ax.text(1.53, .15, 'Slower signals\nmaximize value', ha='center', color=orange)
    ax.text(1.04, .50, r'All $\theta_s>0$'+'\n'+r'at $\theta_m=\beta$', va='center', fontsize=9)
    ax.set(xlim=(0, 2), ylim=(-.12, 1.12), xticks=[0, .5, 1, 1.5, 2],
           yticks=[0, 1], yticklabels=[r'$\theta_s\to0$', r'$\theta_s\to\infty$'],
           xlabel=r'Impact decay / bleeding $\theta_m/\beta$',
           ylabel='Value-maximizing speed (limiting regimes)',
           title=r'(a) Exponential impact: $\alpha_m=0$')

    alpha = np.linspace(.5001, .9999, 400)
    power.plot(alpha, (1-alpha)/alpha, color=ink, lw=2.2)
    power.scatter([.5, 1], [1, 0], facecolors='white', edgecolors=ink, zorder=4, clip_on=False)
    power.plot([.75, .75, .5], [0, 1/3, 1/3], color=blue, lw=1, ls=':')
    power.scatter([.75], [1/3], color=blue, zorder=4)
    power.text(.77, .36, r'$\alpha_m=3/4$'+'\n'+r'$\theta_s^\star =\beta/3$', color=blue, fontsize=9)
    power.text(.72, .75, r'$\frac{\theta_s^\star}{\beta}=\frac{1-\alpha_m}{\alpha_m}$', fontsize=17)
    power.set(xlim=(.5, 1), ylim=(0, 1.06), xticks=[.5, .6, .7, .8, .9, 1],
              xlabel=r'Impact parameter $\alpha_m$, with $1/2<\alpha_m<1$',
              ylabel=r'Optimal OU speed / bleeding $\theta_s^\star/\beta$',
              title=r'(b) Power-law impact: $\theta_m=0$')
    power.grid(alpha=.15)
    for row in comparison_data():
        theta=np.array(row['theta'])
        causal,ant=np.array(row['causal']),np.array(row['anticipative'])
        color=row['color']
        label=rf'$\alpha_m={row["alpha"]:g},\ \theta_m={row["kappa"]:g}$'
        value_ax.loglog(theta,causal,color=color,label=label)
        value_ax.loglog(theta,ant,color=color,ls='--',lw=1.2)
        alpha,k=row['alpha'],row['kappa']
        if alpha>0 and k<1-alpha:
            optimum=(1-alpha-k)/alpha  # beta=1, fixed predictor variance
            peak=values(optimum,alpha,k,row['gamma'])[0]
            value_ax.scatter([optimum],[peak],s=38,color=color,
                             edgecolors='white',linewidths=.7,zorder=5)
            value_ax.annotate(rf'$\theta_s^\star={optimum:.3g}$',
                              xy=(optimum,peak),xytext=(-65,-65) if k>0 else (15,-42),
                              textcoords='offset points',color=color,fontsize=8,
                              arrowprops={'arrowstyle':'->','color':color,'lw':.8})
        gap_ax.semilogx(theta,(ant-causal)/ant,color=color)
    value_ax.set(xlabel=r'OU speed $\theta_s$',ylabel='Value per unit time',
                 title='(c) Predictor value: causal and anticipative')
    value_ax.legend(frameon=False,fontsize=8,loc='lower left')
    gap_ax.set(xlabel=r'OU speed $\theta_s$',ylabel=r'$(v_{\rm ant}-v^\star)/v_{\rm ant}$',
               ylim=(0,1), title='(d) Fraction of value lost to causality')
    for panel in [value_ax,gap_ax]:panel.grid(alpha=.15)
    save_figure(fig, ROOT/'optimal-speed', dpi=190)
    print('PASS: optimal-speed figure written')


if __name__ == '__main__':
    check()
    check_eta_speed()
    check_maximal_signal()
    plot()
