"""Causal-value supremum over all Matérn speeds and smoothness exponents.

Pure power-law impact, beta = gamma = signal variance = 1, eta = lambda = 0.
Appendix B identifies the supremum over nu_s < 1/2 with the best Gaussian
spectral integral. It is approached as rho=1-nu_s -> infinity and
theta_s/sqrt(rho) -> sigma_star. Finite-nu_s values are checked separately.
"""
from pathlib import Path
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gamma, gammaln, hyperu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_bessel_predictors import BesselCase
from figure_style import save_figure, use_latex_fonts
from plot_value_heatmap import value_row

from paths import ADDITIONAL as ROOT
STEM = ROOT / "max-causal-value-vs-nu-m"


def optimum(nu_m, nu_s=-0.5, order=384):
    """Optimize speed at one finite exponent; this is not the full supremum."""
    log_speed = np.linspace(-22.0, 6.0, 85)
    coarse = value_row(nu_s, np.exp(log_speed), order=order, alpha_m=nu_m)
    index = int(np.argmax(coarse))
    assert 0 < index < len(log_speed) - 1
    fit = minimize_scalar(
        lambda z: -value_row(nu_s, [np.exp(z)], order=order, alpha_m=nu_m)[0],
        bounds=(log_speed[index - 1], log_speed[index + 1]),
        method="bounded", options={"xatol": 1e-9},
    )
    assert fit.success and -fit.fun >= coarse[index] - 1e-11
    return float(np.exp(fit.x)), float(-fit.fun)


def gaussian_value(sigma, nu_m):
    """Half the inverse-friction expectation for density exp(-w²/sigma²)."""
    a = 1.5-nu_m
    return gamma(a)*hyperu(a, a, sigma**-2)/(2*sigma*np.sqrt(np.pi))


def gaussian_optimum(nu_m):
    grid = np.linspace(-18., 6., 81)
    values = np.array([gaussian_value(np.exp(x), nu_m) for x in grid])
    assert np.all(np.isfinite(values)) and np.all(values > 0)
    index = int(np.argmax(values))
    assert 0 < index < len(grid)-1
    fit = minimize_scalar(lambda x: -gaussian_value(np.exp(x), nu_m),
                          bounds=(grid[index-1], grid[index+1]), method="bounded",
                          options={"xatol": 1e-10})
    assert fit.success and -fit.fun >= values[index]-1e-12
    return float(np.exp(fit.x)), float(-fit.fun)


def check_gaussian_limit():
    """Independent FFT projection checks the vanishing negative-lag energy."""
    sigma, limit = gaussian_optimum(.75)
    results = []
    # Long windows resolve the algebraic tail from the power-law market factor.
    for size in [2**19, 2**20]:
        dt = .02
        omega = 2*np.pi*np.fft.fftfreq(size, d=dt)
        sequence = []
        for rho in [3., 33., 513., 2049.]:
            theta = sigma*np.sqrt(rho)
            log_normalization = .5*(np.log(2*np.sqrt(np.pi)) + gammaln(rho)
                                       - gammaln(rho-.5)-np.log(theta))
            factor = np.exp(log_normalization-rho*np.log1p(-1j*omega/theta))
            transformed = factor*(1j*omega)**.25/(1+1j*omega)
            kernel = np.fft.fft(transformed)/(size*dt)
            value = .5*dt*(np.sum(abs(kernel[:size//2])**2)-.5*abs(kernel[0])**2)
            anticipative = .5*np.sum(abs(transformed)**2)/(size*dt)
            assert 0 < value < anticipative < limit
            if rho == 3:
                exact = BesselCase(rho-.5, .75, theta, 1., 0., 1., 1.).frequency_value()
                np.testing.assert_allclose(value, exact, atol=3e-5)
            sequence.append(value)
        assert np.all(np.diff(sequence) > 0) and limit-sequence[-1] < 3e-4
        results.append(sequence)
    np.testing.assert_allclose(results[0], results[1], atol=3e-5)
    print("PASS: Gaussian limit against independent causal FFT projections", flush=True)


def make_data():
    exponents = np.unique(np.r_[np.linspace(.5, .99, 99),
                                1-np.geomspace(.01, .0001, 25), .75])
    scales, values = np.array([gaussian_optimum(m) for m in exponents]).T
    for m in [.5, .6, .75, .9, .99, .9999]:
        sigma, value = gaussian_optimum(m)
        direct = sigma**(2-2*m)/np.sqrt(np.pi)*quad(
            lambda x: x**(2-2*m)*np.exp(-x*x)/(1+(sigma*x)**2),
            0, np.inf, epsabs=1e-11, epsrel=1e-10)[0]
        np.testing.assert_allclose(value, direct, rtol=2e-8)
        assert value < .5*m**m*(1-m)**(1-m)
    for m in [.55, .75, .95]:
        previous = 0.
        for nu_s in [.3, 0., -.5, -1., -2.]:
            speed, value = optimum(m, nu_s, order=768)
            reference = BesselCase(.5-nu_s, m, speed, 1., 0., 1., 1.).frequency_value()
            np.testing.assert_allclose(value, reference, rtol=2e-7)
            assert previous < value < gaussian_optimum(m)[1]
            previous = value
    check_gaussian_limit()
    # The impact endpoints are limits; at nu_m=1 the optimal bandwidth is zero.
    exponents = np.r_[exponents, 1.]
    scales, values = np.r_[scales, 0.], np.r_[values, .5]
    assert np.all(np.diff(values) > 0)
    sigma, value = gaussian_optimum(.75)
    np.testing.assert_allclose(value, .2314366783, atol=2e-9)
    data = dict(nu_m=exponents.tolist(), supremum_causal_value=values.tolist(),
                optimal_gaussian_sigma=scales.tolist(), beta=1., gamma=1.,
                signal_variance=1., eta=0., **{"lambda": 0.}, theta_m=0.,
                signal_family="Full Matérn family: nu_s < 1/2; theta_s > 0",
                smoothness_supremum="nu_s -> -infinity; theta_s/sqrt(1-nu_s) -> sigma_star",
                spectral_limit="exp(-omega^2/sigma^2)/(sqrt(pi)*sigma); causal loss tends to zero",
                impact_domain="1/2 < nu_m < 1; endpoint entries are limits",
                reference=dict(nu_m=.75, gaussian_sigma=sigma, value=value))
    STEM.with_name(STEM.name+"-data").with_suffix(".json").write_text(
        json.dumps(data, indent=2)+"\n")
    print("PASS: Gaussian quadrature, finite-smoothness ordering, and value bounds", flush=True)
    return data


def plot(data):
    use_latex_fonts()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelsize": 12})
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.subplots_adjust(left=.12, right=.965, bottom=.24, top=.84)
    blue = "#286a98"
    x, y = np.asarray(data["nu_m"]), np.asarray(data["supremum_causal_value"])
    ax.plot(x, y, color=blue, linewidth=2.5)
    ax.scatter(x[[0, -1]], y[[0, -1]], s=42, facecolors="white",
               edgecolors=blue, linewidths=1.6, zorder=4)
    ref = data["reference"]
    ax.scatter([.75], [ref["value"]], s=28, color=blue, zorder=4)
    ax.annotate(r"$\nu_m=3/4$: $v=0.231437$", xy=(.75, ref["value"]),
                xytext=(.59, .35), arrowprops={"arrowstyle": "-", "color": ".45", "lw": .8},
                fontsize=11)
    ax.set(xlim=(.495, 1.005), ylim=(0, .525), xticks=np.arange(.5, 1.01, .1),
           yticks=np.arange(0, .51, .1), xlabel=r"Impact exponent $\nu_m$",
           ylabel="Supremum of causal value")
    ax.grid(axis="y", color=".9", linewidth=.7)
    ax.set_axisbelow(True)
    fig.suptitle(r"Maximal causal value in the full Mat\'ern family", y=.96, fontsize=14)
    fig.text(.5, .88, r"Pure power-law impact; optimized over $\theta_s>0$ and $\nu_s<1/2$",
             ha="center", fontsize=10.5)
    fig.text(.5, .105,
             r"$\beta=\gamma=s_\alpha^2=1$, $\lambda=\eta=0$; supremum as $\nu_s\to-\infty$.",
             ha="center", fontsize=10)
    fig.text(.5, .055, "Open circles denote excluded impact-exponent limits.",
             ha="center", fontsize=9.5, color=".35")
    save_figure(fig, STEM, dpi=180)
    plt.close(fig)
    print(json.dumps(ref, indent=2), flush=True)


if __name__ == "__main__":
    plot(make_data())
