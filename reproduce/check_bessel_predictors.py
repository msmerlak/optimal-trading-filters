"""Independent integral checks for the manuscript's Bessel predictor formulas.

The checks use smoothness coordinates: hurst = 1/2 - nu_s and nu = 1 - nu_s.
The manuscript uses (nu_s, theta_s) for the signal and (nu_m, theta_m)
for impact. Here theta = theta_s, alpha = nu_m, and kappa = theta_m.
The legacy name hurst allows every positive Matérn smoothness, including >1.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.special import (
    beta as Beta, eval_laguerre, gamma as Gamma, gammaln, hyp2f1, hyperu, zeta,
)


def beta_quadrature(a, b, order=48):
    """Normalized Gauss--Jacobi rule for a Beta(a, b) probability law.

    Eigenvector weights avoid the exponentially large normalization in
    unshifted Jacobi weights when the Laguerre coefficient index is large.
    """
    alpha, beta = b - 1, a - 1
    total = alpha + beta
    j = np.arange(order, dtype=float)
    diagonal = np.empty(order)
    diagonal[0] = (beta - alpha) / (total + 2)
    diagonal[1:] = (
        (beta - alpha) * total
        / ((2 * j[1:] + total) * (2 * j[1:] + total + 2))
    )
    j = j[1:]
    off_diagonal = np.empty(order - 1)
    off_diagonal[0] = 2 / (2 + total) * np.sqrt((1 + alpha) * (1 + beta) / (3 + total))
    off_diagonal[1:] = 2 / (2 * j[1:] + total) * np.sqrt(
        j[1:] * (j[1:] + alpha) * (j[1:] + beta) * (j[1:] + total)
        / ((2 * j[1:] + total - 1) * (2 * j[1:] + total + 1))
    )
    nodes, vectors = eigh_tridiagonal(diagonal, off_diagonal)
    return (nodes + 1) / 2, vectors[0] ** 2


@dataclass(frozen=True)
class BesselCase:
    hurst: float
    alpha: float
    theta: float
    beta: float
    kappa: float
    variance: float = 1.7
    strength: float = 1.3

    @property
    def nu(self):
        return self.hurst + 0.5

    @property
    def amplitude(self):
        return np.sqrt(
            2 * np.sqrt(np.pi) * Gamma(self.nu) / Gamma(self.hurst)
            * self.variance * self.theta ** (2 * self.hurst)
        )

    def psi(self, t):
        return self.amplitude / Gamma(self.nu) * t ** (self.nu - 1) * np.exp(-self.theta * t)

    def spectrum(self, w):
        return self.amplitude**2 / (self.theta**2 + w**2) ** self.nu

    def phi(self, s):
        prefactor = (
            self.amplitude * Gamma(self.nu + self.alpha)
            / (Gamma(self.nu) * Gamma(1 + self.alpha))
            / (self.theta + self.kappa) ** (self.nu + self.alpha)
        )
        # Pfaff's identity keeps the argument bounded at high frequency and
        # avoids SciPy's NaNs for coincident hypergeometric parameters at nu=1.
        return prefactor * (self.theta + self.kappa) / (self.theta + s) * hyp2f1(
            1, 1 - self.nu, 1 + self.alpha,
            (s - self.kappa) / (s + self.theta),
        )

    def projected(self, s):
        return (
            (self.kappa - s) * self.phi(s)
            - (self.kappa - self.beta) * self.phi(self.beta)
        ) / (np.sqrt(self.strength) * (self.beta - s))

    def time_auxiliary(self, t):
        # The Tricomi expression evaluates the lag integral independently of Phi.
        if self.theta * t > 500:
            return 0.0
        if self.alpha == 0:
            return self.psi(t)
        return (
            self.amplitude / Gamma(self.nu) * t ** (self.alpha + self.nu - 1)
            * np.exp(-self.theta * t)
            * hyperu(self.alpha, self.alpha + self.nu, (self.theta + self.kappa) * t)
        )

    def time_projected(self, t):
        tail = quad(
            lambda u: np.exp(-self.beta * u) * self.time_auxiliary(t + u),
            0, np.inf, epsabs=2e-9,
        )[0]
        return (
            self.time_auxiliary(t) + (self.kappa - self.beta) * tail
        ) / np.sqrt(self.strength)

    def frequency_value(self):
        return quad(
            lambda w: abs(self.projected(-1j * w)) ** 2,
            0, np.inf, epsabs=2e-9, limit=200,
        )[0] / (2 * np.pi)

    def time_value(self):
        return 0.5 * quad(
            lambda t: self.time_projected(t) ** 2,
            0, np.inf, epsabs=2e-8, limit=200,
        )[0]

    @property
    def series_prefactor(self):
        return (
            self.amplitude**2 / (2 * self.strength) * (2 * self.theta) ** (1 - 2 * self.nu)
            * (self.theta + self.kappa) ** (2 - 2 * self.alpha)
            / (self.theta + self.beta) ** 2
        )

    def laguerre_coefficients(self, nterms=512, order=48):
        """Dimensionless Appell coefficients, evaluated by Euler integrals."""
        if not 0.5 < self.nu < 2:
            raise ValueError("This ancillary Euler representation requires 1/2 < nu < 2; "
                             "use frequency_value for smoother predictors.")
        if nterms < 2:
            raise ValueError("At least two terms are needed for the truncation bound.")
        coefficients = np.zeros(nterms)
        if self.nu == 1:
            coefficients[0] = 1
            return coefficients
        x = (self.kappa - self.theta) / (self.kappa + self.theta)
        y = (self.beta - self.theta) / (self.beta + self.theta)
        p = self.nu + self.alpha
        sine_factor = np.sin(np.pi * self.nu) / np.pi

        def log_weight(t):
            return (1 - self.alpha) * np.log1p(-x * t) - np.log1p(-y * t)

        # Subtract the endpoint value to continue the n=0 Euler integral
        # through nu=1. The remaining weight is integrable for nu<2.
        def regularized(t):
            return np.expm1(log_weight(t)) / t if t else y - (1 - self.alpha) * x

        coefficients[0] = Gamma(p) / (Gamma(self.nu) * Gamma(1 + self.alpha))
        coefficients[0] += sine_factor * quad(
            regularized, 0, 1, weight="alg", wvar=(1 - self.nu, p - 1), epsabs=1e-11,
        )[0]
        for n in range(1, nterms):
            nodes, weights = beta_quadrature(n + 1 - self.nu, p, order)
            mean = np.dot(weights, np.exp(log_weight(nodes)))
            coefficients[n] = sine_factor * np.exp(
                gammaln(n + 1 - self.nu) + gammaln(p) - gammaln(n + 1 + self.alpha)
            ) * mean
        return coefficients

    def series_value(self, nterms=512, order=48):
        """Partial sum and analytic truncation bound (excluding roundoff)."""
        coefficients = self.laguerre_coefficients(nterms, order)
        partial = self.series_prefactor * np.dot(coefficients, coefficients)
        if self.nu == 1:
            return partial, 0.0
        x = (self.kappa - self.theta) / (self.kappa + self.theta)
        y = (self.beta - self.theta) / (self.beta + self.theta)
        p = self.nu + self.alpha
        bound_weight = max(1, (1 - x) ** (1 - self.alpha)) / min(1, 1 - y)
        tail = self.series_prefactor * (
            np.sin(np.pi * self.nu) / np.pi * Gamma(p) * bound_weight
        ) ** 2 * zeta(2 * p, nterms - self.nu)
        return partial, tail

    def anticipative_closed(self):
        """Appell F1 value; its power-law boundary reduces to Gauss 2F1."""
        if self.kappa == 0:
            return (
                self.variance / (2 * self.strength) * self.theta ** (2 - 2 * self.alpha)
                / self.beta**2 * Beta(1.5 - self.alpha, self.hurst + self.alpha)
                / Beta(0.5, self.hurst)
                * hyp2f1(1, 1.5 - self.alpha, self.hurst + 1.5, 1 - self.theta**2 / self.beta**2)
            )
        x, y = 1 - self.theta**2 / self.kappa**2, 1 - self.theta**2 / self.beta**2
        euler_integral = quad(
            lambda t: (1 - x * t) ** (1 - self.alpha) / (1 - y * t),
            0, 1, weight="alg", wvar=(-0.5, self.hurst + self.alpha - 1), epsabs=1e-11,
        )[0]
        return (
            self.variance / (2 * self.strength) * self.kappa ** (2 - 2 * self.alpha)
            / self.beta**2 * euler_integral / Beta(0.5, self.hurst)
        )


def assert_close(actual, expected, name, tolerance=2e-7):
    if not np.all(np.isclose(actual, expected, rtol=tolerance, atol=tolerance)):
        raise AssertionError(f"{name}: {actual!r} != {expected!r}")


def check():
    check_causal_signs()
    check_smooth_predictors()
    for hurst in [0.2, 0.5, 0.8]:
        case = BesselCase(hurst, 0.75, 0.8, 1.1, 0.0)
        variance_time = quad(lambda t: case.psi(t) ** 2, 0, np.inf)[0]
        variance_frequency = quad(case.spectrum, 0, np.inf)[0] / np.pi
        assert_close(variance_time, case.variance, "innovations normalization")
        assert_close(variance_frequency, case.variance, "spectral normalization")
        for t in [0.03, 0.4, 2.0]:
            direct = quad(
                lambda u: u ** (case.alpha - 1) * np.exp(-case.kappa * u)
                / Gamma(case.alpha) * case.psi(t + u),
                0, np.inf, epsabs=2e-9,
            )[0]
            assert_close(case.time_auxiliary(t), direct, "Tricomi lag integral")
        for s in [0.1, 1.5, 0.3 + 1j]:
            def integrand(t):
                return np.exp(-s * t) * case.time_auxiliary(t)
            direct = quad(lambda t: integrand(t).real, 0, np.inf)[0]
            direct += 1j * quad(lambda t: integrand(t).imag, 0, np.inf)[0]
            assert_close(case.phi(s), direct, "hypergeometric Laplace transform")
    print("PASS: variance normalization and independent projection integrals")

    for alpha, kappa in [(0.0, 0.7), (0.3, 0.5), (0.75, 0.0)]:
        case = BesselCase(0.5, alpha, 0.4, 1.1, kappa)
        for s in [0.2, 0.3 + 1j, -2j]:
            expected = (
                case.amplitude * (case.theta + kappa) ** (1 - alpha)
                / (np.sqrt(case.strength) * (case.theta + case.beta) * (s + case.theta))
            )
            assert_close(case.projected(s), expected, "OU projected transfer", 1e-10)
        expected_value = (
            case.variance / (2 * case.strength)
            * (case.theta + kappa) ** (2 - 2 * alpha) / (case.theta + case.beta) ** 2
        )
        assert_close(case.frequency_value(), expected_value, "OU value", 1e-9)
    print("PASS: OU endpoint for exponential, tempered, and power-law impact")

    for hurst, theta, beta, kappa in [
        (0.2, 0.4, 1.3, 0.8), (0.5, 0.7, 0.2, 1.4),
        (0.8, 1.2, 0.5, 0.9), (0.9, 0.4, 1.2, 1.2),
    ]:
        case = BesselCase(hurst, 0.0, theta, beta, kappa)
        r, k = theta / beta, kappa / beta
        c_h = np.sqrt(np.pi) * Gamma(case.nu) / Gamma(hurst)
        t_h = hurst / case.nu * hyp2f1(1, 0.5, case.nu + 1, 1 - r**2)
        anticipative = case.variance / (2 * case.strength) * (1 + (k**2 - 1) * t_h)
        loss = (
            case.variance / (2 * case.strength) * c_h * (k - 1) ** 2
            * r ** (2 * hurst) / (1 + r) ** (2 * hurst + 1)
        )
        direct_ant = quad(
            lambda w: case.spectrum(w) * (kappa**2 + w**2) / (beta**2 + w**2),
            0, np.inf, epsabs=2e-9,
        )[0] / (2 * np.pi * case.strength)
        assert_close(anticipative, direct_ant, "exponential anticipative value")
        assert_close(anticipative - loss, case.frequency_value(), "closed causal value")
        assert_close(anticipative - loss, case.time_value(), "time-domain causal value")
    print("PASS: closed exponential value and causality loss, including matched rates")

    for hurst, alpha, theta, beta, kappa in [
        (0.2, 0.7, 0.8, 1.1, 0.0), (0.8, 0.8, 1.2, 0.5, 0.3),
        (0.5, 0.75, 0.4, 1.0, 0.0),
    ]:
        case = BesselCase(hurst, alpha, theta, beta, kappa)
        assert_close(case.frequency_value(), case.time_value(), "general Bessel value")
    print("PASS: independent time/frequency values for fractional Bessel predictors")

    cases = [
        BesselCase(0.2, 0.7, 0.8, 1.1, 0.0),
        BesselCase(0.8, 0.8, 1.2, 0.5, 0.3),
        BesselCase(0.5, 0.75, 0.4, 1.0, 0.0),
        BesselCase(0.2, 0.1, 0.8, 0.4, 0.6),
        BesselCase(0.8, 0.0, 0.7, 0.2, 1.4),
        BesselCase(0.4, 0.6, 0.7, 0.7, 0.7),
    ]
    for case in cases:
        coefficients = case.laguerre_coefficients(512)
        finer = case.laguerre_coefficients(512, order=64)
        assert_close(coefficients, finer, "Jacobi quadrature convergence", 1e-10)
        for n in range(3):
            direct_coefficient = quad(
                lambda t: np.sqrt(2 * case.theta) * np.exp(-case.theta * t)
                * eval_laguerre(n, 2 * case.theta * t) * case.time_projected(t),
                0, np.inf, epsabs=1e-8,
            )[0]
            assert_close(
                np.sqrt(2 * case.series_prefactor) * coefficients[n],
                direct_coefficient, "Laguerre coefficient from time-domain kernel",
            )
        partial, tail = case.series_value(512)
        value = case.frequency_value()
        if not partial - 1e-9 <= value <= partial + tail + 1e-9:
            raise AssertionError(f"Value {value} outside series bounds {(partial, partial + tail)}")
        shorter, _ = case.series_value(128)
        if partial < shorter - 1e-12:
            raise AssertionError("The nonnegative value series must increase with the term count.")
        direct_ant = quad(
            lambda w: case.spectrum(w) * (case.kappa**2 + w**2) ** (1 - case.alpha)
            / (case.beta**2 + w**2), 0, np.inf, epsabs=1e-9,
        )[0] / (2 * np.pi * case.strength)
        assert_close(case.anticipative_closed(), direct_ant, "generic anticipative Appell value")
        if case.theta == case.kappa == case.beta:
            # At x=y=0 the coefficient ratio gives the stated 3F2 series.
            term = Gamma(case.nu + case.alpha) / (Gamma(case.nu) * Gamma(1 + case.alpha))
            for n, coefficient in enumerate(coefficients):
                assert_close(coefficient, term, "matched-rate 3F2 coefficient", 1e-11)
                term *= (n + 1 - case.nu) / (n + 1 + case.alpha)
    print("PASS: generic Appell value series, truncation bounds, and matched-rate 3F2 reduction")
    print("PASS: generic anticipative Appell value and its power-law limit")


def check_smooth_predictors():
    """Independent time and spectral integrals beyond the former roughness range."""
    for smoothness, market, cutoff in [(1., .75, 0.), (1.8, .75, 0.),
                                       (2.5, .4, .3), (3.2, 0., .5)]:
        case = BesselCase(smoothness, market, .8, 1.1, cutoff)
        variance = quad(case.spectrum, 0, np.inf)[0]/np.pi
        assert_close(variance, case.variance, "smooth predictor normalization")
        assert_close(case.frequency_value(), case.time_value(),
                     "smooth predictor time/frequency value", 2e-7)
    print("PASS: differentiable Matérn predictors, normalization and independent value integrals")


def check_causal_signs():
    """Check complex projection against a Cauchy integral, retaining phase.

    Fourier transforms use exp(+i*w*t); projected(s) uses exp(-s*t).
    The upper-half-plane Cauchy projection independently selects positive lags.
    """
    for hurst in [0.2, 0.5, 0.9]:
        for alpha, kappa in [(0.0, 0.7), (0.75, 0.0), (0.3, 0.5)]:
            case = BesselCase(hurst, alpha, 0.4, 1.1, kappa)
            for z in [0.6 + 0.8j, -0.9 + 0.3j]:
                def integrand(w):
                    psi = case.amplitude / (case.theta - 1j * w) ** case.nu
                    f_minus = (
                        np.sqrt(case.strength) * (case.beta + 1j * w)
                        / (kappa + 1j * w) ** (1 - alpha)
                    )
                    return psi / f_minus / (w - z) / (2j * np.pi)

                direct = sum(
                    quad(lambda w: integrand(w).real, lo, hi,
                         epsabs=1e-10, limit=200)[0]
                    + 1j * quad(lambda w: integrand(w).imag, lo, hi,
                                epsabs=1e-10, limit=200)[0]
                    for lo, hi in [(-np.inf, 0), (0, np.inf)]
                )
                assert_close(case.projected(-1j * z), direct,
                             "complex causal Cauchy projection", 2e-8)
                # Swapping the denominator to f_plus makes the entire product
                # causal; its projection is itself. Ensure this error is caught.
                f_plus = (
                    np.sqrt(case.strength) * (case.beta - 1j * z)
                    / (kappa - 1j * z) ** (1 - alpha)
                )
                swapped = case.amplitude / (case.theta - 1j * z) ** case.nu / f_plus
                if np.isclose(direct, swapped, rtol=1e-4, atol=1e-4):
                    raise AssertionError("Sign audit cannot distinguish swapped factors")
    print("PASS: causal/anticausal signs and complex phase across all four cases")


if __name__ == "__main__":
    check()
