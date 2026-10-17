"""Check the Bessel scale mixture and the value-section comparison example."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import beta, gamma
from check_bessel_predictors import BesselCase, assert_close


def density(nu, cutoff, frequency):
    return (gamma(nu) / (np.sqrt(np.pi) * gamma(nu - 0.5))
            * cutoff ** (2 * nu - 1) / (cutoff**2 + frequency**2)**nu)


def check():
    for nu1, nu2 in [(0.7, 1.3), (1.0, 1.4), (1.2, 1.5), (1.5, 3.), (2.3, 4.1)]:
        for cutoff in [0.3, 2.0]:
            for frequency in [0.0, 0.2, 1.0, 5.0]:
                # Combine sqrt(u) from the density with the beta weight.
                prefactor = gamma(nu2) * cutoff ** (2 * nu2 - 1)
                prefactor /= (np.sqrt(np.pi) * gamma(nu2 - 0.5)
                              * beta(nu1 - 0.5, nu2 - nu1))
                mixture = prefactor * quad(
                    lambda u: (cutoff**2 + u * frequency**2)**(-nu2),
                    0, 1, weight='alg', wvar=(nu1 - 1, nu2 - nu1 - 1),
                    epsabs=1e-11, epsrel=1e-11,
                )[0]
                assert_close(mixture, density(nu1, cutoff, frequency),
                             'Bessel scale mixture', tolerance=2e-10)
    print('PASS: normalized Bessel scale-mixture identity')

    def case(alpha_s, speed):
        return BesselCase(hurst=0.5-alpha_s, alpha=0.75, theta=speed,
                          beta=1.0, kappa=0.0, variance=1.0, strength=1.0)

    results = []
    for alpha_s in [0.3, 0.0, -0.3, -0.4, -0.49, -0.5, -1., -1.3, -2.]:
        optimum = minimize_scalar(
            lambda log_speed: -case(alpha_s, np.exp(log_speed)).frequency_value(),
            bounds=(-4, 2), method='bounded', options={'xatol': 1e-7},
        )
        assert optimum.success
        speed = np.exp(optimum.x)
        value = -optimum.fun
        results.append((alpha_s, speed, value))
        print(f'alpha_s={alpha_s: .2f}: speed={speed:.8f}, value={value:.8f}')
    assert np.all(np.diff([row[2] for row in results]) > 0)
    assert_close(results[1][1], 1/3, 'preferred OU speed', tolerance=2e-6)
    assert_close(results[5][1], 0.65123568, 'nu_s=-1/2 preferred speed', tolerance=2e-6)
    assert_close(results[5][2], 0.1918239162, 'nu_s=-1/2 value', tolerance=2e-8)
    assert_close(results[-1][1], 1.40638231, 'nu_s=-2 preferred speed', tolerance=2e-6)
    assert_close(results[-1][2], 0.2121602964, 'nu_s=-2 value', tolerance=2e-8)
    assert_close(results[3][1], 0.590753, 'smoother predictor rate', tolerance=2e-6)
    assert_close(results[3][2], 0.188103, 'smoother predictor value', tolerance=2e-6)
    fixed = [case(a, .01).frequency_value() for a in [-.4, 0., .3]]
    assert np.all(np.diff(fixed) > 0)
    np.testing.assert_allclose(fixed, [.03649458, .04901480, .07304379], atol=1e-8)
    for index, expected_loss in [(1, .163484), (3, .111618)]:
        a, speed, value = results[index]
        loss = 1-value/case(a, speed).anticipative_closed()
        assert_close(loss, expected_loss, 'causality loss at selected optimum', tolerance=2e-6)
    print('PASS: fixed-rate reversal and information loss at optimized rates')
    series, tail = case(-0.5, results[5][1]).series_value(nterms=1024)
    assert abs(series-results[5][2]) < tail + 2e-9
    coherent = 0.5 * 0.75**0.75 * 0.25**0.25
    assert results[-1][2] < coherent
    print(f'PASS: optimized exponent comparison; coherent bound={coherent:.8f}')


def check_entropy_values():
    """Compare the entropy identities with friction minimization and OU projection."""
    for alpha in [.55, .75, .95]:
        entropy = -alpha*np.log(alpha)-(1-alpha)*np.log1p(-alpha)
        for decay, strength, variance in [(.2, .7, 2.), (1., 1., 1.), (1.7, 2.3, .8)]:
            scale = variance/(2*strength*decay**(2*alpha))

            def friction(omega):
                return strength*(decay**2+omega**2)*omega**(2*alpha-2)

            optimum = minimize_scalar(lambda log_ratio: friction(decay*np.exp(log_ratio)),
                                      bounds=(-8, 8), method='bounded')
            assert optimum.success
            omega_star = decay*np.exp(optimum.x)
            vmax = variance/(2*optimum.fun)
            np.testing.assert_allclose(vmax, scale*np.exp(-entropy), rtol=2e-10)
            np.testing.assert_allclose(decay**2/(decay**2+omega_star**2), alpha, atol=1e-6)
            theta_star = decay*(1-alpha)/alpha
            ou_star = BesselCase(.5, alpha, theta_star, decay, 0., variance,
                                strength).frequency_value()
            np.testing.assert_allclose(ou_star, scale*np.exp(-2*entropy), rtol=2e-8)
            np.testing.assert_allclose(ou_star/vmax, np.exp(-entropy), rtol=2e-8)

            ratios = np.geomspace(.001, 1000, 41)
            for ratio in ratios:
                p = 1/(1+ratio)
                divergence = (alpha*np.log(alpha/p)
                              +(1-alpha)*np.log((1-alpha)/(1-p)))
                sine_value = variance/(2*friction(decay*np.sqrt(ratio)))
                theta = decay*ratio
                ou_value = variance/(2*strength)*theta**(2-2*alpha)/(theta+decay)**2
                np.testing.assert_allclose(sine_value/vmax, np.exp(-divergence), rtol=2e-10)
                np.testing.assert_allclose(ou_value/ou_star, np.exp(-2*divergence), rtol=2e-8)
            for ratio in [.1, 1., 10.]:
                theta = decay*ratio
                p = 1/(1+ratio)
                divergence = (alpha*np.log(alpha/p)
                              +(1-alpha)*np.log((1-alpha)/(1-p)))
                projected = BesselCase(.5, alpha, theta, decay, 0., variance,
                                      strength).frequency_value()
                np.testing.assert_allclose(projected/scale,
                                           np.exp(-2*entropy-2*divergence), rtol=2e-8)
    print('PASS: binary entropy, optimal cost shares, and relative-entropy value penalties')


if __name__ == '__main__':
    check()
    check_entropy_values()
