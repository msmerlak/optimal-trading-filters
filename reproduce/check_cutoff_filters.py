"""Independent checks for the explicitly factorable execution-cost cutoff."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import factorial, gamma, poch


def complex_quad(fun, lo, hi):
    return (quad(lambda x: fun(x).real, lo, hi, epsabs=2e-10, limit=250)[0]
            + 1j*quad(lambda x: fun(x).imag, lo, hi, epsabs=2e-10, limit=250)[0])


def check():
    # The transient kernel is a positive mixture, including the untempered case.
    for p, lower in [(.25, 0.), (.25, .5), (.75, .5)]:
        upper, eta = 3., .2
        for w in [.1, 1., 10.]:
            integral = quad(lambda s: 1/(s+w*w), lower**2, upper**2,
                            weight='alg', wvar=(-p, p), epsabs=1e-11)[0]
            mixture = eta*np.sin(np.pi*p)/np.pi*integral
            exact = eta*(((upper**2+w*w)/(lower**2+w*w))**p-1)
            np.testing.assert_allclose(mixture, exact, rtol=1e-9)
    print('PASS: positive transient-kernel mixture')

    # Compare two independent evaluations of the projection, including rough signals.
    for alpha_m, lower in [(0., .5), (.75, 0.), (.4, .3)]:
        p, upper, eta, beta, theta = 1-alpha_m, 7., .03, .2, .7
        def factor(z):
            return np.sqrt(eta)*(beta-1j*z)*((upper-1j*z)/(lower-1j*z))**p
        for alpha_s in [-2.3, -2., -1., -.5, -.4, 0., .3]:
            psi = lambda w: (theta-1j*w)**(alpha_s-1)
            for w in [.1, 1., 10.]:
                def G(x):
                    if lower == 0 and x == 0:
                        return 0j
                    return psi(x)/np.conj(factor(x))
                paired = lambda t: (G(w+t)-G(w-t))/t
                pv = complex_quad(paired, 0, w)+complex_quad(paired, w, np.inf)
                direct = 1/(2*abs(factor(w))**2)+pv/(2j*np.pi*factor(w)*psi(w))
                n = max(1, int(np.ceil(1-alpha_s)))
                def derivative(r):
                    # Leibniz's rule in Taylor coefficients; no numerical differentiation.
                    coefficients = np.r_[1.+0j, np.zeros(n)]
                    orders = np.arange(n+1)
                    for power, shift in [(p, lower), (-p, upper), (-1, beta), (-1, -1j*w)]:
                        terms = ((-1.)**orders*poch(-power, orders)
                                 / factorial(orders)/(r+shift)**orders)
                        coefficients = np.convolve(coefficients, terms)[:n+1]
                    h = 1/(factor(1j*r)*(r-1j*w))
                    return h*factorial(n)*coefficients[n]
                def mixture(y):
                    x = np.exp(y)
                    r = theta+x
                    return x**(alpha_s+n)*derivative(r)
                evaluated = ((-1.)**n*complex_quad(mixture, -50, 50)
                             /(gamma(1-alpha_s)*gamma(n+alpha_s)*factor(w)*psi(w)))
                np.testing.assert_allclose(direct, evaluated, rtol=2e-7, atol=2e-9)
                if alpha_s == 0:
                    np.testing.assert_allclose(direct, 1/(factor(1j*theta)*factor(w)), rtol=2e-7)
        print('PASS: direct Cauchy vs mixture and OU, alpha_m=', alpha_m)

    # Check the finite-cutoff value and optimal speed against numerical maximization.
    alpha, beta, strength = .75, 1., 1.
    previous = 0.
    for upper in [.1, 1., 10., 1e4]:
        p = 1-alpha
        eta = strength/upper**(2*p)
        value = lambda t: .5/(eta*(beta+t)**2)*(t/(upper+t))**(2*p)
        root = 2*p*beta*upper/(np.sqrt(alpha**2*upper**2+4*p*beta*upper)+alpha*upper)
        optimum = np.exp(minimize_scalar(lambda x: -value(np.exp(x)), bounds=(-12, 3), method='bounded',
                                         options={'xatol': 1e-10}).x)
        np.testing.assert_allclose(root, optimum, rtol=1e-6)
        assert previous < root < p*beta/alpha
        previous = root
        for theta in [.01, 1., 100.]:
            pure = .5/strength*theta**(2*p)/(beta+theta)**2
            np.testing.assert_allclose(value(theta), pure*(1+theta/upper)**(-2*p), rtol=1e-13)
    print('PASS: finite-cutoff value correction and optimal speed')


def check_conventional_holdings():
    """Independent spectral objective for the risk-controlled OU benchmark."""
    for theta, eta, risk, variance in [(.3, .7, .2, 1.4), (2., 1.3, 3., .6)]:
        b = np.sqrt(risk/eta)
        spectrum = lambda w: 2*theta*variance/(theta**2+w**2)
        transfer = lambda w: 1/(eta*(theta+b)*(b-1j*w))
        gain = quad(lambda w: transfer(w).real*spectrum(w)/np.pi,
                    0, np.inf, epsabs=1e-11)[0]
        cost = quad(lambda w: (risk+eta*w*w)*abs(transfer(w))**2*spectrum(w)/(2*np.pi),
                    0, np.inf, epsabs=1e-11)[0]
        value = variance/(2*eta*(theta+b)**2)
        np.testing.assert_allclose([gain-cost, cost, gain/2], value, rtol=1e-9)
    print('PASS: conventional holdings benchmark against spectral gain and cost')


def check_tail_cancellation():
    """Regression: the leading forecast coefficient can vanish at allowed parameters."""
    alpha_s, theta, beta, upper, lower = -1/3, 1., 1., 15., 1/15
    rates = np.array([beta, upper])
    weights = np.array([(lower-beta)/(upper-beta), (upper-lower)/(upper-beta)])
    psi_rates = (theta+rates)**(alpha_s-1)
    np.testing.assert_allclose(weights @ psi_rates, 0, atol=1e-15)
    coefficient = 14/15*2**(-4/3)
    def transfer(w):
        psi = (theta-1j*w)**(alpha_s-1)
        q = np.sum(weights*(psi-psi_rates)/(rates+1j*w))
        return (lower-1j*w)*q/((beta-1j*w)*(upper-1j*w)*psi)
    omega = np.array([1e6, 1e8])
    values = np.array([transfer(w) for w in omega])
    slope = np.diff(np.log(abs(values)))/np.diff(np.log(omega))
    np.testing.assert_allclose(slope, -5/3, atol=.01)
    np.testing.assert_allclose(values[-1]*(-1j*omega[-1])**(5/3), coefficient,
                               rtol=.01)
    # A fully predictable signal can have small value as friction rises.
    frequency = np.array([1e2, 1e3, 1e4])
    friction = (1+frequency**2)*frequency**(-.5)
    value = .5/friction
    assert np.all(np.diff(value) < 0) and value[-1] < 1e-5
    print('PASS: cancellation tail and perfectly predictable high-friction signal values')


if __name__ == '__main__':
    check()
    check_conventional_holdings()
    check_tail_cancellation()
