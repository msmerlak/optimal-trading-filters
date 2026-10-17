"""Quadrature checks for the initialized pure-power-law trading policy."""

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, gammaincc, hyp1f1

errors = {'history_derivative': [], 'abel_reconstruction': [], 'first_order_condition': [], 'history_tail_mass': []}
for a in [0.1, 0.25, 0.45]:
    for age in [0.2, 2.0]:
        for t in [0.05, 0.5, 3.0]:
            f0 = age**(a-1)/gamma(a)
            derivative_integral = quad(lambda s: (a-1)*(s+age)**(a-2)/gamma(a), 0, t,
                                       weight='alg', wvar=(0,-a), epsabs=1e-11)[0]
            numerical = (f0*t**(-a)+derivative_integral)/gamma(1-a)
            exact = np.sin(np.pi*a)/np.pi * age**a * t**(-a)/(t+age)
            errors['history_derivative'].append(abs(numerical/exact-1))
        mass = quad(lambda x: np.sin(np.pi*a)/np.pi,
                    0, 1, weight='alg', wvar=(-a,a-1), epsabs=1e-11)[0]
        errors['history_tail_mass'].append(abs(mass-1))
    theta, beta, market = 0.8, 0.35, 1.7
    c = theta**a/(market*(theta+beta))
    g_const = market/(2*gamma(2*a)*np.cos(np.pi*a))
    def u_desingularized(s):
        signal = c*hyp1f1(1,1-a,-theta*s)/gamma(1-a)
        history = -1/gamma(1-a) + s**a*np.exp(s)*gammaincc(1-a,s)
        return signal+history
    for t in [0.05,0.5,3.0]:
        z = quad(lambda s: u_desingularized(s)/gamma(a), 0,t,
                 weight='alg',wvar=(-a,a-1),epsabs=2e-10)[0]
        phi = np.exp(t)*gammaincc(a,t)
        errors['abel_reconstruction'].append(abs(phi+z-c*np.exp(-theta*t)))
        # Direct symmetric-impact FOC for deterministic OU signal and past rate e^s.
        h = g_const*quad(lambda x: (t+x)**(2*a-1)*np.exp(-x),0,np.inf,epsabs=2e-10)[0]
        left = g_const*quad(lambda s:u_desingularized(s),0,t,
                            weight='alg',wvar=(-a,2*a-1),epsabs=2e-10)[0]
        right_near = g_const*quad(lambda s:s**(-a)*u_desingularized(s),t,t+1,
                                  weight='alg',wvar=(2*a-1,0),epsabs=2e-10)[0]
        # Avoid overflow in exp(s)*gammaincc for large s by direct history quadrature.
        def rate_far(s):
            signal=c*s**(-a)*hyp1f1(1,1-a,-theta*s)/gamma(1-a)
            history_integral=quad(lambda x:x**a*np.exp(-x)/(s+x),0,np.inf,epsabs=1e-12)[0]
            return signal-np.sin(np.pi*a)/np.pi*s**(-a)*history_integral
        right_far = g_const*quad(lambda s:(s-t)**(2*a-1)*rate_far(s),t+1,np.inf,epsabs=1e-9)[0]
        errors['first_order_condition'].append(abs(h+left+right_near+right_far-np.exp(-theta*t)/(theta+beta)))
for key, values in errors.items():
    print(f'{key}: max error {max(values):.3e}, {len(values)} cases')
    assert max(values)<1e-7

# Check the relative-payoff quadratic penalty independently in physical time.
# A unit perturbation on [0,T] has an explicit symmetric-kernel energy.
for a in [.1, .25, .45]:
    duration = 1.3
    first = duration**(2*a+1)/((2*a+1)*gamma(a+1)**2)
    def squared_tail(t):
        difference = -t**a*np.expm1(a*np.log1p(-duration/t))
        return (difference/gamma(a+1))**2
    norm = first + quad(squared_tail, duration, np.inf,
                        epsabs=1e-9, limit=250)[0]
    kernel_energy = duration**(2*a+1)/(gamma(2*a)*np.cos(np.pi*a)*2*a*(2*a+1))
    np.testing.assert_allclose(norm, kernel_energy, rtol=2e-8)

    theta, coefficient = .8, .6
    def scaled_rate(t):
        return ((coefficient*hyp1f1(1,1-a,-theta*t)-1)/gamma(1-a)
                + t**a*np.exp(t)*gammaincc(1-a,t))
    leading = (coefficient-1)/gamma(1-a)
    # The bounded inherited rate leaves a correction of order t**a.
    for t in [1e-4, 1e-8, 1e-12]:
        assert abs(scaled_rate(t)-leading) < 2*t**a
    t = 1e-10
    matched_rate = ((hyp1f1(1,1-a,-theta*t)-1)*t**(-a)/gamma(1-a)
                    + np.exp(t)*gammaincc(1-a,t))
    np.testing.assert_allclose(matched_rate, 1., atol=2e-5)
print('PASS: relative-payoff energy, initial singularity, and matched-history limit')
