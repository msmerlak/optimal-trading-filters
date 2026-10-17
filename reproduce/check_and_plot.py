"""Bessel-kernel checks and the manuscript figure; no manuscript formulas imported."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gamma, kv, hyp1f1
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figure_style import use_latex_fonts, save_figure

from paths import ADDITIONAL as ROOT

def impact(w,alpha,k):
    return (k*k+np.asarray(w,dtype=float)**2)**(alpha-1)

def kernel(t,alpha,k):
    if k == 0:
        if not .5 < alpha < 1:
            raise ValueError('The zero-cutoff kernel requires 1/2 < alpha < 1')
        if t == 0:
            return np.inf
        return gamma(2*alpha-1)*np.sin(np.pi*alpha)/np.pi*t**(1-2*alpha)
    if t == 0:
        return (gamma(.5-alpha)*k**(2*alpha-1)/(2*np.sqrt(np.pi)*gamma(1-alpha))
                if alpha < .5 else np.inf)
    return (t/(2*k))**(.5-alpha)*kv(.5-alpha,k*t)/(np.sqrt(np.pi)*gamma(1-alpha))

def symbol(w,alpha,k,strength=1,beta=1,eta=0,risk=0):
    return risk+(beta*beta+np.asarray(w)**2)*(eta+strength*impact(w,alpha,k))

def values(theta,alpha,k,strength=1,beta=1,eta=0,risk=0):
    n=lambda w:symbol(w,alpha,k,strength,beta,eta,risk)
    points=sorted(set(np.arctan(v/theta) for v in [k,beta] if v > 0))
    lp=quad(lambda t:np.log(n(theta*np.tan(t))),0,np.pi/2,
            epsabs=2e-9,epsrel=2e-9,limit=200,points=points)[0]/np.pi
    ant=quad(lambda t:1/n(theta*np.tan(t)),0,np.pi/2,
             epsabs=2e-9,epsrel=2e-9,limit=200,points=points)[0]/np.pi
    return .5*np.exp(-2*lp),ant

def check_local_cost_factor():
    """Compare the branch-cut factor with independent spectral factorization."""
    def integrate_complex(f, lower):
        return (quad(lambda r: f(r).real, lower, np.inf, epsabs=1e-10)[0]
                + 1j*quad(lambda r: f(r).imag, lower, np.inf, epsabs=1e-10)[0])

    strength, beta, eta = .7, 1.2, .4
    for alpha, k in [(.8, 0), (.8, .3), (.5, .3), (.2, .3), (.01, .3), (0., .3)]:
        for z in [.7, .8+1.3j]:
            spectral = integrate_complex(
                lambda w: z/np.pi*np.log1p(strength/eta*(k*k+w*w)**(alpha-1))
                /(z*z+w*w), 0)
            if alpha == 0:
                branch = np.log((z+np.sqrt(k*k+strength/eta))/(z+k))
            else:
                phase = lambda r: np.arctan2(
                    strength*np.sin(np.pi*alpha),
                    eta*(r*r-k*k)**(1-alpha)-strength*np.cos(np.pi*alpha))
                branch = integrate_complex(lambda r: phase(r)/(r+z)/np.pi, k)
            np.testing.assert_allclose(branch, spectral, rtol=1e-8, atol=1e-9)
            if np.isreal(z):
                B = np.sqrt(eta)*(z+beta)*np.exp(branch)
                np.testing.assert_allclose(.5/B**2,
                    values(z, alpha, k, strength, beta, eta)[0], rtol=1e-8)
    print('PASS: local-cost Bessel factor, exponential endpoint, and OU value')


def check_risk_factor():
    """Check the risk-dependent phase against the original log-spectrum integral."""
    eta, strength, risk = .4, .7, .6
    cases = [(.8,.3,1.2), (.2,.3,1.2), (.6,1.2,.3), (.2,1.2,.3),
             (.7,0,1.2), (.3,1.2,0), (.5,.7,.7), (0.,.3,1.2), (0.,1.2,0)]
    for alpha, k, beta in cases:
        def integrate(f, edges):
            return sum(quad(lambda r: f(r).real, lo, hi, epsabs=1e-9, limit=200)[0]
                       +1j*quad(lambda r: f(r).imag, lo, hi, epsabs=1e-9, limit=200)[0]
                       for lo, hi in zip(edges[:-1], edges[1:]))
        def phase(r):
            real = eta+risk/(beta*beta-r*r)
            if r < k:
                return np.pi if real+strength*(k*k-r*r)**(alpha-1) < 0 else 0.
            return np.angle(real+strength*np.exp(1j*np.pi*(1-alpha))*(r*r-k*k)**(alpha-1))
        edges = [0, k, beta]
        if beta < k:
            edges.append(brentq(lambda r: eta+risk/(beta*beta-r*r)
                               +strength*(k*k-r*r)**(alpha-1), beta+1e-10, k-1e-10))
        edges = sorted(set(edges))+[np.inf]
        for z in [.7, .8+1.3j]:
            spectral = integrate(lambda w: z/np.pi*np.log(
                (eta+risk/(beta*beta+w*w)+strength*(k*k+w*w)**(alpha-1))/eta)
                /(z*z+w*w), [0, np.inf])
            if alpha == 0:
                total = beta*beta+k*k+(risk+strength)/eta
                product = beta*beta*k*k+(risk*k*k+strength*beta*beta)/eta
                roots = np.sqrt(np.roots([1, -total, product]))
                branch = np.log((z+roots[0])*(z+roots[1])/((z+k)*(z+beta)))
            else:
                branch = integrate(lambda r: phase(r)/(r+z)/np.pi, edges)
            np.testing.assert_allclose(branch, spectral, rtol=2e-8, atol=2e-9)
            if np.isreal(z):
                B = np.sqrt(eta)*(z+beta)*np.exp(branch)
                np.testing.assert_allclose(.5/B**2,
                    values(z, alpha, k, strength, beta, eta, risk)[0], rtol=2e-8)
    print('PASS: risk-dependent Bessel phase, exponential factor, and OU value')


def check_fractional_operations():
    """Time integrals independently verify the fractional policy multipliers."""
    for alpha in [.55,.75,.95]:
        for beta in [.3,1.,2.]:
            def weight(t):
                return (t**(alpha-1)-beta*t**alpha/alpha
                        *hyp1f1(1,alpha+1,-beta*t))/gamma(alpha)
            for z in [.2,1.,3.]:
                derivative=(1-alpha)/gamma(alpha)*quad(
                    lambda s:-np.expm1(-z*s)/s**(2-alpha),
                    0,np.inf,epsabs=1e-9)[0]
                integral=quad(lambda s:s**(alpha-1)*np.exp(-z*s),
                              0,np.inf,epsabs=1e-9)[0]/gamma(alpha)
                np.testing.assert_allclose(derivative,z**(1-alpha),rtol=1e-7)
                np.testing.assert_allclose(integral*z/(z+beta),
                                           derivative/(z+beta),rtol=1e-7)
                laplace=quad(lambda s:np.exp(-z*s)*weight(s),
                             0,np.inf,epsabs=1e-8)[0]
                np.testing.assert_allclose(laplace,z**(1-alpha)/(z+beta),
                                           rtol=1e-6,atol=1e-8)
            t=10000/beta
            step=t**alpha/gamma(alpha+1)*hyp1f1(1,alpha+1,-beta*t)
            np.testing.assert_allclose(step,t**(alpha-1)/(beta*gamma(alpha)),rtol=1e-4)
            np.testing.assert_allclose(weight(t),
                -(1-alpha)*t**(alpha-2)/(beta*gamma(alpha)),rtol=5e-4)
    print('PASS: fractional derivative/integral identity, position kernel, and step/tail asymptotics')


def check_exponential_zero_bleeding():
    """Check absolute values and the stationary supremum as bleeding vanishes."""
    for theta, k, strength in [(.4, 1.3, .7), (1.2, .3, 2.)]:
        limit = (theta+k)**2/(2*strength*theta**2)
        for relative_beta in [1., .1, .01, .001]:
            beta = theta*relative_beta
            causal, ant = values(theta, 0., k, strength, beta)
            np.testing.assert_allclose(causal,
                (theta+k)**2/(2*strength*(theta+beta)**2), rtol=2e-9)
            np.testing.assert_allclose(ant,
                (k*k+beta*theta)/(2*strength*beta*(theta+beta)), rtol=2e-9)

        # At beta=0, write y=sqrt(gamma)*D/(D+kappa)*pi.
        # The OU forecast implies E[mu*pi]=(theta+kappa)/(sqrt(gamma)*theta)
        # *E[mu*y], so completing the square bounds value by `limit`.
        # Stable filters pi=C*(D+kappa)/(D+epsilon)*mu approach this bound;
        # their position variance diverges as epsilon goes to zero.
        previous = 0.
        previous_variance = 0.
        for relative_epsilon in [.1, .01, .001]:
            epsilon = theta*relative_epsilon
            coefficient = (theta+k)/(strength*theta)
            def transfer(w):
                return coefficient*(k-1j*w)/(epsilon-1j*w)
            def expectation(integrand):
                # S_mu(w) dw/pi = (2/pi) dt under w=theta*tan(t).
                return 2/np.pi*quad(
                    lambda t: integrand(theta*np.tan(t)), 0, np.pi/2,
                    points=[np.arctan(epsilon/theta)], epsabs=1e-9,
                    epsrel=1e-10, limit=200)[0]
            gain = expectation(lambda w: transfer(w).real)
            cost = .5*expectation(lambda w:
                symbol(w, 0., k, strength, beta=0.)*abs(transfer(w))**2)
            position_variance = expectation(lambda w: abs(transfer(w))**2)
            value = gain-cost
            np.testing.assert_allclose(value, limit*theta/(theta+epsilon), rtol=2e-9)
            assert previous < value < limit
            assert position_variance > previous_variance
            previous, previous_variance = value, position_variance

            # Extra causal smoothing makes the trading rate square integrable.
            # Its independent gain-minus-cost approaches the same value.
            cutoff = max(theta, k)*1e5
            def smooth(w):
                return transfer(w)*cutoff/(cutoff-1j*w)
            smooth_value = expectation(lambda w: smooth(w).real)-.5*expectation(
                lambda w: symbol(w, 0., k, strength, beta=0.)*abs(smooth(w))**2)
            np.testing.assert_allclose(smooth_value, value, rtol=1e-4)
    print('PASS: exponential absolute values, zero-bleeding limit, and feasible stationary approximation')


def check():
    check_exponential_zero_bleeding()
    check_local_cost_factor()
    check_risk_factor()
    check_fractional_operations()
    for alpha in [.8,.6,.5,.3,0.,-.25,-1.]:
        for k in [.3,1.2]:
            for w in [.1,1.,3.]:
                direct=2*quad(lambda t:kernel(t,alpha,k)*np.cos(w*t),
                              0,np.inf,epsabs=2e-8,limit=700)[0]
                np.testing.assert_allclose(impact(w,alpha,k),direct,rtol=3e-7,atol=2e-8)
            if alpha > 0:
                for t in [.2,1.,3.]:
                    f=lambda x:np.exp(-(k+x)*t)*(2*k+x)**(alpha-1)
                    mixture=np.sin(np.pi*alpha)/np.pi*(
                        quad(f,0,1,weight='alg',wvar=(alpha-1,0))[0]
                        +quad(lambda x:f(x)*x**(alpha-1),1,np.inf)[0])
                    np.testing.assert_allclose(kernel(t,alpha,k),mixture,rtol=2e-7)
            elif alpha == 0:
                np.testing.assert_allclose(kernel(1,alpha,k),np.exp(-k)/(2*k))
            else:
                # Verify the causal autocorrelation independently in the newly
                # admitted range, where no positive exponential mixture is used.
                for t in [.2, 1., 3.]:
                    direct = quad(lambda u: u**(-alpha)*(u+t)**(-alpha)
                                  *np.exp(-k*(2*u+t))/gamma(1-alpha)**2,
                                  0, np.inf, epsabs=1e-10)[0]
                    np.testing.assert_allclose(kernel(t,alpha,k),direct,rtol=1e-8)
    for alpha in [.8,.65]:
        np.testing.assert_allclose(kernel(1,alpha,1e-30),kernel(1,alpha,0),rtol=1e-7)
    print('PASS: Bessel spectrum, exponential mixture, and kernel limits')
    for theta in [.08,.4,1.,4.,15.]:
        for alpha in [.8,.6,.3,0.]:
            for k in [.3,2.]:
                strength,beta=.7,1.3
                causal,ant=values(theta,alpha,k,strength,beta)
                exact=(theta+k)**(2-2*alpha)/(2*strength*(theta+beta)**2)
                np.testing.assert_allclose(causal,exact,rtol=2e-9)
                z=.4-1.1j
                B=np.exp(z/np.pi*quad(lambda w:np.real(np.log(symbol(w,alpha,k,strength,beta))/(z*z+w*w)),0,np.inf)[0]
                         +1j*z/np.pi*quad(lambda w:np.imag(np.log(symbol(w,alpha,k,strength,beta))/(z*z+w*w)),0,np.inf)[0])
                np.testing.assert_allclose(B,np.sqrt(strength)*(z+beta)/(z+k)**(1-alpha),rtol=1e-8)
                if alpha == 0:
                    ratio=beta*(k+theta)**2/((beta+theta)*(k*k+beta*theta))
                    np.testing.assert_allclose(causal/ant,ratio,rtol=2e-9)
                    risk=.4
                    A=risk+strength
                    m=np.sqrt((risk*k*k+strength*beta*beta)/A)
                    np.testing.assert_allclose(values(theta,alpha,k,strength,beta,0,risk)[0],
                                               (theta+k)**2/(2*A*(theta+m)**2),rtol=2e-9)
        for alpha in [.9,.75,.6]:
            causal,ant=values(theta,alpha,0)
            expected=theta**(2-2*alpha)/(2*(1+theta)**2)
            anti=(2*alpha-1)/(4*(-np.cos(np.pi*alpha))) if theta==1 else (theta-theta**(2-2*alpha))/(2*(-np.cos(np.pi*alpha))*(theta**2-1))
            np.testing.assert_allclose([causal,ant],[expected,anti],rtol=3e-8)
    print('PASS: full Bessel factor, OU values, exponential and power-law information ratios')
    for alpha,k in [(.8,.2),(.3,1.),(0.,.4)]:
        beta,eta,risk,strength=.9,.2,.3,.8
        n0=symbol(0,alpha,k,strength,beta,eta,risk)
        coef=eta+strength*k**(2*alpha-2)-(1-alpha)*strength*beta**2*k**(2*alpha-4)
        numeric=(symbol(1e-4,alpha,k,strength,beta,eta,risk)-n0)/1e-8
        np.testing.assert_allclose(numeric,coef,rtol=2e-6)
        v0=values(.6,alpha,k,strength,beta,eta,risk)[0]
        for args in [(strength*1.01,beta,eta,risk),(strength,beta*1.01,eta,risk),
                     (strength,beta,eta*1.01,risk),(strength,beta,eta,risk*1.01)]:
            assert values(.6,alpha,k,*args)[0]<v0
    for alpha in [.9,.75,.6,.3]:
        for k in [0,.05]:
            if k == 0 and alpha <= .5:
                continue
            star=(1-alpha-k)/alpha
            f=lambda t:values(t,alpha,k)[0]
            assert f(star)>max(f(star*.99),f(star*1.01))
            coherent=np.sqrt((1-alpha-k*k)/alpha)
            n=lambda w:symbol(w,alpha,k)
            assert n(coherent)<min(n(coherent*.99),n(coherent*1.01))
        for beta in [2.,5.]:
            predicted=2*(1-alpha-1/beta)
            actual=-2/np.pi*quad(lambda w:(np.log1p(w*w/(beta*beta))-(1-alpha)*np.log1p(w*w))/(w*w),0,np.inf)[0]
            np.testing.assert_allclose(actual,predicted,rtol=.002,atol=2e-5)
    print('PASS: parameter monotonicity, preferred speeds, and distinct onset thresholds')


def comparison_data():
    theta=np.logspace(-2.5,2,140)
    cases=[(.75,0,'#222222'),(.75,.2,'#3776a3'),(.75,1,'#bc7841'),(0,1,'#6b8c65')]
    table=[]
    for alpha,k,color in cases:
        strength=1/impact(1,alpha,k)
        pair=np.array([values(t,alpha,k,strength) for t in theta])
        assert np.all(pair[:,0]<=pair[:,1]+1e-8)
        table.append({'alpha':alpha,'alpha_m':alpha,'kappa':k,'gamma':float(strength),'color':color,
                      'theta':theta.tolist(),'causal':pair[:,0].tolist(),
                      'anticipative':pair[:,1].tolist()})
    return table


def plot():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42})
    use_latex_fonts()
    fig,axs=plt.subplots(2,2,figsize=(9.3,6.2),layout='constrained')
    axs=axs.ravel()
    w=np.logspace(-2.5,2,140)
    table=comparison_data()
    for row in table:
        alpha,k,strength,color=(row[key] for key in ['alpha','kappa','gamma','color'])
        full=symbol(w,alpha,k,strength)
        inverse=(k-1j*w)**(1-alpha)/(np.sqrt(strength)*(1-1j*w))
        np.testing.assert_allclose(abs(inverse)**2,1/full,rtol=1e-12)
        theta_s, variance = 1., 1.
        psi = np.sqrt(2*theta_s*variance)/(theta_s-1j*w)
        factor_at_signal = np.sqrt(strength)*(theta_s+1)/(theta_s+k)**(1-alpha)
        H = inverse*psi/factor_at_signal
        K = H/psi
        phase=np.angle(K)
        np.testing.assert_allclose(K,inverse/factor_at_signal,rtol=2e-12)
        np.testing.assert_allclose(phase,np.arctan(w)-(1-alpha)*np.arctan2(w,k),atol=1e-14)
        from check_bessel_predictors import BesselCase
        case = BesselCase(.5, alpha, theta_s, 1., k, variance, strength)
        np.testing.assert_allclose(H, case.projected(-1j*w)*inverse, rtol=2e-12)
        np.testing.assert_allclose(abs(H)**2,
            abs(psi)**2/(full*factor_at_signal**2), rtol=2e-12)
        label=rf'$\alpha_m={alpha:g},\ \theta_m={k:g}$'
        axs[0].loglog(w,impact(w,alpha,k),color=color,label=label)
        axs[1].loglog(w,full,color=color)
        axs[2].loglog(w,abs(K),color=color)
        axs[3].semilogx(w,phase,color=color)
        row.update({'alpha_m':alpha,'alpha_convention':'alpha = manuscript alpha_m','omega':w.tolist(),'impact_spectrum':impact(w,alpha,k).tolist(),
                    'friction_symbol':full.tolist(),'inverse_factor_real':inverse.real.tolist(),
                    'inverse_factor_imag':inverse.imag.tolist(),
                    'inverse_factor_phase':np.angle(inverse).tolist(),
                    'signal_alpha_s':0.,'signal_theta_s':theta_s,'signal_variance':variance,
                    'H_real':H.real.tolist(),'H_imag':H.imag.tolist(),
                    'H_magnitude':abs(H).tolist(),'H_phase':np.angle(H).tolist(),
                    'K_real':K.real.tolist(),'K_imag':K.imag.tolist(),
                    'K_magnitude':abs(K).tolist(),'K_phase':phase.tolist()})
    axs[0].set(xlabel=r'Frequency $\omega$',ylabel=r'$\widehat g(\omega)$',title='(a) Impact spectrum')
    axs[0].legend(frameon=False,fontsize=8,loc='lower left')
    axs[1].set(xlabel=r'Frequency $\omega$',ylabel=r'$\widehat f(\omega)$',title='(b) Full friction')
    axs[2].set(xlabel=r'Frequency $\omega$',ylabel=r'$|\widehat K(\omega)|$',title='(c) Signal-to-position filter: magnitude')
    axs[3].set(xlabel=r'Frequency $\omega$',ylabel=r'$\arg\widehat K(\omega)$',
               yticks=np.pi*np.array([-1,0,1,2,3])/8,
               yticklabels=[r'$-\pi/8$',r'$0$',r'$\pi/8$',r'$\pi/4$',r'$3\pi/8$'],
               title='(d) Signal-to-position filter: phase')
    for ax in axs:ax.grid(alpha=.15,which='major')
    def slope_guide(ax, x0, x1, y0, exponent, label, offset):
        """Offset power laws mark logarithmic slopes without covering the curves."""
        x = np.array([x0, x1])
        y = y0*(x/x0)**exponent
        ax.plot(x, y, color='#555555', lw=.9, ls=(0, (3, 2)), zorder=4)
        xm = np.sqrt(x0*x1)
        ym = y0*(xm/x0)**exponent
        ax.annotate(label, (xm, ym), xytext=offset, textcoords='offset points',
                    ha='center', va='center', fontsize=8, color='#444444',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=.8))

    # High-frequency exponents: impact 2*alpha_m-2, friction 2*alpha_m,
    # OU position response -alpha_m. The exponential case has alpha_m=0.
    slope_guide(axs[0], 8, 45, .70, -.5, r'$2\alpha_m-2$', (0, 9))
    slope_guide(axs[0], 8, 45, .045, -2, r'$-2$', (0, 9))
    slope_guide(axs[1], 8, 45, 8, 1.5, r'$2\alpha_m$', (12, -10))
    slope_guide(axs[1], 8, 45, 1.15, 0, r'$0$', (0, 10))
    slope_guide(axs[2], 8, 45, .20, -.75, r'$-\alpha_m$', (12, 12))
    slope_guide(axs[2], 8, 45, .58, 0, r'$0$', (0, 8))
    # Zero-cutoff low-frequency tails, alpha_m=3/4 and beta>0.
    slope_guide(axs[1], .005, .03, 25, -.5, r'$2\alpha_m-2$', (0, 10))
    slope_guide(axs[2], .006, .05, .07, .25, r'$1-\alpha_m$', (0, -10))
    save_figure(fig, ROOT/'bessel-values', dpi=160)
    (ROOT/'figure-data.json').write_text(json.dumps(table,indent=2)+'\n')
    print('PASS: filter figure and supporting numerical data written')

if __name__=='__main__':
    check()
    plot()
