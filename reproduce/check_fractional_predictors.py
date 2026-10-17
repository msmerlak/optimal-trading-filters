"""Independent innovations calculations for fractional OU and finite-window fBM."""
from pathlib import Path
import json
import numpy as np
from scipy.fft import fft
from scipy.integrate import quad
from scipy.linalg import cholesky, solve_triangular, toeplitz, solve
from scipy.special import gamma, hyp2f1
from check_and_plot import kernel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paths import ADDITIONAL as ROOT

def fou_values(H, theta, alpha=.75, beta=1., dt=.01, size=2**21):
    """Fourier inversion of psi / conjugate(B); half weight at lag zero.

    Pure power-law impact, gamma=1, lambda=eta=0, unit signal variance.
    The zero-frequency cell uses a symmetric interior sample. Frequency and
    time truncation errors are checked separately below.
    """
    w = 2*np.pi*np.fft.fftfreq(size, dt)
    w[0] = w[1]/4
    z = -1j*w
    psi = np.sqrt(2*np.sin(np.pi*H))*theta**H*z**(.5-H)/(z+theta)
    Bminus = (beta+z.conj())*z.conj()**(alpha-1)
    h = psi/Bminus
    h[0] = h[0].real
    ht = fft(h)/size/dt
    causal = .5*dt*(np.sum(abs(ht[1:size//2])**2)+.5*abs(ht[0])**2)
    ant = .5*dt*np.sum(abs(ht)**2)
    return np.array([causal, ant])

def fou_ant(H, theta, alpha=.75, beta=1.):
    """Independent real-frequency quadrature, including coincident exponents."""
    A2 = 2*np.sin(np.pi*H)*theta**(2*H)
    return A2/(2*np.pi)*quad(
        lambda w: w**(3-2*H-2*alpha)/((theta*theta+w*w)*(beta*beta+w*w)),
        0, np.inf, epsabs=1e-10, limit=250)[0]

def fou_ant_closed(H, theta, alpha=.75, beta=1.):
    r = theta/beta
    d = 2-2*alpha-2*H
    prefactor = np.sin(np.pi*H)/(2*beta**(2*alpha))
    if abs(d) < 1e-12:
        factor = 1/np.pi if r == 1 else 2*r**(2*H)*np.log(r)/(np.pi*(r*r-1))
    else:
        factor = d/(2*np.sin(np.pi*d/2)) if r == 1 else (r**(2-2*alpha)-r**(2*H))/((r*r-1)*np.sin(np.pi*d/2))
    return prefactor*factor

def molchan_golosov(t, s, H):
    c = np.sqrt(2*H*gamma(1.5-H)/(gamma(H+.5)*gamma(2-2*H)))
    return c*(t-s)**(H-.5)*hyp2f1(.5-H, H-.5, H+.5, (s-t)/s)

def finite_matrices(N, T=1., alpha=.75, kappa=0., beta=1., eta=.1, risk=.2, strength=1.):
    """Right-node collocation of exposure; cell-integrated impact cost."""
    dt = T/N
    t = np.arange(1, N+1)*dt
    lag = np.arange(N)*dt
    step = -np.expm1(-beta*dt)/beta if beta else dt
    L = toeplitz(np.exp(-beta*lag)*step, np.r_[step, np.zeros(N-1)])
    def scalar_primitive(x):
        if x == 0:
            return 0.
        if kappa == 0:
            return gamma(2*alpha-1)*np.sin(np.pi*alpha)/np.pi*x**(3-2*alpha)/((2-2*alpha)*(3-2*alpha))
        return quad(lambda r:(x-r)*kernel(r,alpha,kappa),0,x,epsabs=1e-11,limit=300)[0]
    def primitive(x):
        return np.array([scalar_primitive(float(v)) for v in np.atleast_1d(x)])
    cells = primitive(lag+dt)-2*primitive(lag)+primitive(abs(lag-dt))
    A = eta*dt*np.eye(N)+strength*toeplitz(cells)+risk*dt*L.T@L
    # Reverse Cholesky: A=B^T B with B lower triangular, hence B and B^-1 causal.
    B = cholesky(A[::-1, ::-1], lower=True)[::-1, ::-1].T
    return t, L, A, B

def finite_values(kind, parameter, N=256, verify=False, **costs):
    t, L, A, B = finite_matrices(N, **costs)
    T = costs.get('T',1.)
    dt = T/N
    if kind == 'fbm':
        H = parameter
        covariance = (2*H+1)/T**(2*H)*.5*(t[:,None]**(2*H)+t[None,:]**(2*H)
                                            -abs(t[:,None]-t[None,:])**(2*H))
    else:
        theta = parameter
        norm = 1+np.expm1(-2*theta*T)/(2*theta*T)
        covariance = (np.exp(-theta*abs(t[:,None]-t[None,:]))
                      -np.exp(-theta*(t[:,None]+t[None,:])))/norm
    R = cholesky(covariance, lower=True)
    F = dt*L.T@R
    b = solve_triangular(B.T, F, lower=False)
    y = np.tril(b)
    U = solve_triangular(B, y, lower=True)
    v, va = .5*np.sum(y*y), .5*np.sum(b*b)
    if verify:
        direct = np.zeros_like(U)
        for j in range(N):
            direct[j:,j] = solve(A[j:,j:], F[j:,j], assume_a='pos')
        np.testing.assert_allclose(U, direct, atol=2e-12)
        np.testing.assert_allclose(A, B.T@B, atol=2e-12)
        ant = solve(A,F,assume_a='pos')
        gap = .5*np.sum((U-ant)*(A@(U-ant)))
        np.testing.assert_allclose(gap, va-v, rtol=2e-11)
    return np.array([v,va])

def checks():
    for alpha in [.85,.75,.6]:
        for H in [.15,.25,.5,.75,.9]:
            for theta in [.3,1.,3.]:
                np.testing.assert_allclose(fou_ant_closed(H,theta,alpha),
                                           fou_ant(H,theta,alpha),rtol=2e-7)
    for H in [.25,.5,.75]:
        for t,s in [(1.,1.),(1.,.4),(2.,.7)]:
            actual = quad(lambda r:molchan_golosov(t,r,H)*molchan_golosov(s,r,H),
                          0,min(t,s),epsabs=1e-8,limit=300)[0]
            expected = .5*(t**(2*H)+s**(2*H)-abs(t-s)**(2*H))
            np.testing.assert_allclose(actual,expected,rtol=2e-7)
        for theta in [.05,.3,1.,5.]:
            pair = fou_values(H,theta)
            # Refine frequency cutoff at fixed time window and vice versa.
            refined = fou_values(H,theta,dt=.005,size=2**22)
            longer = fou_values(H,theta,dt=.01,size=2**22)
            np.testing.assert_allclose(pair,refined,rtol=.004)
            np.testing.assert_allclose(pair,longer,rtol=.001)
            np.testing.assert_allclose(pair[1],fou_ant(H,theta),rtol=.002)
            if H == .5:
                exact = theta**.5/(2*(theta+1)**2)
                np.testing.assert_allclose(pair[0],exact,rtol=.001)
    print('PASS: fBM covariance, Fourier projection refinement, OU reduction, anticipative integral')
    for alpha in [.75,.5,.25,0.]:
        finite_values('fbm',.5,16,verify=True,alpha=alpha,kappa=.7)
    table=[]
    for kind,parameter in [('fbm',.25),('fbm',.5),('fbm',.75),('ou',1.)]:
        finite_values(kind,parameter,16,verify=True)
        coarse=finite_values(kind,parameter,512)
        fine=finite_values(kind,parameter,1024)
        assert np.max(abs(fine/coarse-1)) < .012
        table.append({'kind':kind,'parameter':parameter,'N512':coarse.tolist(),
                      'N1024':fine.tolist(),'retained':float(fine[0]/fine[1])})
    brownian = finite_values('fbm',.5,1024,beta=0,eta=1,risk=0,strength=0)
    np.testing.assert_allclose(brownian,[1/12,1/6],rtol=.005)
    print('PASS: finite-window suffix solves, cost-factor identity, information-loss identity, mesh refinement, Brownian benchmark')
    return table

def plot(table):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(8.9,2.65),layout='constrained')
    theta=np.geomspace(.04,5,42)
    data=[]
    for H,color in [(.25,'#3776a3'),(.5,'#222222'),(.75,'#bc7841')]:
        pair=np.array([fou_values(H,t) for t in theta])
        label=rf'$H={H:g}$'+(' (OU)' if H==.5 else '')
        axs[0].loglog(theta,pair[:,0],color=color,label=label)
        axs[0].loglog(theta,pair[:,1],color=color,ls='--',lw=1,alpha=.7)
        axs[1].semilogx(theta,pair[:,0]/pair[:,1],color=color)
        data.append({'H':H,'theta':theta.tolist(),'causal':pair[:,0].tolist(),
                     'anticipative':pair[:,1].tolist()})
    axs[0].set(xlabel=r'Signal rate $\theta$',ylabel='Value per unit time',
               title='(a) Fractional OU: causal and anticipative')
    axs[0].legend(frameon=False,fontsize=8,loc='lower left')
    axs[1].set(xlabel=r'Signal rate $\theta$',ylabel=r'$v_H/v_{H,\mathrm{ant}}$',
               title='(b) Information retained',ylim=(0,1.02))
    fig.savefig(ROOT/'fractional-predictors.pdf')
    fig.savefig(ROOT/'fractional-predictors.png',dpi=180)
    (ROOT/'fractional-predictor-data.json').write_text(json.dumps(
        {'stationary':data,'finite_horizon':table},indent=2)+'\n')
    print(json.dumps(table,indent=2))

if __name__ == '__main__':
    plot(checks())
