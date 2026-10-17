"""Independent checks of the boundary factorization and liquidation formulas."""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cholesky, solve, solve_triangular, toeplitz
from scipy.special import gamma, beta as beta_function
from check_and_plot import kernel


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

def check_memory_factor():
    T, s, t = 1.3, .2, .65
    for alpha, kappa in [(0., .7), (.25, .7), (.5, .7), (.75, .7), (.9, .7), (.6, 0.), (.85, 0.)]:
        norm = gamma(1-alpha)**2
        def regular(x):
            return np.exp(-kappa*(2*x+t-s))*(x+t-s)**(-alpha)/norm
        interior = quad(regular, 0, T-t, weight='alg', wvar=(-alpha, 0),
                        epsabs=1e-10)[0]
        tail = quad(lambda x:regular(x)*x**(-alpha), T-t, np.inf,
                    epsabs=1e-10, limit=300)[0]
        np.testing.assert_allclose(interior+tail, kernel(t-s, alpha, kappa), rtol=1e-8)
        assert tail > 0
        if alpha == 0:
            np.testing.assert_allclose(tail, np.exp(-kappa*(2*T-t-s))/(2*kappa), rtol=1e-10)
    print('PASS: Bessel Volterra Gram factor, power-law limit, and terminal tail')


def check_exponential_square_factor():
    T, kappa, eta, strength = 1.4, .6, .4, 1.1
    b = np.sqrt(kappa*kappa+strength/eta)
    def c(t):
        tau=T-t
        return strength/eta*(b*np.cosh(b*tau)+kappa*np.sinh(b*tau))/(2*kappa*b*np.cosh(b*tau)+(b*b+kappa*kappa)*np.sinh(b*tau))
    def u(t):
        return 1+.3*np.sin(2.4*t)-.2*t
    def memory(t):
        return quad(lambda s:np.exp(-kappa*(t-s))*u(s), 0, t, epsabs=1e-11)[0]
    factored = eta*quad(lambda t:(u(t)+c(t)*memory(t))**2,0,T,epsabs=1e-10)[0]
    direct = eta*quad(lambda t:u(t)**2,0,T)[0]
    direct += strength*(quad(lambda t:memory(t)**2,0,T)[0]+memory(T)**2/(2*kappa))
    np.testing.assert_allclose(factored,direct,rtol=1e-10)
    for t in [.1,.5,1.2]:
        step=1e-5
        derivative=(c(t+step)-c(t-step))/(2*step)
        np.testing.assert_allclose(derivative,c(t)**2+2*kappa*c(t)-strength/eta,rtol=1e-8)
    print('PASS: elementary finite-window exponential square factor and endpoint condition')


def check_resolvent_factor_and_policy():
    # Discrete interval resolvents give inverse-factor columns. Their diagonal
    # normalization converges to one in the continuous Volterra formula.
    for alpha,kappa in [(0., .6),(.3,.6),(.75,.6),(.9,.6),(.75,0.)]:
        N=32
        t,L,F,unused=finite_matrices(N,T=1.3,alpha=alpha,kappa=kappa,eta=.4,risk=.6)
        inverse_factor=np.zeros_like(F)
        for j in range(N):
            column=solve(F[j:,j:],np.eye(N-j)[:,0],assume_a='pos')
            inverse_factor[j:,j]=column/np.sqrt(column[0])
        plus=cholesky(F[::-1,::-1],lower=True)[::-1,::-1].T
        np.testing.assert_allclose(inverse_factor,solve_triangular(plus,np.eye(N),lower=True),rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(inverse_factor@inverse_factor.T,solve(F,np.eye(N),assume_a='pos'),rtol=1e-10,atol=1e-11)
        covariance=np.exp(-abs(t[:,None]-t[None,:]))
        signal=cholesky(covariance,lower=True)
        gain=(t[1]-t[0])*L.T@signal
        policy=inverse_factor@np.tril(inverse_factor.T@gain)
        direct=np.zeros_like(policy)
        for j in range(N):
            direct[j:,j]=solve(F[j:,j:],gain[j:,j],assume_a='pos')
        np.testing.assert_allclose(policy,direct,rtol=1e-10,atol=1e-11)
        dt=t[1]-t[0]
        ell=dt*np.ones(N)
        feasible=solve(F,ell,assume_a='pos')
        feasible/=ell@feasible
        np.testing.assert_allclose(ell@feasible,1,atol=1e-12)
        np.testing.assert_allclose(F@feasible,np.full(N,(F@feasible)[0]),rtol=1e-11)
        # With bleeding, terminal exposure weights each earlier trade by its
        # surviving exposure; these weights differ from the volume constraint.
        terminal=L[-1,:]
        forcing=-.6*dt*L.T@np.exp(-t)  # beta=1, initial exposure=1
        free=solve(F,forcing,assume_a='pos')
        direction=solve(F,terminal,assume_a='pos')
        multiplier=(-np.exp(-t[-1])-terminal@free)/(terminal@direction)
        constrained=free+multiplier*direction
        np.testing.assert_allclose(np.exp(-t[-1])+terminal@constrained,0,atol=1e-12)
        np.testing.assert_allclose(F@constrained-forcing,multiplier*terminal,rtol=1e-10,atol=1e-12)
    print('PASS: interval resolvent factor, reverse Cholesky, causal policies, and volume constraint')


def check_liquidation_limits():
    T,V,kappa=1.4,1.7,.6
    for t in [0.,.15,.7,1.3,T]:
        potential=V/(kappa*T+2)*(kernel(t,0,kappa)+kernel(T-t,0,kappa)
                    +kappa*quad(lambda s:kernel(abs(t-s),0,kappa),0,T,points=[t])[0])
        np.testing.assert_allclose(potential,V/(kappa*(kappa*T+2)),rtol=1e-10)
    for alpha in [.6,.75,.9]:
        norm=T**(2*alpha-1)*beta_function(alpha,alpha)
        for t in [.15,.7,1.3]:
            left=quad(lambda s:(T-s)**(alpha-1),0,t,weight='alg',
                      wvar=(alpha-1,1-2*alpha),epsabs=1e-10)[0]
            right=quad(lambda s:s**(alpha-1),t,T,weight='alg',
                       wvar=(1-2*alpha,alpha-1),epsabs=1e-10)[0]
            np.testing.assert_allclose(left+right,np.pi/np.sin(np.pi*alpha),rtol=1e-10)
        mass=quad(lambda t:t**(alpha-1)*(T-t)**(alpha-1),0,T,epsabs=1e-9)[0]
        np.testing.assert_allclose(mass/norm,1,rtol=1e-9)
    # AC: test the independently discretized constrained quadratic problem.
    N,T,eta,risk=512,1.4,.4,.6
    dt=T/N
    L=np.tril(np.ones((N,N)))*dt
    F=eta*dt*np.eye(N)+risk*dt*L.T@L
    forcing=-risk*dt*L.T@np.ones(N)
    ell=dt*np.ones(N)
    unconstrained=solve(F,forcing,assume_a='pos')
    direction=solve(F,ell,assume_a='pos')
    rate=unconstrained+direction*(-1-ell@unconstrained)/(ell@direction)
    position=1+L@rate
    b=np.sqrt(risk/eta)
    exact=np.sinh(b*(T-dt*np.arange(1,N+1)))/np.sinh(b*T)
    np.testing.assert_allclose(position,exact,atol=2e-5)
    print('PASS: OW and power-law constant potentials, normalized volumes, and AC boundary solution')


def check_gaussian_liquidation_projection():
    """Compare factor-space projection with constrained innovation-wise solves."""
    N, T = 24, 1.3
    for eta in [0., .15]:
        t, _, friction, factor = finite_matrices(
            N, T=T, alpha=.75, kappa=0., beta=0., eta=eta, risk=0.)
        dt = T/N
        # A cumulative Gaussian forecast, vanishing at the terminal date.
        forcing = dt*np.tril((T-t[:, None])*np.exp(-abs(t[:, None]-t[None, :])))
        target = np.tril(solve_triangular(factor.T, forcing, lower=False))
        for r in range(N):
            block = factor[r:, r:]
            volume = np.full(N-r, dt)
            normal = solve_triangular(block.T, volume, lower=False)
            y = target[r:, r]
            y = y-normal*(normal@y)/(normal@normal)
            rate = solve_triangular(block, y, lower=True)
            # Independent KKT equations impose zero innovation-wise volume.
            kkt = np.block([[friction[r:, r:], -volume[:, None]],
                            [volume[None, :], np.zeros((1, 1))]])
            direct = solve(kkt, np.r_[forcing[r:, r], 0.])[:-1]
            np.testing.assert_allclose(rate, direct, rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(volume@rate, 0., atol=1e-12)
    print('PASS: Gaussian liquidation projection, constrained Fredholm equations, and pathwise terminal volume')


if __name__ == '__main__':
    check_memory_factor()
    check_exponential_square_factor()
    check_resolvent_factor_and_policy()
    check_liquidation_limits()
    check_gaussian_liquidation_projection()
