"""Finite-tree validation of the separable convex-cost formula in Appendix D."""
import numpy as np
from scipy.optimize import minimize


def model():
    # Four equally likely leaves; information is trivial, then the first sign,
    # then both signs. Seven node decisions encode adaptedness exactly.
    signs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    E=np.zeros((4,3,7))
    E[:,0,0]=1
    for leaf,(first,second) in enumerate(signs):
        E[leaf,1,1+(first==1)]=1
        E[leaf,2,3+leaf]=1
    B=np.array([[1.4,0,0],[-.7,1.1,0],[.2,-.4,.9]])
    mu=np.column_stack([np.full(4,.6),.4+1.3*signs[:,0],
                        -.2+.8*signs[:,0]+1.7*signs[:,1]])
    return E,B,mu


def project(z):
    out=z.copy()
    out[:,0]=z[:,0].mean()
    out[:2,1]=z[:2,1].mean();out[2:,1]=z[2:,1].mean()
    return out


def check_power_formula_and_geometry():
    E,B,mu=model()
    b=np.linalg.solve(B.T,mu.T).T
    a=project(b)
    inverse_gradient=lambda z:np.cbrt(z)
    y=inverse_gradient(a)
    x=np.linalg.solve(B,y.T).T
    phi=lambda z:z**4/4
    dual=lambda z:.75*np.abs(z)**(4/3)
    def objective(nodes):
        xx=np.einsum('ltj,j->lt',E,nodes);yy=xx@B.T
        cost=np.mean(np.sum(phi(yy)-mu*xx,axis=1))
        grad=np.einsum('ltj,lt->j',E,yy**3@B-mu)/4
        return cost,grad
    result=minimize(objective,np.zeros(7),jac=True,method='BFGS',
                    options={'gtol':1e-10,'maxiter':2000})
    numerical=np.einsum('ltj,j->lt',E,result.x)
    np.testing.assert_allclose(numerical,x,atol=2e-7)
    value=np.mean(np.sum(mu*x-phi(y),axis=1))
    dual_value=np.mean(np.sum(dual(a),axis=1))
    np.testing.assert_allclose(value,dual_value,atol=1e-12)
    xi=(b-a)@B
    np.testing.assert_allclose(project(xi),0,atol=1e-12)
    yf=inverse_gradient(b)
    gap=np.mean(np.sum(dual(b)-dual(a),axis=1))
    dual_div=np.mean(np.sum(dual(b)-dual(a)-y*(b-a),axis=1))
    primal_div=np.mean(np.sum(phi(y)-phi(yf)-b*(y-yf),axis=1))
    np.testing.assert_allclose([dual_div,primal_div],gap,atol=1e-12)
    trial=np.einsum('ltj,j->lt',E,np.linspace(-.7,.9,7))@B.T
    df=lambda first,base:np.mean(np.sum(phi(first)-phi(base)-base**3*(first-base),axis=1))
    np.testing.assert_allclose(df(trial,yf),df(trial,y)+df(y,yf),atol=1e-12)
    wrong=project(inverse_gradient(b))
    wrong_value=np.mean(np.sum(a*wrong-phi(wrong),axis=1))
    assert value-wrong_value>1e-3
    print('PASS: nonlinear formula, duality, both Bregman identities, conditioning order')



if __name__ == "__main__":
    check_power_formula_and_geometry()
