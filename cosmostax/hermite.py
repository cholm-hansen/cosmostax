import numpy as np
import jax.numpy as jnp




def spline_matrices(N, h):
    """
    Returns the matrices P and R for quintic Hermite splines, given the number of nodes N and the step size h.
    Defined such that the third derivative is continuous at the nodes, and the fourth derivative is zero at the endpoints.
    """

    T = np.zeros((N, N))
    U = np.zeros((N, N))
    S = np.zeros((N, N))

    T[0, :2] = [3, -2]
    U[0, :2] = [-16, -14]
    S[0, :2] = [-30, 30]


    for i in range(1, N - 1):
        T[i, i - 1:i + 2] = [1, -6, 1]
        U[i, i - 1:i + 2] = [-8, 0, 8]
        S[i, i - 1:i + 2] = [-20, 40, -20]


    T[-1, -2:] = [-2, 3]
    U[-1, -2:] = [14, 16]
    S[-1, -2:] = [30, -30]


    Tinv = np.linalg.inv(T)

    P = Tinv @ S / h**2
    R = Tinv @ U / h

    return P, R





def second_deriv(A, Aprime, P, R):
    """
    Computes the second derivative of a quintic Hermite spline at the given points.
    """

    return jnp.asarray(P) @ A + jnp.asarray(R) @ Aprime




def Hermite_basis(t):
    """
    Returns the Hermite basis functions for quintic splines evaluated at t.
    """

    t2 = t*t
    t3 = t2*t
    t4 = t3*t
    t5 = t4*t

    H0 = 1 - 10 * t3 + 15 * t4 - 6 * t5
    H1 = t - 6 * t3 + 8 * t4 - 3 * t5
    H2 = 0.5 * t2 - 1.5 * t3 + 1.5 * t4 - 0.5 * t5
    H3 = 0.5 * t3 - t4 + 0.5 * t5
    H4 = -4 * t3 + 7 * t4 - 3 * t5
    H5 = 10 * t3 - 15 * t4 + 6 * t5


    return H0, H1, H2, H3, H4, H5





def quintic_hermite_spline(lnr, A, dA, ddA, rmin, rmax, gridSizeR):
    """
    Computes the quintic Hermite spline of the function A(ln r) at the given points, with the specified derivatives dA and ddA.
    """


    A, dA, ddA = jnp.asarray(A), jnp.asarray(dA), jnp.asarray(ddA)

  
    lnr0 = jnp.log(rmin)
    h = (jnp.log(rmax) - jnp.log(rmin)) / (gridSizeR - 1)
    u = (lnr - lnr0) / h


    k = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, gridSizeR - 2)

    t = u - k

    H0, H1, H2, H3, H4, H5 = Hermite_basis(t)

    A_k = A[k]
    dA_k = dA[k]
    ddA_k = ddA[k]

    A_k1 = A[k + 1]
    dA_k1 = dA[k + 1]
    ddA_k1 = ddA[k + 1]

    interp_A = H0 * A_k + H1 * dA_k * h + H2 * ddA_k * h * h  + H3 * ddA_k1 * h * h + H4 * dA_k1 * h + H5 * A_k1

    return interp_A
    




    

