import jax.numpy as jnp
import numpy as np
from math import lgamma, sqrt, log, exp
from .constants import PI




def sph_norm(l, m):
    """
    Computes the associated normalization constant for a given spherical harmonic Y_l^m.
    """


    log_Klm = 0.5 * (log((2 * l + 1) / (4 * PI)) + lgamma(l - abs(m) + 1) - lgamma(l + abs(m) + 1))

    Klm = exp(log_Klm)

    return Klm if m == 0 else Klm * sqrt(2.0)




def spherical_harmonics(xhat, indices):
    """
    Computes the spherical harmonic Y_l^m at a point xhat on the unit sphere, given the indices (l, m).
    Legendre polynomials are computed using the recurrence relation from Press 1992 (Numerial Recipes in C, 2nd Edition).
    Harmonics are defined without the Condon-Shortley phase factor. Qlm[(l , m)] stores Plm / sin^m(theta); c[m], s[m]
    store cos(m*phi) * sin^m(theta) and sin(m*phi) * sin^m(theta), respectively.

    Parameters:
    xhat : array-like
        A 3D unit vector representing a point on the unit sphere.

    indices : tuple
        A tuple of (l, m) pairs representing the degree and order of the spherical harmonic.
    """

    if any(abs(m) > l or l < 0 for l, m in indices):
        raise ValueError("Invalid indices: |m| must be <= l and l must be non-negative.")



    X, Y, Z = xhat
    lmax = max(l for l, _ in indices)
    ms = sorted({abs(m) for _, m in indices})


    c, s = {0: jnp.ones_like(X)}, {0: jnp.zeros_like(X)}

    for m in range(1, max(ms) + 1):
        c[m] = c[m-1] * X - s[m-1] * Y
        s[m] = s[m-1] * X + c[m-1] * Y


    Qlm = {}

    for m in ms:
        dfact = 1.0 
        for i in range(1, 2*m, 2):
            dfact *= i

        Qlm[(m, m)] = dfact * jnp.ones_like(Z)

        if m + 1 <= lmax:
            Qlm[(m + 1, m)] = Z * (2 * m + 1) * Qlm[(m, m)]

        for l in range(m + 2, lmax + 1):
            Qlm[(l, m)] = Z * (2 * l - 1) / (l - m) * Qlm[(l - 1, m)] - (l + m - 1) / (l - m) * Qlm[(l - 2, m)]

    Ylm = []

    for l, m in indices:
        am = abs(m)
        Ylm.append(sph_norm(l, m) * Qlm[(l, am)] * (c[am] if m >= 0 else s[am]))

    return jnp.stack(Ylm)




def harmonic_indices(lmax, symmetry):
    """
    Generates the list of (l, m) indices for the spherical harmonics up to degree lmax
    with the given symmetry. The symmetry can be 'none', 'spherical', 'axisymmetric', or 'triaxial'
    """

    if symmetry == 'spherical':
        return ((0, 0),)

    indices = []


    if symmetry == 'axisymmetric':
        for l in range(0, lmax + 1, 2):
            indices.append((l, 0))

    elif symmetry == 'triaxial':
        for l in range(0, lmax + 1, 2):
            for m in range(0, l + 1, 2):
                indices.append((l, m))

    elif symmetry == 'none':
        for l in range(0, lmax + 1):
            for m in range(-l, l + 1):
                indices.append((l, m))


    else:
        raise ValueError("Invalid symmetry type. Must be 'none', 'spherical', 'axisymmetric', or 'triaxial'.")


    return tuple(indices)





def from_agama(fname):
    """
    Generate the coefficient lists A and dA from an Agama multipole potential file.
    """


    with open(fname, 'r') as f:
        lines = f.readlines()

        header = {}

        for line in lines:
            if "=" in line:
                key, val = line.strip().split("=", 1)
                header[key] = val

        gridSizeR = int(header["gridSizeR"])
        lmax = int(header["lmax"])
        symmetry = header["symmetry"].lower()


        stripped = [line.strip() for line in lines]

    
        ## Coefficients always start two lines after #Phi comment
        rStartIndex = stripped.index("#Phi") + 2
        rEndIndex = rStartIndex + gridSizeR
        ## dPhi/dr line always starts two lines after #dPhi/dr comment
        dPhiStartIndex = stripped.index("#dPhi/dr")

        terms_to_keep = [l*(l + 1) + m + 1 for (l, m) in harmonic_indices(lmax=lmax, symmetry=symmetry)]

        rs = []
        As = []
        dAs = []
        for i in range(rStartIndex, rEndIndex):
            line = lines[i]
            rs.append(float(line.split()[0]))
            As.append(np.array([float(c) for c in lines[i].split()])[terms_to_keep])


        for i in range(dPhiStartIndex + 2, dPhiStartIndex + 2 + len(rs)):
            line = lines[i]
            dAs.append(np.array([float(c) for c in lines[i].split()])[terms_to_keep])

    rs = np.array(rs)
    As = np.array(As) * np.sqrt(4 * PI)
    dAs = np.array(dAs) * np.sqrt(4 * PI) * rs[:, np.newaxis]


    return rs, As, dAs

            






  
  
    
 
