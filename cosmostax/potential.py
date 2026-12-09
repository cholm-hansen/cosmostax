import jax.numpy as jnp
from jax import tree_util
import jax
from . import hermite
from . import harmonics
from .constants import PI, EPS, G
import math




class PotentialBase:

    
    _params = ()
    _static = ()


    def __init__(self, center=None):

        self.center = None

        if center is not None:

            center = jnp.asarray(center, dtype=float)

            is_offset = center.shape == (3,)
            is_track = (center.ndim == 2) and center.shape[1] == 4

            if not (is_offset or is_track):
                raise ValueError(f"center must be a 3D vector or a 2D array of shape (N, 4), got {center.shape}")

            if is_track:
                time_column = center[:, 0]
                traj_columns = center[:, 1:4]
                self.center = (time_column, traj_columns)

            else:
                self.center = center




    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        tree_util.register_pytree_node_class(cls)


    def tree_flatten(self):

        declared = set(self._params + ("center",)) | set(self._static)
        actual = set(vars(self))

        if actual != declared:
            missing = actual - declared
            unset = declared - actual
            raise AttributeError(f"{type(self).__name__}: attributes not listed: {sorted(missing)}; "
                                 f"attributes listed but not set: {sorted(unset)}")



        params = tuple(getattr(self, name) for name in self._params + ("center",))
        static = tuple(getattr(self, name) for name in self._static)

        return params, static


    @classmethod
    def tree_unflatten(cls, static, params):

        obj = cls.__new__(cls)
        for name, value in zip(cls._static, static):
            setattr(obj, name, value)
        for name, value in zip(cls._params + ("center",), params):
            setattr(obj, name, value)
        return obj



    def __add__(self, other):

        if not isinstance(other, PotentialBase):
            return NotImplemented

        left = self.potentials if isinstance(self, CompositePotential) else (self,)
        right = other.potentials if isinstance(other, CompositePotential) else (other,)

        return CompositePotential(*left, *right)



    def __radd__(self, other):

        return self if other == 0 else self.__add__(other)


    def _center_at(self, t):
        if self.center is None:
            return jnp.zeros(3)
        elif not isinstance(self.center, tuple):
            return self.center
        else:
            i = jnp.clip(jnp.searchsorted(self.center[0], t, side="right"), 1, len(self.center[0]) - 1)
            w = (t - self.center[0][i-1]) / (self.center[0][i] - self.center[0][i-1])
            return (1 - w) * self.center[1][i-1] + w * self.center[1][i]




    def __call__(self, position, t=0.0):

        
        return self._evaluate(position - self._center_at(t), t)





class CompositePotential(PotentialBase):

    _params = ("potentials",)
    _static = ()

    def __init__(self, *potentials, center=None):

        super().__init__(center=center)

        self.potentials = potentials


    def _evaluate(self, position, t):

        return sum(potential(position, t) for potential in self.potentials)
      



def _sph_extrapolation(lnr, A, dA, lnr0, lnr1, l):


    x_in = jnp.minimum(lnr - lnr0, 0.0)

    c_lp2 = 0.5 * (dA[0] - l * A[0])
    c_l = A[0] - c_lp2

    inner = c_l * jnp.exp(l * x_in) + c_lp2 * jnp.exp((l + 2) * x_in)


    x_out = jnp.maximum(lnr - lnr1, 0.0)

    is_monopole = (l == 0)

    cl1_out = jnp.where(is_monopole, -dA[-1], A[-1])
    c0_out = jnp.where(is_monopole, A[-1] + dA[-1], 0.0)

    outer = cl1_out * jnp.exp(-(l + 1) * x_out) + c0_out

    return inner, outer




class MultipolePotential(PotentialBase):


    _params = ("A", "dA")
    _static = ("lmax", "symmetry", "rmin", "rmax", "gridSizeR", "indices", "lnr0", "lnr1", "h")

    def __init__(self, A, dA, lmax, symmetry, rmin, rmax, gridSizeR, center=None):

        super().__init__(center=center)

        self.lmax = lmax
        self.symmetry = symmetry
        self.rmin = rmin
        self.rmax = rmax
        self.gridSizeR = gridSizeR


        A, dA = jnp.asarray(A), jnp.asarray(dA)


        self.indices = harmonics.harmonic_indices(lmax, symmetry)

        

        if A.shape != dA.shape:
            raise ValueError("A and dA must have the same shape")
        
        if A.ndim == 1:
            A = A[:, jnp.newaxis]
            dA = dA[:, jnp.newaxis]
        
        
        expected_shape = (gridSizeR, len(self.indices))
        if A.shape != expected_shape or dA.shape != expected_shape:
            raise ValueError("A and dA must have shape (gridSizeR, len(indices))")
        
        
        self.lnr0 = math.log(rmin)
        self.lnr1 = math.log(rmax)
        
        h = (self.lnr1 - self.lnr0) / (gridSizeR - 1)
        
        self.h = h

        self.A = A
        self.dA = dA


        
    def _evaluate(self, position, t):

        l = jnp.array([l for l, m in self.indices], dtype=float)

        P, R = hermite.spline_matrices(self.gridSizeR, self.h)

        ddA = hermite.second_deriv(self.A, self.dA, P, R)

        r = jnp.sqrt(jnp.dot(position, position) + EPS**2) 
        lnr = jnp.log(r)

        xhat = position / r



        Ylm = harmonics.spherical_harmonics(xhat, self.indices)

        Alnr = hermite.quintic_hermite_spline(lnr, self.A, self.dA, ddA, self.rmin, self.rmax, self.gridSizeR)
        
        inner, outer = _sph_extrapolation(lnr, self.A, self.dA, self.lnr0, self.lnr1, l)


        coefs = jnp.where(lnr < self.lnr0, inner, jnp.where(lnr > self.lnr1, outer, Alnr))

        return jnp.dot(coefs, Ylm)








class MiyamotoNagaiPotential(PotentialBase):

    _params = ("M", "a", "b")
    _static = ()

    def __init__(self, M, a, b, center=None):

        super().__init__(center=center)

        self.M = jnp.asarray(M, dtype=float)
        self.a = jnp.asarray(a, dtype=float)
        self.b = jnp.asarray(b, dtype=float)


    def _evaluate(self, position, t):

        x, y, z = position
        R = jnp.sqrt(x**2 + y**2)
        B = jnp.sqrt(z**2 + self.b**2)
        denom = jnp.sqrt(R**2 + (self.a + B)**2)

        return -G * self.M / denom









class PlummerPotential(PotentialBase):

    _params = ("M", "b")
    _static = ()
    
    def __init__(self, M, b, center=None):
        
        super().__init__(center=center)

        self.M = jnp.asarray(M, dtype=float)
        self.b = jnp.asarray(b, dtype=float)


    def _evaluate(self, position, t):

        r = jnp.sqrt(jnp.dot(position, position) + EPS**2)
        denom = jnp.sqrt(r**2 + self.b**2)

        return -G * self.M / denom







# def multipole_potential(position, A, dA, lmax, symmetry, rmin, rmax, gridSizeR):

    

#     indices = harmonics.harmonic_indices(lmax, symmetry)

#     l = jnp.array([l for l, m in indices], dtype=float)

#     A, dA = jnp.asarray(A), jnp.asarray(dA)

#     if A.shape != dA.shape:
#         raise ValueError("A and dA must have the same shape")

#     if A.ndim == 1:
#         A = A[:, jnp.newaxis]
#         dA = dA[:, jnp.newaxis]


#     expected_shape = (gridSizeR, len(indices))
#     if A.shape != expected_shape or dA.shape != expected_shape:
#         raise ValueError("A and dA must have shape (gridSizeR, len(indices))")


#     lnr0 = jnp.log(rmin)
#     lnr1 = jnp.log(rmax)

#     h = (lnr1 - lnr0) / (gridSizeR - 1)
#     P, R = hermite.spline_matrices(gridSizeR, h)

#     ddA = hermite.second_deriv(A, dA, P, R)

#     r = jnp.sqrt(jnp.dot(position, position) + EPS**2) 
#     lnr = jnp.log(r)

#     xhat = position / r

#     Ylm = harmonics.spherical_harmonics(xhat, indices)

#     Alnr = hermite.quintic_hermite_spline(lnr, A, dA, ddA, rmin, rmax, gridSizeR)
    
#     inner, outer = _sph_extrapolation(lnr, A, dA, lnr0, lnr1, l)


#     coefs = jnp.where(lnr < lnr0, inner, jnp.where(lnr > lnr1, outer, Alnr))

#     return jnp.dot(coefs, Ylm)



   




