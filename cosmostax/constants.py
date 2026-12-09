import math
import jax.numpy as jnp


EPS = 1e-6
PI = math.pi
T2GYR = 0.977792221683525
G = 4.30091727067736e-06




_CHEN25_MEAN = jnp.array([1.6, -30, 0, 20, 0])

_CHEN25_COV = jnp.array([
        [0.1225,   0,   0,  -4.9,   0],
        [     0, 529,   0,     0,   0],
        [     0,   0, 144,     0,   0],
        [  -4.9,   0,   0,   400,   0],
        [     0,   0,   0,     0, 484],    
        ])

_L_CHOL = jnp.linalg.cholesky(_CHEN25_COV)