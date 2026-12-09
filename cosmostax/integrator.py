import jax
import jax.numpy as jnp
import jax.lax as lax
import numpy as np
from functools import partial





def leapfrog_step(w, acc_old, potential, t, dt):
    """Perform a single leapfrog integration step.

    Args:
        w: Current phase space coordinates of the particle.
        acc_old: Acceleration at the current position.
        potential: Function that computes the potential given a position.
        dt: Time step for the integration.

    Returns:
        Updated phase space vector and acceleration after the leapfrog step.
    """

    position = w[:3]
    velocity = w[3:]

    # Half-step kick
    velocity_half = velocity + 0.5 * dt * acc_old

    # Full-step drift
    new_position = position + dt * velocity_half

    # Half-step kick
    acceleration_new = -jax.grad(potential)(new_position, t + dt)
    new_velocity = velocity_half + 0.5 * dt * acceleration_new

    w_new = jnp.concatenate([new_position, new_velocity])

    

    return (w_new, acceleration_new)



@partial(jax.jit, static_argnames=("t", "dt", "return_traj"))
def integrate_orbit(potential, w0, t, t0=0.0, dt=1e-4, return_traj=True):
    """Integrate the orbit of a particle in a given potential.

    Args:
        potential: Function that computes the potential given a position.
        w0: Initial state vector (position and velocity).
        t0: Initial starting time. Only affects behavior for a time-dependent potential.
        t: Total integration time. A negative value will integrate backwards in time.
        dt: Time step for the integration. Default is 1e-4.
        return_traj: If True, save the trajectory at each time step; otherwise, only return the position.

    Returns:
        Either a (6,) array of the final position and velocity or and (N, 7) array of the full trajectory (time + 
        phase space coordinates).
    """

    if t == 0:
        raise ValueError("Integration time t cannot be zero.")

    w0 = jnp.asarray(w0, dtype=float)
    acc0 = -jax.grad(potential)(w0[:3], t0)

    n_steps = np.ceil(abs(t) / dt)
    step = t / n_steps
    times = t0 + jnp.arange(n_steps) * step



    def body(carry, t_i):
        w, acc = carry
        w_new, acc_new = leapfrog_step(w, acc, potential, t_i, step)
        return ((w_new, acc_new), w_new)

    (w_final, _), w_history = lax.scan(body, (w0, acc0), times)

    trajectory = jnp.vstack([w0, w_history])
    times_out = t0 + jnp.arange(n_steps + 1) * step
    

    return (times_out, trajectory) if return_traj else w_final


    


    
   
    
