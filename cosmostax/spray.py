import jax
import jax.numpy as jnp
import numpy as np
from .integrator import integrate_orbit, leapfrog_step
from .constants import G, _CHEN25_MEAN, _L_CHOL
from .potential import PlummerPotential
from functools import partial





def tidal_radius(position, velocity, t, potential, mass):
    """
    Compute the tidal radius at time t for a particle with mass m in a given potential.

    Args:
        position: Position vector of the particle.
        velocity: Velocity vector of the particle.
        t: Time at which to compute the tidal radius.
        potential: Function that computes the potential given a position.
        mass: Mass of the particle.

    Returns:
        Tidal radius of the particle at time t.

    """

    position = jnp.asarray(position)
    velocity = jnp.asarray(velocity)


    L = jnp.cross(position, velocity)

    r = jnp.linalg.norm(position)

    rhat = position / r

    Omega = jnp.linalg.norm(L) / r**2

    Hessian = jax.hessian(potential)(position, t)

    d2Phi_dr2 = rhat @ Hessian @ rhat

    r_tidal = (G * mass / (Omega**2 - d2Phi_dr2))**(1/3.)

    return r_tidal



def local_frame(position, velocity):
    """
    Defines a local co-moving frame at the position of a particle. The frame is defined such that:
    - The x-axis points along the radial direction (from the origin to the particle).
    - The z-axis points along the angular momentum vector (perpendicular to the orbital plane).
    - The y-axis is defined to complete a right-handed coordinate system.

    Args:
        position: Position vector of the particle.
        velocity: Velocity vector of the particle.

    Returns:
        A 3x3 matrix where each row corresponds to the unit vectors of the local frame 
    """

    position = jnp.asarray(position)
    velocity = jnp.asarray(velocity)


    L = jnp.cross(position, velocity)

    Lhat = L / jnp.linalg.norm(L)

    rhat = position / jnp.linalg.norm(position)

    e_x = rhat
    e_z = Lhat
    e_y = jnp.cross(e_z, e_x)

    return jnp.vstack([e_x, e_y, e_z])






def release_ic_chen25(position, velocity, t, potential, mass, z_lead, z_trail):
    """
    Generate initial conditions for two particles released from a progenitor using the Chen et al. (2025) model. One 
    particle is sampled with respect to each Lagrange point. The offsets are drawn from a multivariate normal distribution
    with mean and covariance specified by the Chen et al. (2025) model.

    Args:
        position: Position vector of the progenitor.
        velocity: Velocity vector of the progenitor.
        t: Time at which to release the particles.
        potential: Function that computes the potential given a position.
        mass: Mass of the progenitor (at time t if it is dynamic).
        z_lead: Random vector for the leading particle drawn from a standard normal distribution.
        z_trail: Random vector for the trailing particle drawn from a standard normal distribution.

    Returns:
        A 2D array containing the initial conditions for the two released particles. Each row corresponds to a particle, 
        with the first three columns representing position and the last three columns representing velocity.
    """



    offset_lead = _CHEN25_MEAN + _L_CHOL @ z_lead
    offset_trail = _CHEN25_MEAN + _L_CHOL @ z_trail

    offsets = jnp.vstack([offset_lead, offset_trail])


    r_tidal = tidal_radius(position, velocity, t, potential, mass)
    frame = local_frame(position, velocity)

    r, phi, theta, alpha, beta = offsets.T

    r = jnp.maximum(r, 0.01)
    
    Dr = r * r_tidal
    v_esc = jnp.sqrt(2 * G * mass / Dr)
    Dv = v_esc

    ## pi is the leading arm, 0 is the trailing arm, so we flip the angles to get the correct orientation
    flip = jnp.array([jnp.pi, 0.0])

    phi = jnp.radians(phi) + flip
    theta = jnp.radians(theta)
    alpha = jnp.radians(alpha) + flip
    beta = jnp.radians(beta)

    dx = Dr * jnp.cos(theta) * jnp.cos(phi)
    dy = Dr * jnp.cos(theta) * jnp.sin(phi)
    dz = Dr * jnp.sin(theta)
    dvx = Dv * jnp.cos(beta) * jnp.cos(alpha)
    dvy = Dv * jnp.cos(beta) * jnp.sin(alpha)
    dvz = Dv * jnp.sin(beta)

    offset_pos = jnp.stack([dx, dy, dz], axis=-1) @ frame + position
    offset_vel = jnp.stack([dvx, dvy, dvz], axis=-1) @ frame + velocity

    return jnp.concatenate([offset_pos, offset_vel], axis=-1)



@partial(jax.jit, static_argnames=("ti", "tf", "n_particles", "dt"))
def generate_stream(position, velocity, mass, potential, ti, tf, n_particles, key, dt=1e-4):
    """
    Generate a stream of particles released from a progenitor over a specified time interval.

    Args:
        position: Initial position vector of the progenitor.
        velocity: Initial velocity vector of the progenitor.
        mass: Mass of the progenitor (at time t if it is dynamic).
        potential: Function that computes the potential given a position.
        ti: Initial time for the stream generation.
        tf: Final time for the stream generation.
        n_particles: Number of particles to release from the progenitor.
        key: JAX random key for generating random numbers.
    """


    ## Get initial conditions for the progenitor
    w = jnp.concatenate([position, velocity])

    w0 = integrate_orbit(potential, w, ti - tf, tf, dt=dt)

    t_prog, traj_prog = w0[0][::-1], w0[1][::-1]

    n_rel = n_particles // 2
    k = (len(t_prog) - 1) // n_rel
    idx = np.arange(n_rel) * k

    x_prog = traj_prog[:, :3]
    v_prog = traj_prog[:, 3:]


    k1, k2 = jax.random.split(key)

    release_ics = jax.vmap(release_ic_chen25, in_axes=(0, 0, 0, None, None, 0, 0))(x_prog[idx], v_prog[idx], 
                                                                                   t_prog[idx], potential, mass, 
                                                                                    jax.random.normal(k1, (n_rel, 5)), 
                                                                                    jax.random.normal(k2, (n_rel, 5)))


    pot_sat = PlummerPotential(mass, b=4e-3, center=jnp.column_stack([t_prog, traj_prog[:, :3]]))

    pot_total = potential + pot_sat
    
    release_ics = jnp.reshape(release_ics, (-1, 6))


    release_step = jnp.repeat(idx, 2)

    acc_init = jax.vmap(lambda x, t: -jax.grad(pot_total)(x, t))(release_ics[:, :3], t_prog[release_step])

    @jax.checkpoint
    def body(carry, inputs):
        w, acc = carry
        s, t_s = inputs

        dt = t_prog[s + 1] - t_prog[s]

        w_step, acc_step = jax.vmap(leapfrog_step, in_axes=(0, 0, None, None, None))(w, acc, pot_total, t_s, dt)
        active = s >= release_step

        w_new = jnp.where(active[:, jnp.newaxis], w_step, w)
        acc_new = jnp.where(active[:, jnp.newaxis], acc_step, acc)

        return (w_new, acc_new), None


    (w_final, _), _ = jax.lax.scan(body, (release_ics, acc_init), (jnp.arange(len(t_prog) - 1), t_prog[:-1]))


    return w_final


        

   





    

    



