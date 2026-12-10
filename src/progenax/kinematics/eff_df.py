"""
EFF (Elson-Fall-Freeman 1987) isotropic velocity DF via Eddington inversion.

The EFF profile rho(r) = rho_0 (1 + (r/a)^2)^(-gamma/2) has no closed-form DF, so we
build the exact isotropic ergodic DF f(E) from the density via the Eddington formula:

    f(E) = 1/(sqrt(8) pi^2) [ int_0^E (d^2 rho/d Psi^2)/sqrt(E - Psi) dPsi
                              + (d rho/d Psi)|_{Psi=0} / sqrt(E) ],

where Psi(r) is the relative potential (Psi(r_t)=0). The speed at radius r is then drawn
from g(v) ∝ v^2 f(Psi(r) - v^2/2) on [0, v_esc = sqrt(2 Psi(r))], isotropic directions.
The singular Eddington integral is evaluated with the substitution u = sqrt(E - Psi),
which removes the integrable 1/sqrt singularity.

Equilibrium fidelity: the EFF is an *empirical* density (not a DF model), so a sharply
truncated EFF is only approximately stationary. For mild truncation (e.g. gamma=5) the
sampled cluster is virial to ~1% (Q ~ 0.495); for the steep gamma=3 default, whose mass
diverges logarithmically, severe truncation leaves it ~5-8% sub-virial. This is intrinsic
to truncating an empirical profile, not a DF error. (For a strict lowered-DF equilibrium,
use the King model.)
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.quad import cumulative_trapezoid
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics.eddington import (
    assign_om_directions,
    eddington_invert,
    sample_speed_from_f_table,
)
from progenax.profiles.density_poisson import _mean_enclosed_terms

_N_R = 6000  # radial grid for potential / density tabulation
_N_E = 1000  # energy grid for f(E)


def _eff_eddington_table(a, gamma, r_t, r_a=None, n_r=_N_R, n_e=_N_E):
    """Tabulate the EFF potential and ``sqrt(E) f(E)`` with G=1, rho_0=1.

    Radial grid ``r = 1e-5 a + (r_t - 1e-5 a) u^2`` (nodes concentrated in the core;
    the inner cutoff is relative to the profile scale, so changing length units
    preserves the table). The density derivatives in ``x = r^2`` are closed form and
    the Poisson terms cancellation-free (:func:`_mean_enclosed_terms`), so the
    Eddington integrand is exact at every node.

    With anisotropy_radius r_a set, the *potential* Psi(r) still comes from the true
    EFF density rho, but the DF is the Eddington inversion of the Osipkov-Merritt
    *augmented* density rho_Q = (1 + r^2/r_a^2) rho (Merritt 1985, Eqs. 9-11). r_a=None
    recovers the isotropic Eddington DF exactly (rho_Q = rho).

    Returns ``(r, Psi, E_grid, F_grid, mu, margin)`` with ``margin`` the
    realizability margin ``min_E (F + |F - F_half|) / max|F|`` (``F_half`` from every
    other radial node); negative means the DF is negative beyond resolution.
    """
    r0 = 1e-5 * a
    r = r0 + (r_t - r0) * jnp.linspace(0.0, 1.0, n_r) ** 2
    h = gamma / 2.0
    base = 1.0 + r**2 / a**2
    rho = base**-h
    rho_x = -h / a**2 * base ** (-h - 1.0)
    rho_xx = h * (h + 1.0) / a**4 * base ** (-h - 2.0)

    inner = cumulative_trapezoid(rho * r**2, x=r)  # int_0^r rho s^2 ds
    tail = cumulative_trapezoid(rho * r, x=r)  # int_0^r rho s ds
    outer = tail[-1] - tail  # int_r^{r_t} rho s ds
    Phi = -4.0 * jnp.pi * (inner / r + outer)  # gravitational potential (G=1, rho_0=1)
    Psi = Phi[-1] - Phi  # relative potential, Psi(r_t)=0, increases inward
    mu = inner[-1]  # int_0^{r_t} rho s^2 ds (dimensionless mass / 4pi)

    mbar, kbar = _mean_enclosed_terms(r, rho, rho_x)
    args = (r, rho, rho_x, rho_xx, Psi, -mbar / 2.0, -2.0 * jnp.pi * kbar)
    E_grid, F_grid = eddington_invert(*args, r_a=r_a, n_e=n_e)
    coarse = tuple(jnp.concatenate((q[:-1:2], q[-1:])) for q in args)
    _, F_half = eddington_invert(*coarse, r_a=r_a, n_e=n_e)
    margin = jnp.min(F_grid + jnp.abs(F_grid - F_half)) / jnp.max(jnp.abs(F_grid))
    return r, Psi, E_grid, F_grid, mu, margin


class EFFVelocityDF(eqx.Module):
    """
    EFF (Elson-Fall-Freeman 1987) velocity DF via Eddington inversion.

    Samples the tabulated ergodic DF f(E) of the (truncated) EFF density. The central
    velocity scale is fixed self-consistently from (G, M_total, a, gamma, r_t), so no
    external virial rescale is needed.

    .. warning::
       A hard truncation leaves an edge density rho_t = rho(r_t) > 0 that no
       ergodic f(E) carries: the Eddington DF represents rho - rho_t, so speeds are
       drawn with sigma_DF^2 = (rho sigma_J^2 - rho_t Psi)/(rho - rho_t), below the
       Jeans dispersion, while positions follow rho. The sampled cluster is then
       sub-virial by a predictable amount,
       Q = T/|W| = (1/2) int rho sigma_DF^2 dV / int rho sigma_J^2 dV:
       Q = 0.4513 for the DEFAULT (gamma=3, r_t=10a; 10% sub-virial), 0.4897 for
       gamma=4, 0.4984 for gamma=5 (truncated Plummer) at r_t=10a, and 0.49999 at
       r_t=100a. The draw reproduces these to 1e-5 and sampled clusters agree
       within their sampling error (test_eff_physics). It is only approximately
       stationary; for a strict lowered-DF equilibrium use King/Michie/LIMEPY.

    With ``anisotropy_radius`` (r_a) set, the DF is the Osipkov-Merritt radially
    anisotropic model for the same EFF density: f = f(Q), Q = E + J^2/2r_a^2, built by
    Eddington inversion of the augmented density rho_Q = (1 + r^2/r_a^2) rho (Merritt
    1985). The realised anisotropy is beta(r) = r^2/(r^2 + r_a^2). r_a=None is isotropic.

    Attributes:
        a: Scale radius [length units], must match the spatial profile
        gamma: Power-law index
        r_t: Tidal/truncation radius [length units]
        anisotropy_radius: Osipkov-Merritt radius r_a, or None for isotropic
        r_grid, Psi_grid: relative potential Psi(r), tabulated with G=1, rho_0=1
        E_grid, F_grid: tabulated ``sqrt(E) f(E)`` on ``[0, Psi0]`` (augmented
            density if anisotropic); finite at ``E = 0`` where the truncation term
            makes ``f ~ E^{-1/2}``
        mu: int_0^{r_t} rho_tilde r^2 dr (sets rho_0 = M_total / (4 pi mu))

    Notes:
        The 6000-node radial table starts at 1e-5 times a. Changing all length
        scales together preserves its fractional cutoff; the 1000 energy nodes
        and the speed-angle nodes are unchanged. This numerical unit-covariance
        convention does not remove the hard-truncation limitation above.

    References:
        Elson, Fall & Freeman (1987), ApJ, 323, 54
        Binney & Tremaine (2008), "Galactic Dynamics", 2nd ed., Eq. 4.46 (Eddington)
        Merritt (1985), AJ, 90, 1027 (Osipkov-Merritt anisotropy)
    """

    a: Float[Array, ""]
    gamma: Float[Array, ""]
    r_t: Float[Array, ""]
    anisotropy_radius: Float[Array, ""] | None
    r_grid: Float[Array, "n_r"]
    Psi_grid: Float[Array, "n_r"]
    E_grid: Float[Array, "n_e"]
    F_grid: Float[Array, "n_e"]
    mu: Float[Array, ""]

    def __init__(
        self,
        a: ArrayLike = 1.0,
        gamma: ArrayLike = 3.0,
        r_t: ArrayLike = 10.0,
        anisotropy_radius: ArrayLike | None = None,
    ):
        self.a = jnp.asarray(a)
        self.gamma = jnp.asarray(gamma)
        self.r_t = jnp.asarray(r_t)
        self.anisotropy_radius = (
            None if anisotropy_radius is None else jnp.asarray(anisotropy_radius)
        )
        r, Psi, E_grid, F_grid, mu, margin = _eff_eddington_table(
            a, gamma, r_t, anisotropy_radius
        )
        # Refuse a DF that is negative beyond its grid-doubling error: too small an
        # r_a asks for more radial anisotropy than the density can support with
        # f >= 0 (Merritt 1985). Checked whenever the margin is concrete; under
        # tracing the speed draw returns NaN for any star whose table has negative
        # weight, so no unphysical model is ever sampled silently.
        try:
            margin_f = float(margin)
        except (jax.errors.ConcretizationTypeError, TypeError):
            margin_f = None
        if margin_f is not None and not margin_f >= 0.0:
            raise ValueError(
                f"EFF Eddington DF is negative beyond its grid-doubling error "
                f"(margin {margin_f:.2e}) for anisotropy_radius={anisotropy_radius}, "
                f"gamma={gamma}, r_t={r_t}: the density cannot be supported with "
                f"f >= 0. Increase anisotropy_radius."
            )
        self.r_grid = r
        self.Psi_grid = Psi
        self.E_grid = E_grid
        self.F_grid = F_grid
        self.mu = mu

    def sample_velocities(
        self,
        positions: Float[Array, "N 3"],
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        G: float,
    ) -> Float[Array, "N 3"]:
        """
        Sample velocities from the EFF Eddington DF.

        At radius r the speed is drawn from g(s) ∝ s^2 f(Psi(r) - s^2/2) via a
        differentiable tabulated inverse-CDF; the physical velocity scale is sqrt(kappa),
        kappa = G rho_0 = G M_total / (4 pi mu). Directions are isotropic when
        anisotropy_radius is None, else the Osipkov-Merritt stretched split (Merritt 1985).

        G is REQUIRED (explicit-units policy; e.g. ``STELLAR.G``).
        """
        N = positions.shape[0]
        M_total = jnp.sum(masses)
        radii = jnp.linalg.norm(positions, axis=1)

        Psi_r = jnp.interp(
            radii, self.r_grid, self.Psi_grid, left=self.Psi_grid[0], right=0.0
        )
        kappa = G * M_total / (4.0 * jnp.pi * self.mu)

        key_speed, key_dir = jax.random.split(key)
        speed_keys = jax.random.split(key_speed, N)
        s = jax.vmap(
            lambda k, p: sample_speed_from_f_table(k, p, self.E_grid, self.F_grid)
        )(speed_keys, Psi_r)
        speeds = jnp.sqrt(kappa) * s

        r_a = None if self.anisotropy_radius is None else self.anisotropy_radius
        return assign_om_directions(key_dir, positions, speeds, r_a)


__all__ = ["EFFVelocityDF"]
