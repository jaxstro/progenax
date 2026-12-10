"""
EFF (Elson-Fall-Freeman 1987) isotropic velocity DF via Eddington inversion.

The EFF profile rho(r) = rho_0 (1 + (r/a)^2)^(-gamma/2) has no closed-form DF, so we
build the exact isotropic ergodic DF f(E) from the density via the Eddington formula:

    f(E) = 1/(sqrt(8) pi^2) [ int_0^E (d^2 rho/d Psi^2)/sqrt(E - Psi) dPsi
                              + (d rho/d Psi)|_{Psi=0} / sqrt(E) ],

where Psi(r) is the relative potential (Psi(r_t)=0). The speed at radius r is then drawn
from g(v) ∝ v^2 f(Psi(r) - v^2/2) on [0, v_esc = sqrt(2 Psi(r))], isotropic directions.
Potential and DF come from the continuous shared-Poisson solution of the one-component
density (:mod:`progenax.profiles.shared_poisson`): Psi from one error-controlled solve,
each f(E) a converged integral at the exact radii r(Psi).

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
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics.eddington import assign_om_directions
from progenax.kinematics.eddington_df import DF_RTOL, EddingtonDF
from progenax.profiles.eff import EFFProfile
from progenax.profiles.shared_poisson import SharedPoissonSolution


def _eff_eddington_df(a, gamma, r_t, r_a=None):
    """The EFF potential and DF (G = 1, total truncated mass 1).

    With anisotropy_radius r_a set, the *potential* still comes from the true
    EFF density rho, but the DF is the Eddington inversion of the Osipkov-Merritt
    *augmented* density rho_Q = (1 + r^2/r_a^2) rho (Merritt 1985, Eqs. 9-11).
    r_a=None recovers the isotropic Eddington DF exactly (rho_Q = rho).
    """
    pot = SharedPoissonSolution([EFFProfile(a=a, gamma=gamma, r_t=r_t)], [1.0], r_t)
    return pot, EddingtonDF(pot, 0, r_a=r_a)


class EFFVelocityDF(eqx.Module):
    """
    EFF (Elson-Fall-Freeman 1987) velocity DF via Eddington inversion.

    Samples the ergodic Eddington DF f(E) of the (truncated) EFF density, by the
    exact inverse of its speed distribution at each star's potential. The central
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
       r_t=100a. The DF's speed moments reproduce these to 2e-9 and sampled
       clusters agree within their sampling error (test_eff_physics). It is only approximately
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
        potential: the continuous relative potential Psi(r) (G = 1, total mass 1)
        df: the Eddington DF ``sqrt(E) f(E)`` (augmented density if anisotropic),
            finite at ``E = 0`` where the truncation term makes ``f ~ E^{-1/2}``
        mu: int_0^{r_t} rho r^2 dr = 1/(4 pi) in the unit-mass normalization
            (sets the velocity scale kappa = G M_total / (4 pi mu))

    References:
        Elson, Fall & Freeman (1987), ApJ, 323, 54
        Binney & Tremaine (2008), "Galactic Dynamics", 2nd ed., Eq. 4.46 (Eddington)
        Merritt (1985), AJ, 90, 1027 (Osipkov-Merritt anisotropy)
    """

    a: Float[Array, ""]
    gamma: Float[Array, ""]
    r_t: Float[Array, ""]
    anisotropy_radius: Float[Array, ""] | None
    potential: SharedPoissonSolution
    df: EddingtonDF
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
        pot, df = _eff_eddington_df(a, gamma, r_t, anisotropy_radius)
        # Refuse a DF that is negative beyond its quadrature error: too small an
        # r_a asks for more radial anisotropy than the density can support with
        # f >= 0 (Merritt 1985). Refuse an unresolved DF too. Checked whenever
        # concrete; under tracing a negative or unresolved DF yields NaN speeds.
        try:
            margin_f = float(df.margin)
            error_f = float(jnp.maximum(df.quad_error, df.cheb_error))
        except (jax.errors.ConcretizationTypeError, TypeError):
            margin_f = error_f = None
        if margin_f is not None and not margin_f >= 0.0:
            raise ValueError(
                f"EFF Eddington DF is negative beyond its quadrature error "
                f"(margin {margin_f:.2e}) for anisotropy_radius={anisotropy_radius}, "
                f"gamma={gamma}, r_t={r_t}: the density cannot be supported with "
                f"f >= 0. Increase anisotropy_radius."
            )
        if error_f is not None and not error_f <= DF_RTOL:
            raise ValueError(
                f"EFF Eddington DF is not resolved: error {error_f:.2e} exceeds "
                f"{DF_RTOL:.0e} relative to the local DF scale."
            )
        self.potential = pot
        self.df = df
        self.mu = jnp.asarray(1.0 / (4.0 * jnp.pi))

    def sample_velocities(
        self,
        positions: Float[Array, "N 3"],
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        G: float,
    ) -> Float[Array, "N 3"]:
        """
        Sample velocities from the EFF Eddington DF.

        At radius r the speed is drawn from g(s) ∝ s^2 f(Psi(r) - s^2/2) by its
        exact, differentiable inverse CDF; the physical velocity scale is sqrt(kappa),
        kappa = G rho_0 = G M_total / (4 pi mu). Directions are isotropic when
        anisotropy_radius is None, else the Osipkov-Merritt stretched split (Merritt 1985).

        G is REQUIRED (explicit-units policy; e.g. ``STELLAR.G``).
        """
        N = positions.shape[0]
        M_total = jnp.sum(masses)
        radii = jnp.linalg.norm(positions, axis=1)

        Psi_r = self.potential.potential(radii)
        kappa = G * M_total / (4.0 * jnp.pi * self.mu)

        key_speed, key_dir = jax.random.split(key)
        u = jax.random.uniform(key_speed, (N,))
        s = jax.lax.map(
            jax.checkpoint(lambda args: self.df.sample_speed(*args)),
            (u, Psi_r),
            batch_size=32,
        )
        speeds = jnp.sqrt(kappa) * s

        r_a = None if self.anisotropy_radius is None else self.anisotropy_radius
        return assign_om_directions(key_dir, positions, speeds, r_a)


__all__ = ["EFFVelocityDF"]
