"""
Smooth IMF families: Maschberger, TaperedPowerLaw, Schechter.

Maschberger uses an analytic primitive and inverse CDF for alpha != 1,
beta != 1 and positive mass scale/support. TaperedPowerLaw and Schechter
integrate their CDF by composite Gauss-Legendre in ln m (exact to < 1e-14 and
consistent with ``logpdf``) and inherit BaseIMF's certified inverse CDF. Their
mean masses still use the base class's separate log-spaced trapezoidal integral.

These numerical paths have different precision and derivative contracts.
The IMF validation owners record the tested configurations; a smooth density
alone does not certify every parameter or boundary derivative.
"""

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float

from .base import BaseIMF


# Composite Gauss-Legendre resolution for the smooth-IMF CDFs. Measured against
# 40-digit mpmath quadrature (tests/unit/imf/test_smooth.py): the CDF is exact to
# |dF/F| < 1e-14 over [m_min, m] for log-mass ranges up to ln(1e5) and taper
# sharpness beta <= 6, and halving the cell width changes F by < 1e-15.
_GL_CELLS = 512
_GL_NODES = 8


def _composite_gl_cdf_unnorm(log_pdf_fn, m, m_min, m_max, n_cells: int = _GL_CELLS):
    """Unnormalized CDF ``int_{m_min}^m pdf dm'`` by composite Gauss-Legendre in ln m.

    The log-mass interval is split into ``n_cells`` equal cells; each cell integral
    of ``pdf(m) m`` over ``t = ln m`` uses an 8-node Gauss-Legendre rule, and a query
    adds the partial-cell integral from the cell's left edge to ``ln m`` with the
    same rule. The result is continuous across cell edges, its derivative in ``m``
    equals ``pdf(m)`` to quadrature accuracy (so the inverse-CDF implicit derivative
    is consistent with ``logpdf``), and it is differentiable in the IMF parameters.
    Queries below ``m_min`` give 0 and above ``m_max`` the total.
    """
    x_gl, w_gl = np.polynomial.legendre.leggauss(_GL_NODES)
    x_gl = jnp.asarray(x_gl)
    w_gl = jnp.asarray(w_gl)
    t_lo = jnp.log(m_min)
    t_hi = jnp.log(m_max)
    width = (t_hi - t_lo) / n_cells

    def integrand(t):
        return jnp.exp(log_pdf_fn(jnp.exp(t)) + t)

    def gl(a, b):
        half = 0.5 * (b - a)
        nodes = 0.5 * (a + b)[..., None] + half[..., None] * x_gl
        return half * jnp.sum(w_gl * integrand(nodes), axis=-1)

    edges = t_lo + width * jnp.arange(n_cells + 1)
    cell = gl(edges[:-1], edges[1:])
    f_nodes = jnp.concatenate([jnp.zeros(1, dtype=cell.dtype), jnp.cumsum(cell)])

    m = jnp.asarray(m)
    t = jnp.log(jnp.where((m > m_min) & (m < m_max), m, jnp.exp(t_lo + 0.5 * width)))
    k = jnp.clip(jnp.floor((t - t_lo) / width).astype(jnp.int32), 0, n_cells - 1)
    left = t_lo + width * k
    inside = f_nodes[k] + gl(left, t)
    return jnp.where(m <= m_min, 0.0, jnp.where(m >= m_max, f_nodes[-1], inside))


class Maschberger(BaseIMF):
    """Maschberger (2013) smooth IMF.

    Single formula bridging lognormal turnover at low mass and
    power-law tail at high mass.

    PDF: f(m) ∝ (m/μ)^(-α) * (1 + (m/μ)^(1-α))^(-β)

    Default parameters from Maschberger (2013) Table 1 (canonical single-star IMF):
        mu = 0.2 M_sun (scale parameter, not the PDF peak mass itself)
        alpha = 2.3 (high-mass slope; Kroupa/Chabrier canonical, not Salpeter's 2.35)
        beta = 1.4 (low-mass turnover; gives effective low-mass slope γ=α+β(1-α)=0.48)

    Note on m_max: Maschberger (2013) Table 1 adopts the fiducial upper limit
    m_u = 150 M_sun; these limits "are only needed for the normalization" (Table 1
    caption). progenax defaults to 0.08-100 M_sun (stars from the hydrogen-burning limit
    to the upper end of the Tout+1996 ZAMS fits, which assign stellar radii); the
    limits set only the normalization. Pass m_min=0.01, m_max=150.0 for the paper's
    fiducial range.

    Reference:
        Maschberger, T. (2013), MNRAS, 429, 1725
        "On the function describing the stellar initial mass function"
    """

    mu: float = 0.2  # Scale parameter [M_sun] (Maschberger 2013 Table 1)
    alpha: float = 2.3  # High-mass slope (canonical; cf. Salpeter 2.35)
    beta: float = 1.4  # Low-mass turnover
    m_min: float = 0.08  # progenax default: hydrogen-burning limit (paper fiducial m_l = 0.01)
    m_max: float = 100.0  # progenax default (paper fiducial m_u = 150; normalization-only)

    def _logpdf_unnorm(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Unnormalized log-PDF.

        log f(m) = -α * log(m/μ) + (-β) * log(1 + (m/μ)^(1-α))
                 = -α * log(m) + α * log(μ) - β * log(1 + (m/μ)^(1-α))
        """
        x = m / self.mu
        # -α * log(m/μ)
        term1 = -self.alpha * jnp.log(x + 1e-30)
        # -β * log(1 + x^(1-α))
        term2 = -self.beta * jnp.log1p(x ** (1 - self.alpha))
        return term1 + term2

    def _primitive(self, m: ArrayLike) -> Float[Array, "..."]:
        """Antiderivative P(m) such that dP/dm = p̃(m).

        For Maschberger PDF: p̃(m) = (m/μ)^(-α) × [1 + (m/μ)^(1-α)]^(-β)

        Primitive: P(m) = μ / [(1-β)(1-α)] × [1 + (m/μ)^(1-α)]^(1-β)

        Valid for β ≠ 1 and α ≠ 1.
        """
        x = jnp.asarray(m) / self.mu  # Dimensionless mass
        u = x ** (1 - self.alpha)  # Auxiliary variable

        # Compute primitive
        coeff = self.mu / ((1 - self.beta) * (1 - self.alpha))
        P = coeff * (1 + u) ** (1 - self.beta)

        return P

    def _cdf_unnorm(self, m: ArrayLike) -> Float[Array, "..."]:
        """Unnormalized CDF via analytical primitive.

        Uses the analytical antiderivative for exact, fast computation.
        """
        P_m = self._primitive(m)
        P_min = self._primitive(self.m_min)
        return P_m - P_min

    def _ppf_analytical(self, u: Float[Array, "..."]) -> Float[Array, "..."]:
        """Analytical inverse CDF - no Newton iteration needed.

        Inverts: F(m) = [P(m) - P_min] / [P_max - P_min]

        Solution derivation:
            1. P_target = P_min + u × (P_max - P_min)
            2. From primitive: P = coeff × [1 + (m/μ)^(1-α)]^(1-β)
            3. Solve for m:
               [1 + (m/μ)^(1-α)]^(1-β) = P_target / coeff
               1 + (m/μ)^(1-α) = (P_target / coeff)^(1/(1-β))
               (m/μ)^(1-α) = (P_target / coeff)^(1/(1-β)) - 1
               m = μ × [(P_target / coeff)^(1/(1-β)) - 1]^(1/(1-α))

        Args:
            u: Uniform random variables in [0, 1]

        Returns:
            Masses sampled from Maschberger IMF
        """
        # Compute primitive values at bounds
        P_min = self._primitive(jnp.asarray(self.m_min))
        P_max = self._primitive(jnp.asarray(self.m_max))

        # Target primitive value
        P_target = P_min + u * (P_max - P_min)

        # Invert primitive formula
        # P = coeff * [1 + u_val]^(1-β) where u_val = (m/μ)^(1-α)
        coeff = self.mu / ((1 - self.beta) * (1 - self.alpha))

        # Step 1: [1 + u_val]^(1-β) = P_target / coeff
        bracket = P_target / coeff

        # Step 2: 1 + u_val = bracket^(1/(1-β))
        one_plus_u = bracket ** (1.0 / (1 - self.beta))
        u_val = one_plus_u - 1

        # Step 3: u_val = (m/μ)^(1-α), so m = μ × u_val^(1/(1-α))
        x = u_val ** (1.0 / (1 - self.alpha))
        m = self.mu * x

        # Clip to ensure domain [m_min, m_max]
        return jnp.clip(m, self.m_min, self.m_max)

    def ppf(self, u: Float[Array, "..."]) -> Float[Array, "..."]:
        """Inverse CDF using analytical formula.

        Args:
            u: Uniform random variables in [0, 1]

        Returns:
            Masses sampled from Maschberger IMF
        """
        return self._ppf_analytical(u)


class TaperedPowerLaw(BaseIMF):
    """Tapered Power Law IMF.

    PDF: f(m) ∝ m^(-α) * (1 - exp(-(m/m_peak)^β))

    The exponential taper suppresses low masses below m_peak,
    creating a smooth turnover. Functional form: the tapered power law of
    Parravano, McKee & Hollenbach (2011) (cf. Maschberger 2013, Eq. 12).

    No closed-form CDF inverse: the CDF is a composite Gauss-Legendre integral
    and ``ppf`` is the inherited certified inverse-CDF solver (unlike
    Maschberger, which has an analytic quantile). Differentiable and JIT-safe.

    Attributes:
        alpha: Power-law slope (default: 2.3, canonical high-mass)
        m_peak: Turnover/peak mass [M_sun]
        beta: Taper sharpness (higher = sharper cutoff)
    """

    alpha: float = 2.3
    m_peak: float = 0.3  # Turnover mass [M_sun]
    beta: float = 2.0  # Taper sharpness
    m_min: float = 0.08
    m_max: float = 100.0

    def _logpdf_unnorm(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Unnormalized log-PDF."""
        x = m / self.m_peak
        powerlaw = -self.alpha * jnp.log(m + 1e-30)
        # expm1 retains the specified smooth law even when the taper is small.
        taper_arg = x**self.beta
        taper = jnp.log(-jnp.expm1(-taper_arg))
        return powerlaw + taper

    def _cdf_unnorm(self, m: ArrayLike) -> Float[Array, "..."]:
        """Unnormalized CDF by composite Gauss-Legendre in ln m (exact to < 1e-14).

        The analytic primitive needs an incomplete gamma function of negative shape
        (alpha > 1), whose recurrence is numerically unstable.
        """
        return _composite_gl_cdf_unnorm(self._logpdf_unnorm, m, self.m_min, self.m_max)


class Schechter(BaseIMF):
    """Schechter function with exponential high-mass cutoff.

    PDF: f(m) ∝ m^(-α) * exp(-m/m_star)

    Originally developed for galaxy luminosity functions (Schechter 1976),
    also used for IMFs in extreme environments or IGIMF theory.

    No closed-form CDF inverse: the CDF is a composite Gauss-Legendre integral and
    ``ppf`` is the inherited certified inverse-CDF solver. Differentiable/JIT-safe.

    WARNING: Default parameters (α=2.3, m_star=100) give a function
    that is essentially just a power-law since the cutoff is far above
    where the power-law already suppresses high masses.

    For stellar IMFs with meaningful high-mass cutoff, consider:
        - α = 1.0-1.5 (flatter slope)
        - m_star = 10-50 M_sun (relevant cutoff scale)

    Example:
        >>> # IGIMF-style with cluster-dependent upper mass limit
        >>> imf = Schechter(alpha=1.35, m_star=m_max_from_cluster_mass(M_cluster))

    Attributes:
        alpha: Power-law slope (default: 2.3, Salpeter-like)
        m_star: Exponential cutoff mass [M_sun] (default: 100)
    """

    alpha: float = 2.3
    m_star: float = 100.0  # Exponential cutoff mass [M_sun]
    m_min: float = 0.08
    m_max: float = 100.0

    def _logpdf_unnorm(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Unnormalized log-PDF."""
        return -self.alpha * jnp.log(m + 1e-30) - m / self.m_star

    def _cdf_unnorm(self, m: ArrayLike) -> Float[Array, "..."]:
        """Unnormalized CDF by composite Gauss-Legendre; see TaperedPowerLaw._cdf_unnorm."""
        return _composite_gl_cdf_unnorm(self._logpdf_unnorm, m, self.m_min, self.m_max)


__all__ = ["Maschberger", "TaperedPowerLaw", "Schechter"]
