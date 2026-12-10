"""Differentiable binary population models for gradient-based inference.

Each primary is binary with probability f_b(m1; a, b, c), drawn as a hard label
(``u_binary < f_b``). The mass ratio is a reparameterized draw from a power law, so
its parameters have pathwise derivatives. The binary-fraction parameters reach an
observable only through the labels; their exact, unbiased derivative is the
single-label replacement (measure-valued) term of
:func:`jaxstro.numerics.gradient_estimators.bernoulli_label_surrogate`, used by
:meth:`DifferentiableBinaryModel.expectation_surrogate`. It holds for any
observable, including non-additive ones (blending, mass segregation, ranks).

References:
    Moe & Di Stefano (2017) ApJS 230, 15 — mass-dependent binary statistics
    Mohamed et al. (2020) JMLR 21, 132, Sec. 6 — measure-valued derivatives
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from jaxstro.numerics.gradient_estimators import bernoulli_label_surrogate

from progenax.numerics import power_integral_stable, power_ppf_stable


class DifferentiableBinaryFraction(eqx.Module):
    """Smooth mass-dependent binary fraction via logistic regression.

    Models f_b(m) = sigmoid(a + b * log10(m) + c * log10(m)^2), a smooth
    approximation to the Moe & Di Stefano (2017) step function.

    Fully differentiable w.r.t. parameters (a, b, c).

    Args:
        a: log-odds intercept
        b: log-odds linear slope with log10(mass)
        c: log-odds quadratic term (captures flattening at low mass)
    """

    a: float
    b: float
    c: float = 0.0

    def __call__(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Compute binary fraction for given mass(es).

        Args:
            m: primary mass in Msun (scalar or array)

        Returns:
            f_b in (0, 1)
        """
        log_m = jnp.log10(jnp.maximum(m, 1e-10))
        log_odds = self.a + self.b * log_m + self.c * log_m**2
        return jax.nn.sigmoid(log_odds)

    def probability(self, masses, radii=None):
        """BinaryFractionModel protocol: f_bin(masses) (radii ignored)."""
        return self(masses)

    @classmethod
    def from_moe2017(cls) -> "DifferentiableBinaryFraction":
        """Factory: a smooth quadratic-logit fit to the MassDependentBinaryFraction steps.

        Weighted least-squares fit of logit(f_b) = a + b*log10(m) + c*log10(m)^2 to the
        MassDependentBinaryFraction step values (the Moe+2017 Table 13-derived multiplicity
        fractions; see that class). The quadratic term captures the low-mass flattening.
        Agreement is ≲3% at representative (bin-centre) masses, rising to ~6% near the step
        discontinuities (a continuous curve cannot match a step exactly at its edge).

        Returns:
            DifferentiableBinaryFraction with the fitted (a, b, c)
        """
        return cls(a=-0.2799, b=1.4170, c=0.4755)


class DifferentiableBinaryModel(eqx.Module):
    """Binary population with hard labels and exact parameter derivatives.

    Two components:

    1. Binary fraction f_b(m; a, b, c) via :class:`DifferentiableBinaryFraction`.
    2. Mass ratio q ~ q^gamma on [q_min, 1] with gamma(m) = c + d log10(m).

    The uniform draws ``(u_binary, u_q)`` are the realization. q is a smooth function
    of (c, d) at fixed ``u_q``; the labels ``u_binary < f_b`` are hard, and the
    derivative of an expectation with respect to (a, b, c) comes from
    :meth:`expectation_surrogate`.

    **q_min = 0.1 (provenance).** Moe & Di Stefano (2017, ApJS 230, 15; held PDF
    ``moe2017.pdf``, SHA-256 ``4328746e...89c94a9``) fit p_q ∝ q^gamma with
    gamma_smallq on 0.1 < q < 0.3 and gamma_largeq on 0.3 < q < 1.0 (Sec. 2, p. 4);
    their multiplicity frequencies are defined for q > 0.1 (Table 1, p. 3); and the
    distribution holds "down to some threshold q≈0.1, below which the observations
    are insensitive and/or incomplete" (p. 22). A user q_min < 0.1 extrapolates
    below the measured range.

    The single linear gamma(log10 m) is a reduction of Moe & Di Stefano's broken
    power law in q (one slope per primary mass, no break at q = 0.3). The q law
    stays proper for any gamma (finite support [q_min, 1]) and the sampler is smooth
    through gamma = -1.

    **Primaries above ``m1_max_measured`` (default 28 Msun).** Moe & Di Stefano's
    most massive bin is O-type, M1 > 16 Msun, one population evaluated at 28 Msun
    (p. 35), and Sana et al. (2012) find no mass trend among O stars above 15 Msun.
    Both f_b and gamma are therefore evaluated at min(m1, m1_max_measured): the O-star
    statistics hold above it rather than the fitted trends being extrapolated (the
    Moe+2017 factory's gamma would otherwise reach -1.3 at 100 Msun, favouring
    low-q companions, against Sana's nearly flat q for O binaries).

    Args:
        binary_fraction: DifferentiableBinaryFraction instance
        gamma_intercept: power-law q slope intercept (c)
        gamma_slope: power-law q slope mass dependence (d)
        q_min: lower mass-ratio bound (default 0.1, the Moe+2017 measured limit)
        m1_max_measured: primary mass [Msun] above which the statistics are held at
            their value there (default 28, Moe & Di Stefano's O-star evaluation mass)
    """

    binary_fraction: DifferentiableBinaryFraction
    gamma_intercept: float
    gamma_slope: float
    q_min: float = 0.1
    m1_max_measured: float = 28.0

    def _m1_statistics(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Primary mass at which the multiplicity statistics are evaluated."""
        return jnp.minimum(m1, self.m1_max_measured)

    def binary_probability(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Probability f_b(m1) that each primary has a companion."""
        return self.binary_fraction(self._m1_statistics(m1))

    def mass_ratio(self, m1: Float[Array, "N"], u_q: Float[Array, "N"]) -> Float[Array, "N"]:
        """Mass ratio q = F^{-1}(u_q) of q^gamma(m1) on [q_min, 1], smooth in (c, d)."""
        gamma = self.gamma_intercept + self.gamma_slope * jnp.log10(self._m1_statistics(m1))
        # Normalized power-law PPF over [q_min, 1.0], smooth through gamma = -1
        # (exponent e = gamma + 1 = 0 uses expm1/log1p limits in power_*_stable).
        e = gamma + 1.0
        norm = power_integral_stable(self.q_min, 1.0, e)
        return power_ppf_stable(self.q_min, u_q * norm, e)

    def sample_systems(
        self,
        m1: Float[Array, "N"],
        u_binary: Float[Array, "N"],
        u_q: Float[Array, "N"],
    ) -> tuple:
        """Secondary masses and hard binary labels for a fixed realization.

        Args:
            m1: primary masses (N,) [Msun], positive
            u_binary: fixed uniform draws for the binary label (N,)
            u_q: fixed uniform draws for the mass ratio (N,)

        Returns:
            m2: companion masses q m1 (N,), defined for every primary; use the labels
                to decide which are present
            is_binary: integer labels (N,), 1 where ``u_binary < f_b(m1)``
        """
        f_b = self.binary_probability(m1)
        is_binary = jax.lax.stop_gradient(jnp.where(u_binary < f_b, 1, 0))
        return self.mass_ratio(m1, u_q) * m1, is_binary

    def expectation_surrogate(
        self,
        observable,
        m1: Float[Array, "N"],
        u_binary: Float[Array, "N"],
        u_q: Float[Array, "N"],
        *,
        probes=None,
    ) -> Float[Array, ""]:
        """Scalar whose value is ``observable(m2, is_binary)`` for this realization and
        whose gradient is an unbiased estimate of ``d E[observable] / d theta``.

        The gradient is the pathwise derivative at fixed labels (mass-ratio
        parameters, primary masses) plus, for the binary-fraction parameters,
        ``sum_i (df_b,i/dtheta) [g(i binary) - g(i single)]``. Average it over
        independent realizations for the expectation. ``probes`` (indices drawn
        uniformly with replacement) estimates the sum over primaries without bias.
        First derivatives only.
        """
        m2, is_binary = self.sample_systems(m1, u_binary, u_q)
        return bernoulli_label_surrogate(
            lambda labels: observable(m2, labels),
            self.binary_probability(m1),
            is_binary,
            probes=probes,
        )

    @classmethod
    def moe2017(cls) -> "DifferentiableBinaryModel":
        """Factory with parameters fit to Moe+2017.

        Binary fraction: quadratic-logit fit to Table 13 via
            DifferentiableBinaryFraction.from_moe2017()
            (a=-0.2799, b=1.4170, c=0.4755).
        Mass-ratio slope: linear fit to gamma(m) (c=0.1907, d=-0.7521), q_min = 0.1.

        Returns:
            DifferentiableBinaryModel with Moe+2017-calibrated parameters
        """
        return cls(
            binary_fraction=DifferentiableBinaryFraction.from_moe2017(),
            gamma_intercept=0.1907,
            gamma_slope=-0.7521,
        )
