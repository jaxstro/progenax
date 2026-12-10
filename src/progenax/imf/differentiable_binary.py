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
from jaxstro.numerics.gradient_estimators import bernoulli_label_surrogate
from jaxtyping import Array, Float

from progenax.imf.binary.stellar_companions import M2_MIN_STELLAR
from progenax.numerics import power_integral_stable, power_ppf_stable

# provenance: fitted 2026-12-10 to StellarCompanionJoint (Moe & Di Stefano 2017;
# Duchene & Kraus 2013) by scripts/fit_differentiable_binary.py; see
# DifferentiableBinaryModel.moe2017.
_FIT_LOGIT = (-0.3951, 1.1036, 0.7455)
_FIT_GAMMA = (-0.2103, -0.8020)


class DifferentiableBinaryFraction(eqx.Module):
    """Smooth mass-dependent multiplicity via logistic regression.

    Models MF(m) = sigmoid(a + b * log10(m) + c * log10(m)^2): the fraction of
    primaries with a companion of q >= q_min. In :class:`DifferentiableBinaryModel`
    it is multiplied by the fraction of those companions above 0.08 Msun.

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
        """The multiplicity of :meth:`DifferentiableBinaryModel.moe2017` (see there)."""
        return cls(a=_FIT_LOGIT[0], b=_FIT_LOGIT[1], c=_FIT_LOGIT[2])


class DifferentiableBinaryModel(eqx.Module):
    """Binary population with hard labels and exact parameter derivatives.

    Companions are stellar, m2 >= 0.08 Msun. With q_lo(m) = max(q_min, 0.08/m):

    1. Mass ratio q ~ q^gamma on [q_lo(m), 1] with gamma(m) = c + d log10(m).
    2. Companion probability f_b(m) = MF(m; a, b, c) S(m), where MF is
       :class:`DifferentiableBinaryFraction` (companions with q >= q_min) and
       S(m) = int_{q_lo}^1 q^gamma dq / int_{q_min}^1 q^gamma dq is the fraction of
       them above 0.08 Msun. f_b = 0 at m = 0.08 Msun.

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
    fitted factory gamma would otherwise reach -1.8 at 100 Msun, favouring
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

    def _gamma(self, m1):
        return self.gamma_intercept + self.gamma_slope * jnp.log10(
            self._m1_statistics(m1)
        )

    def _q_lo(self, m1):
        """Smallest mass ratio with a stellar companion; 1 (no companion) at m1 <= 0.08."""
        return jnp.minimum(jnp.maximum(self.q_min, M2_MIN_STELLAR / m1), 1.0)

    def binary_probability(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Probability f_b(m1) that each primary has a stellar companion."""
        e = self._gamma(m1) + 1.0
        stellar = power_integral_stable(self._q_lo(m1), 1.0, e) / power_integral_stable(
            self.q_min, 1.0, e
        )
        return self.binary_fraction(self._m1_statistics(m1)) * stellar

    def mass_ratio(
        self, m1: Float[Array, "N"], u_q: Float[Array, "N"]
    ) -> Float[Array, "N"]:
        """Mass ratio q = F^{-1}(u_q) of q^gamma(m1) on [q_lo(m1), 1], smooth in (c, d)."""
        # Normalized power-law PPF, smooth through gamma = -1 (exponent e = gamma + 1 = 0
        # uses expm1/log1p limits in power_*_stable).
        e = self._gamma(m1) + 1.0
        q_lo = self._q_lo(m1)
        norm = power_integral_stable(q_lo, 1.0, e)
        return power_ppf_stable(q_lo, u_q * norm, e)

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
        """Factory fitted to the stellar-companion law (Moe & Di Stefano 2017 from
        0.8 Msun, Duchene & Kraus 2013 below; :class:`StellarCompanionJoint`).

        Fit on 60 masses log-spaced over 0.085-28 Msun, in two steps:
        (c, d) minimise the mean KL divergence from the law's period-integrated
        p(q | M1); then (a, b, c) of the logit minimise the squared error of f_b(M1).
        Measured agreement: KS distance of the q law median 0.058, max 0.12 (at
        0.14 Msun, where Duchene & Kraus's q^4.2 is steeper than a single slope in
        log M1 can follow); |f_b - f| <= 0.048. A one-slope q law cannot carry Moe &
        Di Stefano's break at q = 0.3 or the twin excess; use :class:`MoeCompanions`
        for forward models that need them.

        Script: ``scripts/fit_differentiable_binary.py``.
        """
        return cls(
            binary_fraction=DifferentiableBinaryFraction.from_moe2017(),
            gamma_intercept=_FIT_GAMMA[0],
            gamma_slope=_FIT_GAMMA[1],
        )
