"""Historical draw fixtures for the Batch-4b binaries/ refactor.

The 4b refactor only RELOCATES code (split population.py into
period/eccentricity/orientation/mass_dependent, clean orbital_state.py, typed
NamedTuple returns, Protocols) and adjusts API signatures (Moe arg order,
pdf/cdf/ppf). It must NOT change any sampled value. These references were
captured from the post-4a code (commit 17666ac) at PRNGKey(0); every sampler
retains the historical entropy layout. On 2026-12-18 the thermal laws' fixed
ceiling e_max = 0.99 became each pair's Roche-lobe ceiling (Anna's choice): their
pins now check the same uniforms, e / ceiling = reference / 0.99. Equivalent stable power-law evaluation
may differ by floating-point rounding; distribution-law checks live separately.
"""

import jax
import jax.numpy as jnp

import progenax  # noqa: F401  (enables float64 at import)
from progenax.binaries import (
    LogisticThermalEccentricity,
    LogNormalPeriod,
    LogUniformPeriod,
    MassDependentBinaryConfig,
    SanaOBPeriod,
    ThermalEccentricity,
    UniformEccentricity,
    sample_isotropic_orientations,
    sample_mass_dependent_orbits,
)

# Frozen references (post-4a, PRNGKey(0), first 4 values).
REFS = {
    "loguniform": [
        2226.675310829189,
        53.74816439619553,
        52792434.40146059,
        39446.1180250208,
    ],
    "lognormal": [
        21211.094517228317,
        988.641220853479,
        948417037.5690745,
        170624.43632659054,
    ],
    "sana": [
        14.824895762165548,
        4.6942636124085935,
        2099.5153502671246,
        45.98166331281892,
    ],
    "sana_neg1": [
        6.897204858829157,
        3.23879853845318,
        1637.4307245036646,
        17.0021256298785,
    ],
    "thermal": [
        0.6404137843560446,
        0.4604249939554343,
        0.9726826635870146,
        0.7503785532025334,
    ],
    "uniform": [
        0.3766114005447478,
        0.19466590914496024,
        0.8687893150070978,
        0.5170504803547542,
    ],
    "moe": [
        0.04419236825544376,
        0.16293176290038544,
        0.7799522037083727,
        0.7260963733245235,
    ],
    "iso_inc": [
        0.3484707345497839,
        1.9494138738695883,
        1.2427514499632522,
        0.18588202222277103,
    ],
    "iso_M": [
        4.715963377161148,
        3.013709286238115,
        6.144430612738175,
        1.2164354418312062,
    ],
    "mdep_P": [
        318.83184588874474,
        8407529.043206416,
        2.47554539654342,
        1187.7021089208833,
    ],
    "mdep_e": [
        0.6294349587055099,
        0.23771526232277707,
        0.036228316321676286,
        0.6665456601344019,
    ],
}


def _assert_eq(name, arr):
    ref = jnp.asarray(REFS[name])
    got = jnp.ravel(arr)[:4]
    # The 4b refactor only relocates code, so samplers must reproduce the frozen
    # post-4a values. We assert equality to a 1e-12 floor rather than bit-exact:
    # a real regression shifts values by >>1e-12, while last-ULP reduction-order
    # drift between JAX/XLA versions (e.g. 0.7.0 vs 0.10.1, ~1e-17) is numerical
    # noise, not a code change. atol=1e-12 is a noise floor, NOT a physics tolerance.
    if name in {"sana", "sana_neg1", "mdep_P"}:
        # Stable log-limit power integrals preserve this law while changing
        # operation order. Measured drift is <19 eps relative in these draws;
        # 64 eps bounds rounding on the period scale, including exp10.
        tolerance = 64.0 * jnp.finfo(ref.dtype).eps * jnp.abs(ref)
        matches = jnp.all(jnp.abs(got - ref) <= tolerance)
    else:
        matches = jnp.allclose(got, ref, rtol=0.0, atol=1e-12)
    assert matches, f"{name}: {list(map(float, got))} != {REFS[name]}"


def test_period_samplers_bit_identical():
    k = jax.random.PRNGKey(0)
    _assert_eq("loguniform", LogUniformPeriod().sample(k, 4))
    _assert_eq("lognormal", LogNormalPeriod().sample(k, 4))
    # Pin the original [0.3, 3.5] range (the 4b-relocation reference). The default
    # log_P_min was changed 0.3 -> 0.15 in 4c-b (Sana 2012 Fig.2); that is tested
    # separately in TestSanaOBPeriodDistribution::test_default_range_is_sana_2012.
    _assert_eq("sana", SanaOBPeriod(log_P_min=0.3).sample(k, 4))
    _assert_eq("sana_neg1", SanaOBPeriod(power=-1.0, log_P_min=0.3).sample(k, 4))


_OLD_CAP = 0.99  # the thermal laws' former fixed ceiling, in the frozen references
_P4 = jnp.array([5.0, 50.0, 500.0, 5000.0])


def _assert_scaled(name, got_over_cap):
    """e / ceiling reproduces the frozen draw / 0.99: the same uniforms."""
    ref = jnp.asarray(REFS[name]) / _OLD_CAP
    got = jnp.ravel(got_over_cap)[:4]
    assert jnp.allclose(got, ref, rtol=0.0, atol=1e-12), (
        f"{name}: {list(map(float, got))} != {list(map(float, ref))}"
    )


def test_eccentricity_samplers_bit_identical():
    k = jax.random.PRNGKey(0)
    m1 = jnp.array([1.0, 2.0, 5.0, 0.5])
    m2 = 0.5 * m1
    thermal = ThermalEccentricity()
    cap = thermal.e_max(_P4, m1, m2)
    assert bool(jnp.all(cap > 0.0))
    _assert_scaled("thermal", thermal.sample(k, _P4, m1, m2) / cap)
    _assert_eq("uniform", UniformEccentricity().sample(k, jnp.ones(4)))
    # The 4a heuristic MoeEccentricity was renamed to LogisticThermalEccentricity
    # in 4c; e = blend(P) e_max sqrt(u), so e / e_max keeps the frozen blend sqrt(u).
    _assert_scaled("moe", LogisticThermalEccentricity().sample(k, _P4, m1, m2) / cap)


def test_orientation_massdep_bit_identical():
    k = jax.random.PRNGKey(0)
    inc, _Omega, _omega, M = sample_isotropic_orientations(k, 4)
    _assert_eq("iso_inc", inc)
    _assert_eq("iso_M", M)
    cfg = MassDependentBinaryConfig(
        m_break=8.0,
        low_mass_period=LogNormalPeriod(),
        high_mass_period=SanaOBPeriod(log_P_min=0.3),  # original range (relocation pin)
        low_mass_eccentricity=ThermalEccentricity(),
        high_mass_eccentricity=LogisticThermalEccentricity(),
    )
    m1 = jnp.array([1.0, 5.0, 10.0, 20.0])
    P, e = sample_mass_dependent_orbits(m1, 0.5 * m1, cfg, k)
    _assert_eq("mdep_P", P)
    _assert_scaled("mdep_e", e / ThermalEccentricity().e_max(P, m1, 0.5 * m1))
