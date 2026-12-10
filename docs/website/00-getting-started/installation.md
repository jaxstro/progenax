---
title: Installation
description: Install progenax with uv (lockfile) or pip, select optional dependencies, and run a basic initial-condition smoke test.
---
# Installation

progenax is a JAX-native Python package. It is **not on PyPI**; it
(and its public sibling `jaxstro`) resolve from a standard
side-by-side checkout. Use Python 3.13 or newer. The commands below create a
local environment and explicitly install both checkouts.

## Quick install (UV — recommended)

Clone progenax and `jaxstro` next to each other, then let uv build the environment
from the committed lockfile (`uv.lock`), which pins every dependency to the versions
the validation suite was run with. `[tool.uv.sources]` points `jaxstro` at the
sibling checkout:

```bash
git clone https://github.com/jaxstro/jaxstro.git
git clone https://github.com/jaxstro/progenax.git
cd progenax
uv sync --extra dev
uv run python -c "import progenax; print(progenax.__version__)"
```

The `dev` extra adds the test/lint tooling (pytest, pytest-cov, pytest-xdist, ruff,
mypy); omit it for a runtime-only environment. Run everything through `uv run`, which
uses that locked environment.

## Pip alternative

```bash
git clone https://github.com/jaxstro/jaxstro.git
git clone https://github.com/jaxstro/progenax.git
cd progenax
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../jaxstro -e ".[dev]"
```

## Smoke test

After installation, verify the import + a basic IC works:

```python
import jax
import jax.numpy as jnp
from jaxstro.units import STELLAR
from progenax.profiles import PlummerProfile
from progenax.kinematics import PlummerVelocityDF

masses = jnp.ones(100)
key_pos, key_vel = jax.random.split(jax.random.PRNGKey(0))  # never reuse a key
profile = PlummerProfile(r_h=1.0)
df = PlummerVelocityDF(r_h=1.0)
positions = profile.sample_positions(masses, key_pos)
velocities = df.sample_velocities(positions, masses, key_vel, G=STELLAR.G)
print(f"Generated {positions.shape[0]} particles, mean radius {jnp.linalg.norm(positions, axis=1).mean():.3f} pc")
```

Expected output:

```
Generated 100 particles, mean radius ~1.35 pc
```

If you see a `jaxstro` import error, the ecosystem isn't installed.
If you see a `jax` GPU-allocation message, JAX has detected your GPU
— this is fine. CPU-only is the default and sufficient for the
tutorials.

## Precision: progenax enables float64 at import

`import progenax` sets `jax_enable_x64=True` and
`jax_default_matmul_precision="highest"` **process-wide** (via
`jaxstro.jaxconfig.enable_high_precision()`). Cluster initial conditions are
energy-balance-sensitive, and every validation gate on this site runs in double
precision — float32 is **not** validated anywhere in progenax.

Two practical consequences if you embed progenax in a larger JAX application:

1. Arrays created *after* the import default to `float64` — roughly double the
   memory of a float32 pipeline. Import progenax early (before building other
   JAX state) so your whole process runs in one consistent precision regime.
2. Reverting x64 after import (`jax.config.update("jax_enable_x64", False)`)
   downcasts progenax's outputs with warnings and changes the precision regime
   used by the documented checks. Don't mix regimes.

## Accelerator support

Use the CPU environment for the documented float64 checks. Other devices need
backend-specific numerical, gradient, and performance verification; JAX support
alone does not qualify a Progenax workflow. Follow the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for a
compatible accelerator build and record its versions and precision.

The Apple Metal JAX plug-in does not support float64, according to its
[documented limitations](https://developer.apple.com/metal/jax/). It therefore
does not support the precision regime qualified here. No accelerator speedup is
implied by the CPU results.

## Optional dependencies

```{list-table}
:header-rows: 1

* - Extra
  - Provides
* - `[dev]`
  - pytest, pytest-cov, pytest-xdist, ruff, mypy
* - `[experimental]`
  - the repo-only `gravoturb` inference layer (blackjax, optax, arviz, scipy, flowjax)
* - `[diagnostics]`
  - numpy + scipy, for the exact (non-differentiable) CW04 `compute_q_parameter` path
* - `[viz]`
  - matplotlib + seaborn, for validation figures
```

For the released-core tests, exact diagnostics and validation figures, use
`uv sync --extra dev --extra diagnostics --extra viz`.

## Next step

[](first-plummer-sphere.md) walks through generating your first IC.
