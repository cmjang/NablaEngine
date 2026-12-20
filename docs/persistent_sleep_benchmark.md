# Persistent sleeping verification

Verified on an NVIDIA RTX 3090 with CUDA **12.6.20**, using the InstinctMJ
project venv. Existing uncommitted sparse scheduling changes were preserved.

The benchmark compares `sleeping=False` with `sleeping="persistent"`, using
4096 worlds, four substeps per call, and ten Newton iterations. Both fixtures
have gravity `(0, 0, -9.81)`, eight free boxes, and a two-box stack. A separate
actuated tree stays awake. Objects start above the floor, settle for 1600
substeps, and reach counter zero without manually marking them asleep.

The small fixture has 50 DOFs / 11 bodies: a sliding pusher, a driven hinge,
and eight boxes. The wide fixture has 118 DOFs / 79 bodies: a sliding pusher,
three 23-link hinge trees (one driven), and eight boxes. It asserts sparse
mass and Newton factors and uses `contact_surrogate=True`, `nv128`, `nb128`,
and the compact post-step state. This is a synthetic articulated fixture;
the existing G1 sparse regression was checked separately.

## Timing

| DOFs | Baseline wall ms | Persistent wall ms | Speedup | CUDA event ms, baseline / persistent |
| --- | ---: | ---: | ---: | ---: |
| 50 | 5.314 | 1.298 | 4.10× | 5.310 / 1.293 |
| 118 | 15.461 | 11.418 | 1.35× | 15.456 / 11.385 |

CUDA events measure device time; synchronized wall time includes Python
calls and output allocations. The event value is the median of ten calls;
the wall value is the mean of ten additional calls, after warm-up. Each
configuration runs in a separate process. No performance threshold is used
as a correctness assertion.

## Verification

- Existing `forest_schedule_check.py`: baseline versus boolean sleeping plus
  islands, and gravity / external-wrench / joint-limit load checks passed.
- Existing `forest_schedule_wide_check.py`: baseline versus boolean sleeping
  plus islands passed.
- Existing `forest_schedule_sparse_check.py`: G1 plus four boxes, sparse
  factors, exact and nonzero-surrogate VJP comparisons passed.
- New small and wide gravity fixtures: all eight boxes sleep; sleeping trees
  have zero velocity and zero contacts. Sleeping position cotangents pass
  through unchanged, and velocity cotangents are zero.
- Dynamic pusher contact wakes both stacked boxes in the same substep.
  Displacing the lower support then makes the upper box fall.
- Direct pose and sub-tolerance velocity perturbations wake the entire saved
  island. `--loads` checks the same behavior for an external wrench, on both
  model sizes.
- Wake forward and VJP comparisons pass with `atol=rtol=3e-5`; the wide case
  checks both the exact path and `cone_mu=0.5, impulse_clip=10`.
- Explicit sleep-transition velocity VJPs, two-step autograd with reused
  mutable state, and `torch.compile(backend="eager", fullgraph=True)` pass on
  both sizes. The compile check verifies graph capture and mutation semantics,
  not an Inductor performance claim.
- The small terrain-box fixture passes settling, contact suppression, stack
  wake, perturbation wake, transition VJP, and autograd/compile checks.

The persistent API is currently Torch CUDA only. Boolean sleeping retains
its original tape and stop-gradient semantics. The new wide box fixture uses
SAT contacts: native box-box CCD currently has incompatible source-generation
hooks with contact surrogates. Native heightfield and round-terrain filtering
is implemented but was not separately exercised by this verification.

## Reproduction

From the repository root:

```sh
export PATH=/usr/local/cuda-12.6/bin:$PATH
export PYTHONPATH=/home/duanxin/Xyk/Project-Instinct/NablaEngine/src
py=/home/duanxin/Xyk/Project-Instinct/InstinctMJ/.venv/bin/python

$py scripts/forest_persistent_sleep_check.py --benchmark --save /tmp/small.pt
$py scripts/forest_persistent_sleep_check.py --benchmark --baseline --reference /tmp/small.pt
$py scripts/forest_persistent_sleep_check.py --wide --benchmark --save /tmp/wide.pt
$py scripts/forest_persistent_sleep_check.py --wide --benchmark --baseline --reference /tmp/wide.pt
$py scripts/forest_persistent_sleep_check.py --loads
$py scripts/forest_persistent_sleep_check.py --wide --loads
$py scripts/forest_persistent_sleep_check.py --terrain
```

The wide fixture's DOF and body counts deliberately cross the 64-element
boundary. The default sleep tolerance in these checks is `0.01`; the engine's
legacy default remains `1e-6`, so applications should set a tolerance suitable
for their velocity units and contact jitter.
