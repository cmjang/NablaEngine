# The PyTorch interface: `nablaengine.torch_ffi`

The same engine as [`nablaengine.jax_ffi`](api.md), called from PyTorch without JAX: the same kernels, the same options
and defaults, and bitwise the same outputs and gradients on the same GPU (`scripts/torch_ffi_check.py`). Read
[api.md](api.md) for the meaning of the inputs, outputs and options; this page lists what differs.

```python
import torch
from nablaengine import fixtures, torch_ffi

device = "cuda" if torch.cuda.is_available() else "cpu"   # an Apple silicon Mac: CPU tensors (below)
torch_ffi.init()                         # builds the library on first use, then loads it from the cache
z = fixtures.load_corpus("mf_s0")
B = 256
qpos, qvel, warm, ctrl, friction, com = (torch.from_numpy(z[k][:B]).to(device) for k in
                                         ("qpos", "qvel", "qacc_warmstart", "ctrl", "friction", "com"))

ctrl.requires_grad_()
qpos1, qvel1, warm1 = torch_ffi.step(qpos, qvel, warm, ctrl, friction, com)  # one control step: 4 substeps of 5 ms
(qvel1 ** 2).sum().backward()            # ctrl.grad: the analytic adjoint
```

Per-world physics parameters (`init(params=...)`, `nablaengine.params.PhysicsParams`) work as in JAX (`docs/api.md`
"Per-world physics parameters"): `com` carries them and `backward` returns `g_params` and `g_friction` as fifth and
sixth outputs. That includes the forest engine's per-world `gravity` and external wrenches `xfrc`, and the joint dry
friction fields `dof_frictionloss`, `frictionloss_solref`, `frictionloss_solimp` (bitwise the JAX interface's results;
`docs/api.md` "Joint dry friction per world"), and the actuator gains `actuator_kp`, `actuator_kv` (`docs/api.md`
"Actuator gains per world").

`torch_ffi.build` and `torch_ffi.init` accept the same [tree scheduling options](api.md#tree-sleeping-and-dynamic-islands)
as JAX. Pass `sleeping=True` or `islands=True` when building from a model.
Loading the resulting artifact by path restores its schedule. Scheduled builds
leave the architecture's default artifact unchanged.

## Installation and the build artifact

`pip install nablaengine[torch]`: NumPy, MuJoCo 3.17 and PyTorch, no JAX (`nablaengine[jax]` is the JAX interface's
extra). The CUDA library is built once per architecture into an artifact in the cache directory (`DK_CACHE_DIR`):

```bash
python -m nablaengine.torch_ffi build                      # the first GPU's architecture
python -m nablaengine.torch_ffi build --arch sm_90 --arch sm_120   # or named ones (no GPU needed; nvcc must support them: sm_120 needs CUDA 12.8)
```

This needs mujoco 3.17 and nvcc (a CUDA 12.x toolkit) and writes `libdk_g1_torch_<arch>_<key>.so` (the CUDA runtime
linked statically; the units of the JAX library without its XLA FFI unit, so the kernels are the same), the packed
model constants (`.npy`) and the model facts (`.json`), and makes it the architecture's current artifact. A process
that only runs the interface needs PyTorch, NumPy and the NVIDIA driver: `init()` loads the artifact with ctypes and
imports no JAX and no mujoco and calls no nvcc (an artifact built elsewhere: copy its three files and set
`DK_TORCH_ARTIFACT` to its `.json`). The artifact records a hash of the package sources it was generated from; after
an update of the package `init()` rebuilds it where mujoco and nvcc are available and refuses it otherwise. Without
any artifact, `init()` builds one first.

On a V100 (sm_70) install a PyTorch build that still targets sm_70, e.g. the CUDA 12.6 wheels
(`--index-url https://download.pytorch.org/whl/cu126`); the CUDA 12.8 and 12.9 wheels start at sm_75.

## Entries

| entry | as in jax_ffi | notes |
|---|---|---|
| `init(device=None, artifact=None, model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None, ..., contact_forces=False, contact_surrogate=False, foot_wrench=None, contact_frame=False)` | `init` | loads the artifact (building it if needed) and uploads the model constants to `device` (default: the current CUDA device); the first call on a device synchronizes it; one architecture per process; the info has `engine`, `adj_stage`, `com_body`, `com_layout`, `con_words` and `contact_forces` as `jax_ffi.init`'s (`docs/engines.md`); `contact_forces="substeps"`, `foot_wrench=`, `contact_frame=`: the contact output's options, as `jax_ffi.init`'s (`docs/api.md` "Contact forces"); `contact_surrogate=True`: the backward's contact-gradient surrogates (`step` / `backward` `cone_mu=`, `impulse_clip=`, as `jax_ffi`'s, bitwise the same gradients; `docs/api.md`); `contact_grad=True`: the contact output's VJP (forest engine, as `jax_ffi`'s: `step(contacts=True)` returns a differentiable copy of the contact output, `backward(g_contacts=)`; `docs/api.md` "Gradients of the contact output") |
| `build(arch, ...)`, `python -m nablaengine.torch_ffi build` | | the artifact for an architecture (mujoco and nvcc needed) |
| `step(qpos, qvel, warm, ctrl, friction, com, *, iterations=10, substeps=4, clamp_kv=0, normal=3, clamp_soft=None, grad_decay=1.0, kinematics=False, contacts=False, cone_mu=0.0, impulse_clip=None)` | `step` | a `torch.autograd.Function`; the tape is written only when an input requires grad; `warm'` is not differentiable; `contacts=True` appends the last substep's contact table after `warm'` (not differentiable; eager mode: the tensor `last_contacts()` reads; with `contact_grad=True` and an input that requires grad: a differentiable copy) |
| `contact_table(con, substeps=None)`, `last_contacts(device=None)` | `contact_table` | the contact output as a dict (valid, pair, dist, pos, normal; force and force_normal with the forces; per-substep tables, tangents, terrain element and foot wrenches with those options, as `jax_ffi.contact_table`) |
| `kinematics(qpos, qvel, com)` | `kinematics` | differentiable in `qpos` and `qvel`; on forest models the library's kinematics kernels do not cover (`info["kinematics_error"]`: several trees, free bodies other than body 1, slides) it, and `step` / `forward` / `backward` with kinematics, use `nablaengine.dyn_query`'s kinematics as `jax_ffi` does (needs `init(model=...)`; `docs/api.md` "Dynamics queries"); otherwise such a model raises `ValueError` |
| `scale_grad(tree, gamma)` | `scale_grad` | on a pytree of tensors (`torch.utils._pytree`); non-floating leaves pass through |
| `forward(...)`, `backward(...)` | `forward`, `backward` | without autograd; the same outputs, `info` included; `forward(contacts=True)` as JAX's |
| `diagnostics(device=None)`, `read_diagnostics(device=None, reset=True)` | `diagnostics`, `read_diagnostics` | the counters of `jax_ffi.DIAG`, kept per device (below) |
| `set_diagnostics(enabled)` | | the counters on (default) or off; returns the previous setting |
| `tape_bytes(nworld, substeps=4, steps=1)` | `tape_bytes` | |
| `set_terrain(terrain, device=None, cell=1.0)` | `set_terrain` | uploads a `nablaengine.terrain.Terrain` for a terrain build (`init(terrain=TerrainConfig(...))`, `docs/terrain.md`) |
| `grid_pattern(size, resolution, direction, device=None)`, `raycast(pos, rot, offsets, directions, alignment="base", max_distance=10.0)` | `grid_pattern`, `raycast` | the height scan of a terrain build (no gradient) |

Every tensor is float32, contiguous and on one CUDA device, with the worlds as the leading dimension; another dtype,
device, layout or shape raises `TypeError` (nothing is cast or copied). Every call runs on PyTorch's current CUDA
stream of the inputs' device, with that device made current for the call.

## Rollouts and memory

A rollout is a Python loop over `step`. Each differentiated step keeps its tape until the backward:
`tape_bytes(4096) = 96.5 MB` per control step at 4096 worlds (23.6 kB per world), 6.2 GB for 64 steps. `torch.utils.checkpoint` can drop
the tapes and rerun the steps in the backward: the forward is deterministic, so a recomputed tape is bitwise the first
one.

## CUDA graphs and `torch.compile`

After `init(device)`, `step`, its backward and `kinematics` only launch kernels on the current stream and allocate
through PyTorch's caching allocator: they never synchronize, so a rollout with fixed shapes can be captured with
`torch.cuda.graph` (call `init` before the capture; a capture that would upload the constants raises). The library
calls are `torch.library` custom ops (`nablaengine::forward`, `nablaengine::backward`, `nablaengine::kinematics`,
`nablaengine::kinematics_backward`) with fake implementations, so `torch.compile(..., fullgraph=True)` keeps them as
opaque nodes without graph breaks. In eager mode the same functions are called directly, without the custom ops'
dispatch.

## Diagnostics

Every forward and backward adds its counts (worlds at the solver's iteration limit, tape flags, rows with non-finite
gradients or cotangents, replay mismatches; `jax_ffi.DIAG`) to an int64 tensor on its device, with device operations
only. `diagnostics()` returns that tensor without reading it; `read_diagnostics()` copies it to the host (a
synchronization) and by default resets it. The backward's `info` carries the same per-world bits as `jax_ffi.backward`.

Actuator models and torque-speed limits (`docs/api.md`, Actuator models): `init(actuator="unitree_g1")` or
`build(..., actuator=...)` (`motor_limits=` is a permanent alias), as `jax_ffi.init` (such an artifact is never made
current); off by default. With `actuator="bam"` (`docs/actuators.md`), `forward(..., act=)` and `step(..., act=)` take
and return the servo model's state as in JAX, with autograd through `act` too (`backward(..., act=, g_act=)` as in
JAX). The results
are bitwise those of the JAX interface.

Contacts or constraint rows beyond a world's capacity (64 contacts and 192 rows by default for the G1 class, 320 rows for multi-tree models; `init(max_contacts=,
max_rows=)` and `build(..., max_contacts=, max_rows=)` as `jax_ffi.init`) are dropped and flagged as in the JAX
interface (`docs/api.md`, Diagnostics, Capacity): `info[:, 3] & OVERFLOW_CONTACTS / OVERFLOW_ROWS` of `forward()`, the
counters `fwd_contact_overflow_worlds` / `fwd_row_overflow_worlds`, and with `set_overflow_warnings(True)` (or
`DK_OVERFLOW_WARN=1`; off by default) a `RuntimeWarning` from `read_diagnostics()` and once more at exit for counts
nobody read.

`set_diagnostics(False)` switches the counters and the backward's non-finite bits off (the backward's `info` then holds
the adjoint's flags only); outputs and gradients are the same. The counters are one small kernel per forward and per
backward in the library, so they cost almost nothing (V100, 4096 worlds: forward + backward 10.56 ms on, 10.53 ms off).
A captured CUDA graph keeps the setting it was captured with.

## Several GPUs

Each call runs on the device of its inputs (all on one device), whatever the current device is; the model constants
are uploaded to each device on its first use (`init(device)` does it ahead, e.g. before a capture), and the counters
are kept per device. Data-parallel use puts one batch of worlds on each GPU. On GPUs of one architecture the
results are bitwise the same on every device (`scripts/torch_ffi_check.py`, section `multigpu`, which also checks
`jax_ffi` on several JAX devices).

## Apple GPUs (Metal)

Experimental. On macOS 14 or later on arm64, `import nablaengine.torch_ffi` gives the Metal backend
(`nablaengine.metal.ffi`): the same functions, the physics on the Mac's GPU. `DK_BACKEND=cuda|metal` overrides the
choice (`docs/configuration.md`). The JAX interface is CUDA only: `jax_ffi.init` raises `ImportError` on Metal.

```bash
xcode-select --install                    # the Command Line Tools: clang preprocesses the engine's source
pip install "nablaengine[torch,dmc]"         # in one command: dm_control then fits nablaengine's mujoco 3.17
python -m nablaengine.metal.check         # the G1 and a DMC task against MuJoCo C
python examples/train_bptt.py             # from a checkout: cartpole-balance by backpropagation through time
```

- Tensors are CPU tensors: the engine reads and writes them in memory the GPU shares. PyTorch's MPS device is not
  used. `envs.make(..., backend="torch")` defaults to the CPU device there.
- There is no build step (`python -m nablaengine.torch_ffi build` does nothing): `init()` translates the model's
  source to Metal and compiles it (3-8 s), cached in `~/.cache/nablaengine_metal` (`DK_METAL_CACHE`). Xcode's Metal
  compiler makes an offline library where it is installed; without it the Metal framework compiles the source at
  run time in every process, with the same results (`DK_METAL_RUNTIME=1` forces that). `swiftc` and Xcode are
  optional: a prebuilt host library is part of the package.
- Differentiated steps keep their tapes until their backward, in pools of `DK_METAL_FFI_SLOTS` (default 40) slots
  that grow as a window needs.
- A step or backward with another adjoint variant (`clamp_kv`, `normal`) than `init()`'s builds that variant once;
  not in a terrain build.
- `diagnostics()` / `read_diagnostics()` report the call, world, overflow and backward-row counters; the others read 0.
- Not on Metal (they raise): `capacity_diag`, `contact_surrogate`, `contact_grad`,
  `clamp_soft`, `cone_mu`, `impulse_clip`, terrain object slots and `terrain_material`.
- Results are not bitwise those of a CUDA GPU (float32 rounding; the Metal builds also use faster factorizations
  that are off by default on CUDA).

Measured on an Apple M4 Pro (16-core GPU, macOS 27.2.1; older macOS versions are untested), with
`python -m nablaengine.metal.check`. Against float64 MuJoCo C, median relative error of one
control step's qvel and of its gradients along random directions (central differences):

| model | forward | gradients (joints / qvel / ctrl) |
|---|---|---|
| G1 (256 / 16 states) | 4.9e-7 | 1.9e-5 / 2.5e-6 / 4.0e-6 |
| cartpole-swingup (256 / 16 states) | 1.3e-8 | 4.4e-8 / 5.3e-8 / 8.1e-8 |

Speed of the G1 (forest engine, 4 substeps per control step), env-steps per second:

| | worlds | forward | forward + backward | peak memory |
|---|---|---|---|---|
| the engine alone, 25 steps per command buffer | 1024 | 132k | 98k | |
| the engine alone, 25 steps per command buffer | 4096 | 138k | 103k | |
| `torch_ffi.step`, a differentiable window of 64 steps | 1024 | 143k | 96k | 2.1 GB |
| `torch_ffi.step`, a differentiable window of 64 steps | 2048 | 151k | 105k | 4.0 GB |

On the same machine, MuJoCo C (`mujoco.rollout`, 12 threads, the same model and solver settings) steps the G1 at
52k env-steps/s at 1024 worlds and 55k at 4096, forward only.

`examples/train_bptt.py` with its defaults (cartpole-balance, 256 worlds, windows of 128 steps, 300 updates) trains in
53-60 s; the policy's return in dm_control is 998.5 of 1000 (mean of 10 episodes).

### MLX

Experimental. `nablaengine.mlx_ffi` has `init`, `step` and `forward` on `mx.array`, on the same Metal backend, without
PyTorch (`pip install "nablaengine[mlx]"`):

```python
import mlx.core as mx

from nablaengine import fixtures, mlx_ffi

mlx_ffi.init()                         # the G1 on the Mac's GPU (the Metal backend)
z = fixtures.load_corpus("mf_s0")
qpos, qvel, warm, ctrl, friction, com = (mx.array(z[k][:256]) for k in
                                         ("qpos", "qvel", "qacc_warmstart", "ctrl", "friction", "com"))
qpos1, qvel1, warm1 = mlx_ffi.step(qpos, qvel, warm, ctrl, friction, com)   # one control step: 4 substeps of 5 ms


def loss(ctrl):
    q, v, _ = mlx_ffi.step(qpos, qvel, warm, ctrl, friction, com)
    return (v ** 2).sum()


g = mx.grad(loss)(ctrl)                # through the analytic adjoint
```

- `init` takes `torch_ffi.init`'s options and uses the same builds and cache. Shapes and dtypes are `torch_ffi`'s:
  float32, the worlds as the leading dimension.
- `step` is differentiable with `mx.grad` / `mx.vjp` in `qpos`, `qvel` and `ctrl` (`warm`, `friction` and `com` get
  zero gradients). Every `step` records its tape and hands it to its backward as an array, so the forward runs once;
  MLX keeps that array (`tape_bytes` per step) until the gradient is taken or the outputs are dropped. `forward`
  records no tape, also returns the per-world info and has no gradients: use it to step without gradients.
- Results are bitwise those of `torch_ffi` on Metal (G1 and cartpole-swingup, forward and gradients);
  `python -m nablaengine.metal.check --api mlx` checks them against MuJoCo C.
- Each call copies its inputs into the engine's buffers and its outputs into new arrays. M4 Pro, G1, env-steps per
  second (forward / step + backward): 136k / 56k at 1024 worlds, 147k / 62k at 4096 (`torch_ffi`: 135k / 95k,
  147k / 106k).
- Not covered: the kinematics and contact outputs, gradients of per-world physics parameters, BAM, terrain builds,
  `mx.compile`. On other platforms `import nablaengine.mlx_ffi` raises `ImportError`.
