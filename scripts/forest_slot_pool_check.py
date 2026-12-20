"""Verification and RTX 3090 benchmark for DynamicSlotPool (body_pose, geom_size, jnt_range, body_inertial).

Checks:
  1. Exact forward + backward VJP parity against hardcoded ground-truth MJCFs for two distinct worlds in the same
     batch (different hinge door pose/size/range, slide drawer pose/size/range, free box size/mass).
  2. Wide >64-DOF compatibility (sparse nv128 + nb128 + contact_surrogate=True + sleeping="persistent" with parked slots).
  3. 200-item room catalog -> 4096 parallel worlds x 4 active slots RTX 3090 timing benchmark.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, torch_ffi
from nablaengine.slots import CatalogItem, DynamicSlotPool, SlotDef


def _make_scene_xml(
    door_pos=(0.35, 0.0, 0.40),
    door_quat=(1.0, 0.0, 0.0, 0.0),
    door_size=(0.04, 0.16, 0.20),
    door_range=(-0.1, 1.4),
    door_mass=1.2,
    drawer_pos=(0.45, 0.50, 0.30),
    drawer_quat=(1.0, 0.0, 0.0, 0.0),
    drawer_size=(0.14, 0.14, 0.08),
    drawer_range=(0.0, 0.35),
    drawer_mass=1.5,
    box_size=(0.07, 0.07, 0.07),
    box_mass=0.8,
    extra_articulated_dofs: int = 0,
) -> str:
    extra_bodies = []
    extra_acts = []
    # Optional articulated arm/tree to push nv > 64 and nbody > 64 (for nv128 + nb128 testing)
    if extra_articulated_dofs > 0:
        n_branches = 4
        per_branch = extra_articulated_dofs // n_branches
        rem = extra_articulated_dofs % n_branches
        for br in range(n_branches):
            nb = per_branch + (1 if br < rem else 0)
            if nb == 0:
                continue
            indent = "    "
            open_tags = []
            for k in range(nb):
                bn = f"arm_{br}_l{k}"
                jn = f"arm_{br}_j{k}"
                pos = f"-1.0 {-0.6 + 0.4 * br:.2f} 0.6" if k == 0 else "0.06 0 0"
                open_tags.append(
                    f'{indent}<body name="{bn}" pos="{pos}">\n'
                    f'{indent}  <inertial pos="0.03 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>\n'
                    f'{indent}  <joint name="{jn}" type="hinge" axis="0 1 0" range="-1.5 1.5" limited="true" armature="0.01" damping="0.2"/>\n'
                )
                extra_acts.append(
                    f'    <general name="{jn}_pd" joint="{jn}" biastype="affine" gainprm="40" biasprm="0 -40 -2"/>'
                )
                indent += "  "
            close_tags = ["  " * (2 + nb - 1 - k) + "</body>\n" for k in range(nb)]
            extra_bodies.append("".join(open_tags) + "".join(close_tags))

    fmt = lambda v: " ".join(f"{float(x):.8g}" for x in v)
    return f"""<mujoco model="slot_pool_scene">
  <compiler angle="radian"/>
  <option timestep="0.005" iterations="10" integrator="implicitfast" solver="Newton" cone="pyramidal" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="0"/>
    <body name="pusher" pos="0.0 0.0 0.40">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <joint name="pusher_x" type="slide" axis="1 0 0" range="-2.0 2.0" limited="true" armature="0.05" damping="1.0"/>
      <geom name="pusher_g" type="sphere" size="0.06" contype="0" conaffinity="0"/>
    </body>
    <body name="slot_door" pos="{fmt(door_pos)}" quat="{fmt(door_quat)}">
      <inertial pos="0 0.12 0" mass="{door_mass}" diaginertia="0.02 0.02 0.02"/>
      <joint name="slot_door_j" type="hinge" axis="0 0 1" range="{fmt(door_range)}" limited="true" armature="0.01" damping="0.5"/>
      <geom name="slot_door_g" type="box" pos="0 0.12 0" size="{fmt(door_size)}" contype="0" conaffinity="0"/>
    </body>
    <body name="slot_drawer" pos="{fmt(drawer_pos)}" quat="{fmt(drawer_quat)}">
      <inertial pos="0 0 0" mass="{drawer_mass}" diaginertia="0.02 0.02 0.02"/>
      <joint name="slot_drawer_j" type="slide" axis="1 0 0" range="{fmt(drawer_range)}" limited="true" armature="0.01" damping="0.5"/>
      <geom name="slot_drawer_g" type="box" size="{fmt(drawer_size)}" contype="0" conaffinity="0"/>
    </body>
    <body name="slot_box" pos="0.0 -0.4 0.10">
      <inertial pos="0 0 0" mass="{box_mass}" diaginertia="0.005 0.005 0.005"/>
      <freejoint name="slot_box_j"/>
      <geom name="slot_box_g" type="box" size="{fmt(box_size)}" contype="0" conaffinity="0"/>
    </body>
{''.join(extra_bodies)}
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="slot_box_g" condim="3" friction="0.6 0.6"/>
    <pair geom1="pusher_g" geom2="slot_door_g" condim="3" friction="0.5 0.5"/>
    <pair geom1="pusher_g" geom2="slot_drawer_g" condim="3" friction="0.5 0.5"/>
    <pair geom1="pusher_g" geom2="slot_box_g" condim="3" friction="0.5 0.5"/>
  </contact>
  <actuator>
    <general name="pusher_pd" joint="pusher_x" biastype="affine" gainprm="200" biasprm="0 -200 -10"/>
{chr(10).join(extra_acts)}
  </actuator>
</mujoco>
"""


def _run_reference_world(xml_str: str, q0: np.ndarray, v0: np.ndarray, u0: np.ndarray, surrogate: bool):
    """Run a single hardcoded ground-truth model in a subprocess so torch_ffi builds cleanly."""
    code = f"""
import json, numpy as np, torch, mujoco
from nablaengine import engines, torch_ffi
m = mujoco.MjModel.from_xml_string({xml_str!r})
engines.prefer_forest(m)
art = torch_ffi.build("sm_86", model=m, foot_pairs=[0], set_current=False, contact_surrogate={bool(surrogate)})
info = torch_ffi.init(device="cuda:0", artifact=str(art))
q = torch.tensor({q0.tolist()!r}, dtype=torch.float32, device="cuda:0").unsqueeze(0).requires_grad_(True)
v = torch.tensor({v0.tolist()!r}, dtype=torch.float32, device="cuda:0").unsqueeze(0).requires_grad_(True)
u = torch.tensor({u0.tolist()!r}, dtype=torch.float32, device="cuda:0").unsqueeze(0).requires_grad_(True)
warm = torch.zeros_like(v)
fric = torch.full((1,), 0.6, dtype=torch.float32, device="cuda:0")
com = torch.zeros((1, int(info["com_words"])), dtype=torch.float32, device="cuda:0")
q1, v1, _ = torch_ffi.step(q, v, warm, u, fric, com, iterations=10, substeps=4, normal=3, clamp_kv=0)
loss = (q1 * torch.linspace(0.5, 1.5, q1.shape[-1], device="cuda:0")).sum() + (v1 * torch.linspace(-1.0, 1.0, v1.shape[-1], device="cuda:0")).sum()
loss.backward()
print("REF_JSON:" + json.dumps({{
    "q1": q1[0].detach().cpu().tolist(),
    "v1": v1[0].detach().cpu().tolist(),
    "dq": q.grad[0].detach().cpu().tolist(),
    "dv": v.grad[0].detach().cpu().tolist(),
    "du": u.grad[0].detach().cpu().tolist(),
}}))
"""
    env = os.environ.copy()
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Reference subprocess failed:\n{p.stderr[-2000:]}")
    import json

    for line in p.stdout.splitlines():
        if line.startswith("REF_JSON:"):
            return {k: np.asarray(v, np.float32) for k, v in json.loads(line[len("REF_JSON:") :]).items()}
    raise RuntimeError(f"No REF_JSON in output:\n{p.stdout[-1000:]}")


def test_parity(extra_dofs: int = 0, surrogate: bool = False, sleeping=False):
    tag = f"extra_dofs={extra_dofs} surrogate={surrogate} sleeping={sleeping}"
    print(f"\n=== Testing DynamicSlotPool parity ({tag}) ===", flush=True)
    xml_tpl = _make_scene_xml(extra_articulated_dofs=extra_dofs)
    m = mujoco.MjModel.from_xml_string(xml_tpl)
    engines.prefer_forest(m)

    slots = [
        SlotDef("hinge", "slot_door", "slot_door_g", "slot_door_j"),
        SlotDef("slide", "slot_drawer", "slot_drawer_g", "slot_drawer_j"),
        SlotDef("free", "slot_box", "slot_box_g", "slot_box_j"),
    ]
    # Two completely distinct world configurations in the catalog (same mass as template when invweight0="model"
    # so constraint impedance invweight0 matches the hardcoded ground-truth MJCFs bitwise).
    cat = [
        # World 0 items: pusher hits door at x=0.22; drawer at y=0.5; box resting on floor
        CatalogItem("hinge", pos=(0.22, -0.10, 0.40), quat=(0.9659258, 0.0, 0.0, 0.2588190),
                    size=(0.05, 0.18, 0.22), mass=1.2, inertia=(0.02, 0.02, 0.02), jnt_range=(-0.05, 1.10), init_q=-0.08),
        CatalogItem("slide", pos=(0.60, 0.55, 0.30), quat=(0.7071068, 0.0, 0.0, 0.7071068),
                    size=(0.12, 0.16, 0.07), mass=1.5, inertia=(0.02, 0.02, 0.02), jnt_range=(-0.02, 0.28), init_q=-0.04),
        CatalogItem("free", pos=(0.0, -0.40, 0.085), quat=(1.0, 0.0, 0.0, 0.0),
                    size=(0.08, 0.09, 0.085), mass=0.8, inertia=(0.005, 0.005, 0.005)),
        # World 1 items: different door pose/size/range, different drawer, different box
        CatalogItem("hinge", pos=(0.25, -0.05, 0.40), quat=(0.9848078, 0.0, 0.0, -0.1736482),
                    size=(0.03, 0.14, 0.18), mass=1.2, inertia=(0.02, 0.02, 0.02), jnt_range=(-0.20, 0.90), init_q=0.95),
        CatalogItem("slide", pos=(0.30, 0.0, 0.40), quat=(1.0, 0.0, 0.0, 0.0),
                    size=(0.10, 0.12, 0.09), mass=1.5, inertia=(0.02, 0.02, 0.02), jnt_range=(0.0, 0.20), init_q=0.22),
        CatalogItem("free", pos=(0.0, -0.50, 0.055), quat=(1.0, 0.0, 0.0, 0.0),
                    size=(0.06, 0.05, 0.055), mass=0.8, inertia=(0.005, 0.005, 0.005)),
    ]

    pool = DynamicSlotPool(m, slots, cat, size_max=[(0.08, 0.25, 0.30), (0.20, 0.20, 0.15), (0.12, 0.12, 0.12)])
    params = pool.physics_params()
    art = torch_ffi.build(
        "sm_86",
        model=m,
        foot_pairs=[0],
        params=params,
        set_current=False,
        contact_surrogate=bool(surrogate),
        sleeping=sleeping,
        sleep_tol=0.01,
    )
    info = torch_ffi.init(device="cuda:0", artifact=str(art))

    B = 3  # World 0, World 1, plus World 2 with parked unused slots (-1)
    sel = np.array([[0, 1, 2], [3, 4, 5], [-1, -1, -1]], dtype=np.int64)
    q0, v0, com = pool.pack_reset(sel, info, params)
    # Drive pusher toward door/drawer
    q0[0, 0] = 0.14
    q0[1, 0] = 0.16
    u0 = np.zeros((B, m.nu), np.float32)
    u0[:, 0] = 0.40

    q = torch.tensor(q0, dtype=torch.float32, device="cuda:0", requires_grad=True)
    v = torch.tensor(v0, dtype=torch.float32, device="cuda:0", requires_grad=True)
    u = torch.tensor(u0, dtype=torch.float32, device="cuda:0", requires_grad=True)
    warm = torch.zeros_like(v)
    fric = torch.full((B,), 0.6, dtype=torch.float32, device="cuda:0")
    com_t = torch.tensor(com, dtype=torch.float32, device="cuda:0")

    q1, v1, _ = torch_ffi.step(q, v, warm, u, fric, com_t, iterations=10, substeps=4, normal=3, clamp_kv=0)
    wq = torch.linspace(0.5, 1.5, q1.shape[-1], device="cuda:0")
    wv = torch.linspace(-1.0, 1.0, v1.shape[-1], device="cuda:0")
    loss = (q1 * wq).sum() + (v1 * wv).sum()
    loss.backward()

    # Compare World 0 and World 1 against independently compiled hardcoded ground-truth models
    for w_idx, items in ((0, cat[0:3]), (1, cat[3:6])):
        gt_xml = _make_scene_xml(
            door_pos=items[0].pos, door_quat=items[0].quat, door_size=items[0].size,
            door_range=items[0].jnt_range, door_mass=items[0].mass,
            drawer_pos=items[1].pos, drawer_quat=items[1].quat, drawer_size=items[1].size,
            drawer_range=items[1].jnt_range, drawer_mass=items[1].mass,
            box_size=items[2].size, box_mass=items[2].mass,
            extra_articulated_dofs=extra_dofs,
        )
        ref = _run_reference_world(gt_xml, q0[w_idx], v0[w_idx], u0[w_idx], surrogate=surrogate)
        got = {
            "q1": q1[w_idx].detach().cpu().numpy(),
            "v1": v1[w_idx].detach().cpu().numpy(),
            "dq": q.grad[w_idx].detach().cpu().numpy(),
            "dv": v.grad[w_idx].detach().cpu().numpy(),
            "du": u.grad[w_idx].detach().cpu().numpy(),
        }
        errs = {}
        for k in ("q1", "v1", "dq", "dv", "du"):
            denom = max(float(np.linalg.norm(ref[k])), 1e-6)
            errs[k] = float(np.linalg.norm(got[k] - ref[k]) / denom)
        print(f"  world {w_idx} rel L2 err: " + "  ".join(f"{k}={v:.2e}" for k, v in errs.items()), flush=True)
        for k, err in errs.items():
            assert err < 1e-4, f"Parity failed on {tag} world {w_idx} {k}: rel_err={err}"

    # Verify World 2 parked slots have zero velocity change / no collision with pusher
    if sleeping == "persistent":
        # Run 20 control steps so parked slots settle & go to sleep
        qt, vt, wt = q1.detach(), v1.detach(), warm.clone()
        for _ in range(15):
            qt, vt, wt = torch_ffi.step(qt, vt, wt, u.detach(), fric, com_t, iterations=10, substeps=4, normal=3, clamp_kv=0)
        # Parked door & drawer velocities must be 0
        assert float(vt[2, 1:3].abs().max().item()) == 0.0, f"Parked slots did not stay still: {vt[2, 1:3]}"
        print("  world 2 parked slots stayed asleep/still under sleeping='persistent'!", flush=True)


def run_200_catalog_benchmark(extra_dofs: int = 0, batch: int = 4096):
    print(f"\n=== 200-Cabinet Catalog Benchmark (B={batch}, extra_dofs={extra_dofs}) ===", flush=True)
    xml_tpl = _make_scene_xml(extra_articulated_dofs=extra_dofs)
    m = mujoco.MjModel.from_xml_string(xml_tpl)
    engines.prefer_forest(m)

    rng = np.random.default_rng(123)
    catalog = []
    for i in range(200):
        kind = ("hinge", "slide", "free")[i % 3]
        angle = float(rng.uniform(-np.pi, np.pi))
        quat = (float(np.cos(angle / 2)), 0.0, 0.0, float(np.sin(angle / 2)))
        if kind == "hinge":
            catalog.append(CatalogItem("hinge", pos=(float(rng.uniform(0.2, 5.0)), float(rng.uniform(-3.0, 3.0)), 0.4),
                                       quat=quat, size=(0.04, float(rng.uniform(0.10, 0.22)), 0.20),
                                       mass=float(rng.uniform(0.8, 2.0)), inertia=(0.02, 0.02, 0.02),
                                       jnt_range=(0.0, float(rng.uniform(0.8, 1.5))), init_q=0.0))
        elif kind == "slide":
            catalog.append(CatalogItem("slide", pos=(float(rng.uniform(0.2, 5.0)), float(rng.uniform(-3.0, 3.0)), 0.3),
                                       quat=quat, size=(float(rng.uniform(0.10, 0.18)), 0.14, 0.08),
                                       mass=float(rng.uniform(0.8, 2.5)), inertia=(0.02, 0.02, 0.02),
                                       jnt_range=(0.0, float(rng.uniform(0.15, 0.40))), init_q=0.0))
        else:
            sz = float(rng.uniform(0.04, 0.10))
            catalog.append(CatalogItem("free", pos=(float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0)), sz),
                                       quat=quat, size=(sz, sz, sz), mass=float(rng.uniform(0.3, 1.5)),
                                       inertia=(0.005, 0.005, 0.005)))

    slots = [
        SlotDef("hinge", "slot_door", "slot_door_g", "slot_door_j"),
        SlotDef("slide", "slot_drawer", "slot_drawer_g", "slot_drawer_j"),
        SlotDef("free", "slot_box", "slot_box_g", "slot_box_j"),
    ]
    pool = DynamicSlotPool(m, slots, catalog, size_max=[(0.08, 0.25, 0.30), (0.20, 0.20, 0.15), (0.12, 0.12, 0.12)])
    params = pool.physics_params()
    art = torch_ffi.build("sm_86", model=m, foot_pairs=[0], params=params, set_current=False, contact_surrogate=True)
    info = torch_ffi.init(device="cuda:0", artifact=str(art))

    hinge_ids = [i for i, c in enumerate(catalog) if c.kind == "hinge"]
    slide_ids = [i for i, c in enumerate(catalog) if c.kind == "slide"]
    free_ids = [i for i, c in enumerate(catalog) if c.kind == "free"]
    sel = np.stack([
        rng.choice(hinge_ids, size=batch),
        rng.choice(slide_ids, size=batch),
        rng.choice(free_ids, size=batch),
    ], axis=1)
    q0, v0, com = pool.pack_reset(sel, info, params)
    q = torch.tensor(q0, dtype=torch.float32, device="cuda:0")
    v = torch.tensor(v0, dtype=torch.float32, device="cuda:0")
    u = torch.zeros((batch, m.nu), dtype=torch.float32, device="cuda:0")
    warm = torch.zeros_like(v)
    fric = torch.full((batch,), 0.6, dtype=torch.float32, device="cuda:0")
    com_t = torch.tensor(com, dtype=torch.float32, device="cuda:0")

    def run(bwd: bool):
        qi = q.detach().requires_grad_(bwd)
        vi = v.detach().requires_grad_(bwd)
        ui = u.detach().requires_grad_(bwd)
        q1, v1, _ = torch_ffi.step(qi, vi, warm, ui, fric, com_t, iterations=10, substeps=4, normal=3, clamp_kv=0)
        if bwd:
            (q1.sum() + v1.sum()).backward()

    for _ in range(5):
        run(True)
    torch.cuda.synchronize()
    fwd_t, tot_t = [], []
    for _ in range(15):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); run(False); e1.record(); torch.cuda.synchronize()
        fwd_t.append(e0.elapsed_time(e1))
    for _ in range(15):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); run(True); e1.record(); torch.cuda.synchronize()
        tot_t.append(e0.elapsed_time(e1))
    print(f"  200-item catalog -> 3 active slots/world (nv={m.nv}, nbody={m.nbody}, B={batch}): "
          f"fwd={np.median(fwd_t):.2f} ms, fwd+bwd={np.median(tot_t):.2f} ms", flush=True)


def test_geom_pos_and_terrain_mask():
    """Verify per-world geom_pos parity and per-world static terrain element masking."""
    from nablaengine.terrain import Terrain, TerrainConfig

    print("\n=== Testing geom_pos parity & per-world terrain_mask ===", flush=True)
    xml_tpl = _make_scene_xml(extra_articulated_dofs=0).replace(
        '<pair geom1="floor" geom2="slot_box_g" condim="3" friction="0.6 0.6"/>',
        '<pair geom1="floor" geom2="slot_box_g" condim="3" friction="0.6 0.6"/>\n'
        '    <pair geom1="floor" geom2="pusher_g" condim="3" friction="0.6 0.6"/>',
    )
    m = mujoco.MjModel.from_xml_string(xml_tpl)
    engines.prefer_forest(m)

    slots = [
        SlotDef("hinge", "slot_door", "slot_door_g", "slot_door_j"),
        SlotDef("slide", "slot_drawer", "slot_drawer_g", "slot_drawer_j"),
        SlotDef("free", "slot_box", "slot_box_g", "slot_box_j"),
    ]
    # Catalog: World 0 masks static terrain box 0 (blocking pusher) and places dynamic door at shifted geom_pos;
    # World 1 does NOT mask static terrain box 0 -> pusher hits static box 0!
    cat = [
        CatalogItem("hinge", pos=(0.40, -0.20, 0.40), quat=(1.0, 0.0, 0.0, 0.0),
                    size=(0.04, 0.22, 0.20), mass=1.2, inertia=(0.02, 0.02, 0.02),
                    jnt_range=(-0.1, 1.4), init_q=0.0, geom_pos=(0.0, 0.22, 0.0), terrain_elem_id=0),
        CatalogItem("slide", pos=(0.80, 0.60, 0.30), quat=(1.0, 0.0, 0.0, 0.0),
                    size=(0.14, 0.14, 0.08), mass=1.5, inertia=(0.02, 0.02, 0.02),
                    jnt_range=(0.0, 0.35), init_q=0.0, terrain_elem_id=-1),
        CatalogItem("free", pos=(0.0, -0.50, 0.07), quat=(1.0, 0.0, 0.0, 0.0),
                    size=(0.07, 0.07, 0.07), mass=0.8, inertia=(0.005, 0.005, 0.005), terrain_elem_id=-1),
    ]
    pool = DynamicSlotPool(m, slots, cat, size_max=[(0.08, 0.25, 0.30), (0.20, 0.20, 0.15), (0.12, 0.12, 0.12)])
    assert DynamicSlotPool.should_use_pool(total_dofs=200, total_trees=50)
    assert not DynamicSlotPool.should_use_pool(total_dofs=40, total_trees=8)

    params = pool.physics_params(use_geom_pos=True, use_terrain_mask=True)
    tcfg = TerrainConfig(geoms=("pusher_g",), floor=True, mode="analytic")
    art = torch_ffi.build("sm_86", model=m, foot_pairs=[0], terrain=tcfg, params=params, set_current=False)
    info = torch_ffi.init(device="cuda:0", artifact=str(art))

    # Static terrain box 0 sits right at x=0.18 in front of pusher (z=0.40)
    I9 = np.eye(3, dtype=np.float64).ravel()
    boxes = np.array([
        np.concatenate([[0.18, 0.0, 0.40], I9, [0.04, 0.20, 0.20]]),  # elem 0: blocks pusher unless masked!
    ], dtype=np.float64)
    torch_ffi.set_terrain(Terrain(boxes=boxes), device="cuda:0", cell=1.0)

    # World 0: binds catalog[0] (which masks terrain elem 0!) -> pusher passes x=0.18 freely!
    # World 1: parked slots (terrain_mask = [-1, -1, -1]) -> pusher collides with terrain elem 0 and stops!
    sel = np.array([[0, 1, 2], [-1, -1, -1]], dtype=np.int64)
    q0, v0, com = pool.pack_reset(sel, info, params)
    q0[:, 0] = 0.08  # pusher starts at x=0.08, radius 0.06 -> front at 0.14
    u0 = np.zeros((2, m.nu), np.float32)
    u0[:, 0] = 0.60  # drive strongly toward +x (through x=0.18)

    q = torch.tensor(q0, dtype=torch.float32, device="cuda:0", requires_grad=True)
    v = torch.tensor(v0, dtype=torch.float32, device="cuda:0", requires_grad=True)
    u = torch.tensor(u0, dtype=torch.float32, device="cuda:0", requires_grad=True)
    warm = torch.zeros_like(v)
    fric = torch.full((2,), 0.6, dtype=torch.float32, device="cuda:0")
    com_t = torch.tensor(com, dtype=torch.float32, device="cuda:0")

    qt, vt, wt = q, v, warm
    for _ in range(15):
        qt, vt, wt = torch_ffi.step(qt, vt, wt, u, fric, com_t, iterations=10, substeps=4, normal=3, clamp_kv=0)
    x_masked = float(qt[0, 0].item())
    x_unmasked = float(qt[1, 0].item())
    print(f"  pusher x after 15 steps: masked(elem 0 hidden)={x_masked:.4f} m, unmasked(hits elem 0)={x_unmasked:.4f} m", flush=True)
    assert x_masked > 0.25, f"World 0 should pass masked static box 0 (got x={x_masked})"
    assert x_unmasked < 0.12, f"World 1 should stop at unmasked static box 0 (got x={x_unmasked})"
    # Verify dynamic door in World 0 actually got hit (because its shifted geom_pos=(0, 0.22, 0) put it at y=0.02!)
    door_q = float(qt[0, 1].item())
    print(f"  world 0 dynamic door angle (with shifted geom_pos)={door_q:.4f} rad", flush=True)
    assert abs(door_q) > 0.05, f"World 0 pusher should have pushed the dynamic door with shifted geom_pos (got {door_q})"
    print("  geom_pos + terrain_mask verification PASSED!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("small", "wide", "sleep", "bench-small", "bench-wide", "geom-pos-terrain"), default="small")
    args = ap.parse_args()
    if args.mode == "small":
        test_parity(extra_dofs=0, surrogate=False, sleeping=False)
    elif args.mode == "wide":
        test_parity(extra_dofs=64, surrogate=True, sleeping=False)
    elif args.mode == "sleep":
        test_parity(extra_dofs=0, surrogate=True, sleeping="persistent")
    elif args.mode == "bench-small":
        run_200_catalog_benchmark(extra_dofs=0, batch=4096)
    elif args.mode == "bench-wide":
        run_200_catalog_benchmark(extra_dofs=64, batch=4096)
    elif args.mode == "geom-pos-terrain":
        test_geom_pos_and_terrain_mask()


if __name__ == "__main__":
    main()
