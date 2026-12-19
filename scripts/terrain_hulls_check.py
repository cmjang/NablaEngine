"""Check and time taped sphere steps against ellipsoids and slender static/slot hulls.

Run with --save DIR to compare contact tables and gradients across revisions.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, terrain as T, torch_ffi as ffi

COUNT = 16


def init_engine():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 .1"/>
        <body name="ball"><freejoint/><geom name="sphere" type="sphere" size=".05" mass="1"/></body>
      </worldbody>
      <contact><pair geom1="floor" geom2="sphere" condim="3"/></contact>
    </mujoco>""")
    engines.prefer_forest(model)
    cfg = T.TerrainConfig(geoms="body", mode="native", objects=COUNT, maxcon=8)
    ffi.init(model=model, foot_pairs=[0], terrain=cfg, contact_forces=True, max_contacts=8, max_rows=96)
    return model


def scenes(batch):
    # Tilt the entire course, including the probes. Taper the bars so that
    # the compiled vertex bounds need not be symmetric around the origin.
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, np.array([.8, .4, -.4, .2]))
    R = R.reshape(3, 3)
    origin = np.array([.17, -.1, .2])
    empty = np.zeros((COUNT, 15), np.float32)
    row = np.r_[origin, R.ravel(), .16, .12, .2]
    ell = T.Terrain(ellipsoids=row[None])
    rng = np.random.default_rng(31)
    points = rng.uniform([.012, .01, .236], [.03, .021, .24], (batch, 3))
    yield "ellipsoid", ell, empty, origin + points @ R.T, ell

    bar = np.array([[x, y, z] for x in (-1., 1.) for z, w in ((-.025, .04), (.025, .022)) for y in (-w, w)])
    offsets = (np.arange(COUNT) - COUNT // 2) * .105
    bars = T.Terrain.from_hulls([bar + [0, y, 0] for y in offsets], pos=origin, rot=R)
    templates, slots = bars.mesh_slots()
    points = rng.uniform([-.45, -.01, .069], [.45, .01, .071], (batch, 3))
    points[:, 1] += offsets[np.arange(batch) % COUNT]
    for label, stride in (("mixed", 4), ("hits", 1)):
        probes = points.copy()
        probes[np.arange(batch) % stride != 0, 2] += .12
        world = origin + probes @ R.T
        yield "static_" + label, bars, empty, world, bars
        yield "slots_" + label, templates, slots, world, bars


def check_reference(reference, points, table):
    spec = mujoco.MjSpec()
    reference.add_to_spec(spec)
    body = spec.worldbody.add_body()
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.05, 0, 0], mass=1.)
    m = spec.compile()
    d = mujoco.MjData(m)
    for i, p in enumerate(points):
        d.qpos[:3] = p
        mujoco.mj_forward(m, d)
        assert d.ncon == table["valid"][i].sum()
        if d.ncon:
            c = d.contact[0]
            np.testing.assert_allclose(c.dist, table["dist"][i, 0], atol=2e-5)
            np.testing.assert_allclose(c.pos, table["pos"][i, 0], atol=2e-5)
            sign = -1 if c.geom1 == m.ngeom - 1 else 1
            np.testing.assert_allclose(sign * c.frame[:3], table["normal"][i, 0], atol=2e-3)


def check_offset_hull(model):
    # The top plane lies beyond the centered half-size. Exercise the graph
    # support path (>=10 vertices) and both sides of the contact threshold.
    yz = [(-.04, -.025), (.04, -.025), (.045, -.014), (.012, .04),
          (-.012, .04), (-.045, -.014)]
    vertices = [[x, y, z] for x in (-1., 1.) for y, z in yz]
    hull = T.Terrain.from_hulls([vertices])
    local = hull._vertices(0)
    assert np.max(abs(local.max(0) + local.min(0))) > .002
    templates, rows = hull.mesh_slots()
    angles = np.arange(16) * np.pi / 8
    points = np.array([[x, 0., .09 + eps] for x in (-.99, .99) for eps in (-.0005, .0005)])
    for dynamic in (False, True):
        ffi.set_terrain(templates if dynamic else hull)
        batch = len(points) * len(angles)
        q = np.tile(model.qpos0, (batch, 1))
        slots = np.zeros((batch, COUNT, 15), np.float32)
        for i, angle in enumerate(angles):
            section = slice(i * len(points), (i + 1) * len(points))
            if dynamic:
                # Different poses and slot indices in one launch, including half turns.
                c, s = np.cos(angle), np.sin(angle)
                R = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
                offset = np.array([.2, i * .1, -.4])
                slots[section, i] = T.mesh_object(offset + R @ rows[0, :3], R @ rows[0, 3:12].reshape(3, 3), 0)
                q[section, :3] = offset + points @ R.T
            else:
                q[section, :3] = points
        q = torch.tensor(q, device="cuda", dtype=torch.float32)
        v = torch.zeros(batch, model.nv, device="cuda")
        u = torch.zeros(batch, model.nu, device="cuda")
        fr = torch.ones(batch, device="cuda")
        com = T.pack_com(torch.zeros(batch, 3, device="cuda"), torch.tensor(slots, device="cuda"))
        out = ffi.forward(q, v, v, u, fr, com, substeps=1, tape=True, contacts=True)
        table = ffi.contact_table(out[4])
        np.testing.assert_array_equal(table["valid"].sum(1).cpu(), np.arange(batch) % 2 == 0)
        np.testing.assert_allclose(table["dist"][::2, 0].cpu(), -.0005, atol=2e-6)
        if dynamic:
            elements = table["element"][::2, 0].cpu()
            np.testing.assert_array_equal(elements, T.OBJ_E0 + np.repeat(np.arange(len(angles)), 2))
        grad = ffi.backward(out[-1], fr, com, torch.zeros_like(q), torch.ones_like(v), ctrl=u, substeps=1)
        assert all(torch.isfinite(t).all() for t in out[:3] + grad[:3])
    print("offset hull grazing contacts passed (static and per-world poses)")


def benchmark(model, args, name, terrain, slots, points, reference):
    ffi.set_terrain(terrain)
    batch = len(points)
    h = 2e-4
    # Hold the contact branch fixed on the first seven worlds.
    points[1:7] = points[0] + h * np.vstack([np.eye(3), -np.eye(3)])
    q = torch.tensor(model.qpos0, device="cuda", dtype=torch.float32).repeat(batch, 1)
    q[:, :3] = torch.tensor(points, device="cuda")
    v = torch.zeros(batch, model.nv, device="cuda")
    u = torch.zeros(batch, model.nu, device="cuda")
    fr = torch.ones(batch, device="cuda")
    com = T.pack_com(torch.zeros(batch, 3, device="cuda"), torch.tensor(slots, device="cuda").repeat(batch, 1, 1))
    gq = torch.zeros_like(q)
    gv = torch.tensor([.6, -.2, .8, .1, .2, .3], device="cuda").repeat(batch, 1)

    def step(contacts=False):
        return ffi.forward(q, v, v, u, fr, com, substeps=1, tape=True, contacts=contacts)

    def adjoint(out):
        return ffi.backward(out[-1], fr, com, gq, gv, ctrl=u, substeps=1)

    out = step(True)
    grad = adjoint(out)
    assert all(torch.isfinite(t).all() for t in out[:3] + grad[:3])
    table = {k: t.cpu().numpy() for k, t in ffi.contact_table(out[4]).items() if torch.is_tensor(t)}
    check_reference(reference, points, table)
    loss = (gv * out[1]).sum(1)
    fd = (loss[1:4] - loss[4:7]) / (2 * h)
    error = ((grad[0][0, :3] - fd).norm() / fd.norm()).item()
    print(name, "contacts", table["valid"].sum(), "FD relative", error)
    assert error < .01
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
        np.savez(args.save / name, **table, vel=out[1].cpu().numpy(), grad=grad[0].cpu().numpy())

    for _ in range(10):
        adjoint(step())
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.reps)]
    for start, mid, end in events:
        start.record()
        x = step()
        mid.record()
        adjoint(x)
        end.record()
    torch.cuda.synchronize()
    times = [[a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)] for a, b, c in events]
    print(name, "forward / adjoint / total ms", np.median(times, axis=0))
    if args.save:
        np.save(args.save / f"{name}_times.npy", times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.worlds < 7 or args.reps < 1:
        parser.error("use at least seven worlds and one repetition")
    model = init_engine()
    for scene in scenes(args.worlds):
        benchmark(model, args, *scene)
    check_offset_hull(model)
