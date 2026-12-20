"""Contact sets at common poses and independently integrated trajectories against MuJoCo C.

Run this script in separate processes with PYTHONPATH pointing to the
before and after src trees, respectively. Use the same MuJoCo 3.17 wheel.

    python scripts/mujoco_contact_parity_check.py --save /tmp/before.npz
    python scripts/mujoco_contact_parity_check.py --compare /tmp/before.npz --save /tmp/after.npz

Only one explicit pair can be active in each world. All moving geoms share
one free body with fixed inertia. Select the pair by translating this body.
The first four errors are maximum component errors in first-step world
position, normal, tangent1 and signed distance. The last two cover all
steps of the independent trajectories. Positions and distances are in m.
With --compare, check the contact tolerances and the default 8-step rollout.
Also replay the C pre-step poses on the GPU. Report exact symmetries
separately since ties can change the manifold. Use --strict to fail on
these differences too.
"""
import argparse
import itertools
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, jax_ffi, terrain, torch_ffi as ffi


def model():
    # 16 vertices exercise the graph search, including tied extremes on the caps.
    verts = [[.075*np.cos(a), .065*np.sin(a), z] for z in (-.04, .04)
             for a in np.arange(8) * np.pi / 4]
    xml = f"""
    <mujoco>
      <option timestep=".002" gravity="0 0 0" iterations="10" cone="pyramidal"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <asset><mesh name="prism" vertex="{' '.join(map(str, np.ravel(verts)))}"/></asset>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1"/>
        <geom name="ceiling" type="plane" pos="0 0 1.25" quat="0 1 0 0" size="2 2 .1"/>
        <geom name="edge" type="box" pos="0 0 .5" size=".035 .05 .04"/>
        <geom name="short" type="capsule" pos="-.375 0 .5" size=".025 .01"/>
        <geom name="prism" type="mesh" pos=".375 0 .5" mesh="prism"/>
        <geom name="base" type="box" pos=".75 0 .5" size=".07 .05 .04"/>
        <geom name="hull" type="mesh" pos="-.75 0 .5" mesh="prism"/>
        <body name="probe">
          <freejoint/>
          <inertial mass="1" pos="0 0 0" diaginertia=".002 .002 .002"/>
          <geom name="cyl" type="cylinder" size=".04 .06"/>
          <geom name="cap" type="capsule" size=".025 .08"/>
          <geom name="ball" type="sphere" size=".025"/>
          <geom name="box" type="box" size=".04 .03 .035"/>
          <geom name="ell" type="ellipsoid" size=".04 .03 .035"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="floor" geom2="cyl"/>
        <pair geom1="ceiling" geom2="cap"/>
        <pair geom1="cap" geom2="edge"/>
        <pair geom1="ball" geom2="short"/>
        <pair geom1="box" geom2="prism"/>
        <pair geom1="cyl" geom2="base"/>
        <pair geom1="ell" geom2="hull"/>
      </contact>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def init(m):
    # All checks use one adjoint variant. Avoid compiling eleven unused copies.
    jax_ffi.VARIANTS = ffi.VARIANTS = ((0, 3),)
    engines.prefer_forest(m)
    info = ffi.init(model=m, foot_pairs=[], contact_forces=True, contact_frame=True,
                    max_contacts=8, max_rows=96)
    print("MuJoCo", mujoco.__version__, "engine", info["artifact"])
    return info


def check_terrain_seeds(m):
    # Both geoms share a hull. Check the template-only path and the
    # reconstruction used when a saved point cloud lacks the support table.
    t = terrain.Terrain.mesh_templates(m, [m.geom("prism").id, m.geom("hull").id])
    expected = m.mesh_extrema.ravel()
    np.testing.assert_array_equal(terrain.device_pack(t)["c_mextrema"], expected)
    del t.mesh_data["c_mextrema"]
    np.testing.assert_array_equal(terrain.device_pack(t)["c_mextrema"], expected)


def pose(x, y, z, tilt, yaw=0., roll=0.):
    q = np.empty(4)
    mujoco.mju_euler2Quat(q, np.deg2rad([yaw, tilt, roll]), "zyx")
    return np.r_[x, y, z, q]


def cases():
    for yaw in (17, 45, 83, 120):
        yield "cylinder-floor", pose(0, 0, .057, 0, yaw)
        yield "tiny-tilt", pose(0, 0, .057, .00001, yaw)
        yield "tilted-capsule", pose(0, 0, 1.25-.08*np.cos(np.deg2rad(19))-.022, 19, yaw)
    for dz in (-.008, -.003, .003, .008):
        yield "short-capsule", pose(-.375+.047, 0, .5+dz, 0)
    for angle in (-90, 90):
        for yaw in (0, 9, 17, 29):
            yield "cap-box-edge", pose(0, 0, .562, angle, yaw)
    # Nearly parallel, but neither end is exactly level in the input.
    for angle in (-90, 90):
        for yaw in range(0, 32, 2):
            for eps in (-.000005, .000005):
                yield "cap-box-lean", pose(.002, .001, .562, angle + eps, yaw)
    for t in (5.08, 5.10, 5.11, 5.12, 5.14):
        for yaw in (0, 27, 63, 107):
            yield "mesh-parallel", pose(.375, .002, .570, t, yaw)
            yield "cyl-parallel", pose(.75, .006, .595, t, yaw)
            # Cut the circular end against two box edges to break the
            # equal-area ties of quadrilaterals on the full 16-gon.
            yield "cyl-clipped", pose(.79, .026, .595, t, yaw)
    for yaw in (0, 17, 35, 65):
        yield "mesh-flat", pose(.375, .002, .572, 0, yaw)
        yield "ellipsoid-mesh", pose(-.75, .002, .572, 8, yaw)
        yield "mesh-single", pose(.375, .002, .578, 3, yaw, 3)
        yield "cyl-single", pose(.75, .003, .60318, 5, yaw)


def reference(m, Q, V, steps):
    d = mujoco.MjData(m)
    traj = np.empty((len(Q), steps, m.nq + m.nv))
    tables = []
    for i, (q, v) in enumerate(zip(Q, V, strict=True)):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q, v
        for s in range(steps):
            mujoco.mj_step(m, d)
            # Nabla stores the constraint distance after subtracting the inclusion margin.
            rows = [np.r_[c.pos, c.frame[:6], c.dist - c.includemargin] for c in d.contact]
            tables.append(np.array(rows).reshape(-1, 10))
            traj[i, s] = np.r_[d.qpos, d.qvel]
    return tables, traj


def contact_rows(raw):
    c = ffi.contact_table(raw)
    buf = torch.cat((c["pos"], c["normal"], c["tangent1"], c["dist"][..., None]), -1).cpu().numpy()
    return [b[ok] for b, ok in zip(buf, c["valid"].cpu().numpy(), strict=True)]


def engine(m, info, Q, V, steps):
    q, v = (torch.as_tensor(x, dtype=torch.float32, device="cuda") for x in (Q, V))
    w = torch.zeros_like(v)
    u, fr, com = q.new_zeros((len(q), m.nu)), q.new_ones((len(q),)), q.new_zeros((len(q), info["com_words"]))
    traj = []
    for s in range(steps):
        out = ffi.forward(q, v, w, u, fr, com, iterations=m.opt.iterations, substeps=1, tape=s == 0, contacts=True)
        q, v, w = out[:3]
        traj.append(torch.cat((q, v), 1))
        if s == 0:
            tables = contact_rows(out[4])
            grads = ffi.backward(out[-1], fr, com, torch.ones_like(q), torch.ones_like(v), substeps=1)
            assert all(torch.isfinite(t).all() for t in grads[:3])
    diag = ffi.read_diagnostics()
    for name in ("nonfinite_rows", "replay_mismatch_worlds", "fwd_contact_overflow_worlds", "fwd_row_overflow_worlds"):
        assert not diag[name], (name, diag[name])
    return tables, torch.stack(traj, 1).cpu().numpy()


def replay(m, info, Q, V, expected):
    # Evaluate every collision at the C trajectory's pre-step pose.
    # Contact geometry does not depend on the solver warm start.
    first = np.column_stack((Q, V))[:, None, :]
    states = np.concatenate((first, expected[:, :-1]), axis=1).reshape(-1, m.nq + m.nv)
    q, v = (torch.as_tensor(x.copy(), device="cuda", dtype=torch.float32) for x in np.split(states, [m.nq], axis=1))
    u, fr, com = q.new_zeros((len(q), m.nu)), q.new_ones((len(q),)), q.new_zeros((len(q), info["com_words"]))
    out = ffi.forward(q, v, torch.zeros_like(v), u, fr, com, iterations=m.opt.iterations, substeps=1, contacts=True)
    return contact_rows(out[4])


def errors(a, b):
    # Match each set independently of table order. Include unmatched points
    # via their nearest neighbour when one set has fewer contacts.
    if not len(a) or not len(b):
        return np.full(4, np.inf if len(a) != len(b) else 0.)
    dist = np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=2)
    if len(a) == len(b):
        p = min(itertools.permutations(range(len(b))), key=lambda j: dist[np.arange(len(a)), j].sum())
        delta = a - b[list(p)]
    else:
        delta = np.vstack((a - b[dist.argmin(1)], a[dist.argmin(0)] - b))
    return [np.abs(d).max() for d in np.split(delta, (3, 6, 9), axis=1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--strict", action="store_true", help="apply the same tolerances even to degenerate cases")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    args = ap.parse_args()
    if args.steps < 1:
        ap.error("--steps must be positive")
    m = model()
    info = init(m)
    names, poses = zip(*cases(), strict=True)
    names = np.array(names)
    Q = np.array(poses, np.float32)
    V = np.tile(np.array([.22, -.13, -.14, .1, .3, -.2], np.float32), (len(Q), 1))
    V[names == "tilted-capsule", :3] = [1.5, -.7, .14]
    V[names == "short-capsule", 0] = -.22
    tables, expected = reference(m, Q, V, args.steps)
    ref = tables[::args.steps]
    common = replay(m, info, Q, V, expected)
    pose_err = np.array([errors(a, b) for a, b in zip(common, tables, strict=True)]).reshape(len(Q), args.steps, 4)
    counts = np.array([[len(a), len(b)] for a, b in zip(common, tables, strict=True)]).reshape(len(Q), args.steps, 2)
    tab, actual = engine(m, info, Q, V, args.steps)
    assert np.isfinite(actual).all() and all(np.isfinite(t).all() for t in tab)
    delta = np.abs(actual - expected)
    err = np.array([errors(a, b) for a, b in zip(tab, ref, strict=True)])
    count = np.array([[len(a), len(b)] for a, b in zip(tab, ref, strict=True)])
    result = dict(names=names, Q=Q, V=V, count=count, err=err, delta=delta, expected=expected, actual=actual,
                  pose_err=pose_err, counts=counts)
    runs = {"after" if args.compare else "current": result}
    if args.compare or args.strict:
        check_terrain_seeds(m)
    if args.compare:
        before = dict(np.load(args.compare))
        for key in ("names", "Q", "V", "expected"):
            np.testing.assert_array_equal(before[key], result[key])
        runs = {"before": before, **runs}
    if args.save:
        np.savez(args.save, **result)
    print("case run N count_mismatch empty_sets max_abs(pos normal tangent depth qpos qvel)")
    for name in dict.fromkeys(names):
        idx = names == name
        for version, data in runs.items():
            n = data["count"][idx]
            e = data["err"][idx]
            d = data["delta"][idx]
            print(name, version, len(n), (n[:, 0] != n[:, 1]).sum(), (n.min(1) == 0).sum(),
                  *(f"{x:.8g}" for x in (*np.nanmax(e, axis=0), d[:, :, :m.nq].max(), d[:, :, m.nq:].max())))

    print("common-pose replay, number of frames with count mismatch or position error > 1e-5 m")
    failures = {}
    for version, data in runs.items():
        n = data["counts"]
        bad = (n[:, :, 0] != n[:, :, 1]) | (data["pose_err"][:, :, 0] > 1e-5)
        for name in dict.fromkeys(names):
            per_step = bad[names == name].sum(0)
            if per_step.any():
                print(name, version, per_step)
        failures[version] = bad
        print(version, bad.sum(), "/", bad.size)
    assert count.min() > 0 and np.isfinite(err).all()
    mismatch = count[:, 0] != count[:, 1]
    vmax = delta[:, :, m.nq:].max(axis=2)
    print("contact count mismatch", mismatch.sum(), "/", len(count))
    print("qvel error > 1e-3, cumulative samples per step", (np.maximum.accumulate(vmax, axis=1) > 1e-3).sum(0))
    if not (args.compare or args.strict):
        return
    # Equal edge distances and equal-area quadrilaterals on a 16-gon
    # can select different contact sets in FP32. Keep these cases in
    # the report and guard against new count and rollout regressions.
    level = names == "cap-box-edge"
    symmetric = names == "cyl-parallel"
    clipped = names == "cyl-clipped"
    if args.strict:
        assert not mismatch.any(), "strict contact count mismatch"
        assert not failures[next(reversed(runs))].any(), "strict common-pose mismatch"
        level[:] = symmetric[:] = clipped[:] = False
    else:
        assert failures["after"].sum() <= failures["before"].sum()
        baseline = before["count"]
        assert mismatch[level].sum() <= (baseline[level, 0] != baseline[level, 1]).sum()
        for idx in (level, symmetric):
            assert err[idx, 0].max() <= before["err"][idx, 0].max()
            assert err[idx, 3].max() <= before["err"][idx, 3].max() + 1e-6
    assert not mismatch[~level].any()
    assert err[~(level | symmetric), 0].max() < 1e-6
    assert err[:, 1:3].max() < 2e-5
    assert err[~symmetric, 3].max() < 1e-6
    if args.steps == 8:
        regular = ~(level | symmetric | clipped)
        assert delta[regular, :, :m.nq].max() < 1e-6
        assert vmax[regular].max() < 5e-5
        if not args.strict:
            # Clipping removes the initial tie, but contact features
            # can switch during independent integration.
            assert vmax[clipped, 0].max() < 5e-5
            for special in (level, symmetric, clipped):
                old_vmax = before["delta"][special, :, m.nq:].max(axis=(1, 2))
                assert (vmax[special].max(1) > 1e-3).sum() <= (old_vmax > 1e-3).sum()


if __name__ == "__main__":
    main()
