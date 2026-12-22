"""Exercise the opt-in forest schedules on a two-link arm and hinged doors.

Run in separate processes (one model per FFI). For example, use
  python scripts/forest_schedule_check.py --quick --save /tmp/ref.npz
  python scripts/forest_schedule_check.py --quick --reference /tmp/ref.npz --sleeping --islands
Add --chain to both for two more disconnected sets of touching doors.
Use --loads for a separate gravity, external wrench and limit test.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, jax_ffi, torch_ffi as ffi
from nablaengine.forest_engine import tape


def scene(n=16, chain=False):
    def position(i):
        if chain and 2 <= i <= 6:
            return f"4 {i * 0.095} 0"
        # Use the last tree to exercise cross-lane and high-word joins.
        if chain and i in (7, n - 1):
            return f"14 {0.095 if i == 7 else 0.19} 0"
        return f"{i * 2} .095 0"

    doors = "".join(
        f"""
        <body name="door{i}" pos="{position(i)}">
          <joint name="j{i}" axis="0 0 1" damping=".1"/>
          <geom name="d{i}" pos=".6 0 0" type="sphere" size=".05" mass="2"/>
        </body>"""
        for i in range(n)
    )
    pairs = "".join(f'<pair geom1="tip" geom2="d{i}" condim="1"/>' for i in range(n))
    if chain:
        pairs += "".join(f'<pair geom1="d{i}" geom2="d{i + 1}" condim="1"/>' for i in (2, 3, 4, 5))
        pairs += f'<pair geom1="d7" geom2="d{n - 1}" condim="1"/>'
    m = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <default><geom contype="0" conaffinity="0"/></default>
        <option gravity="0 0 0" timestep=".002"/>
        <worldbody>
          <body name="arm">
            <joint name="shoulder" axis="0 0 1" damping=".2"/>
            <geom type="sphere" size=".05" pos=".15 0 0" mass="2"/>
            <body name="hand" pos=".3 0 0">
              <joint name="elbow" axis="0 0 1" damping=".1"/>
              <geom name="tip" type="sphere" size=".05" pos=".3 0 0" mass="1"/>
            </body>
          </body>{doors}
        </worldbody>
        <contact>{pairs}</contact>
        <actuator><position joint="shoulder" kp="5" kv=".1"/></actuator>
      </mujoco>""")
    engines.prefer_forest(m)
    return m


def init(args):
    m = scene(args.doors, args.chain)
    info = ffi.init(
        model=m, foot_pairs=[], max_contacts=8, max_rows=96, sleeping=args.sleeping, islands=args.islands
    )
    print("build", info["key"], info["rec_words"], m.nv)
    return m, info


def check(m, info, args):
    batch = 1024
    q = torch.zeros(batch, m.nq, device="cuda")
    v = torch.zeros_like(q)
    u = torch.full((batch, 1), 0.15, device="cuda")
    warm = torch.zeros_like(v)
    fr = torch.ones(batch, device="cuda")
    com = torch.zeros(batch, info["com_words"], device="cuda")
    v[:, 0] = 0.2
    v[:, 3] = 0.45  # a second independent tree, never touching the arm
    q[batch // 2 :, 0] = -0.25  # the other worlds have no contacts
    if args.chain:
        v[:, 4] = 0.1
        v[:, 9] = 0.12
    h = 2e-4
    q[1, 2], q[2, 2] = h, -h
    gq = torch.zeros_like(q)
    gv = torch.zeros_like(v)
    gv[:, :4] = torch.tensor([0.5, 0.25, 1.0, 0.3], device="cuda")

    gv[batch // 2 :, 2] = 0
    if args.chain:
        gv[:, 4:10] = torch.arange(6, device="cuda") / 7
        gv[:, -1] = 6.0 / 7

    def step():
        return ffi.forward(q, v, warm, u, fr, com, iterations=10, substeps=args.substeps, tape=True, contacts=True)

    def adjoint(x):
        return ffi.backward(x[-1], fr, com, gq, gv, ctrl=u, substeps=args.substeps, clamp_kv=0, normal=3)

    out = step()
    grad = adjoint(out)
    print("info", out[3][0], out[3][-1], "grad", grad[0][0, :4], "dv", out[1][0, :4])
    assert all(torch.isfinite(t).all() for t in out[:3] + grad[:3])
    expected = 5 if args.chain else 0
    assert (out[3][: batch // 2, 1] == 1 + expected).all() and (out[3][batch // 2 :, 1] == expected).all()
    assert (out[3][:, 3] == 0).all()
    from nablaengine.forest_engine.adjoint import ADJ_REPLAY_MISMATCH, ADJ_ROWS_SKIPPED

    assert not (grad[3] & (ADJ_REPLAY_MISMATCH | ADJ_ROWS_SKIPPED)).any()
    loss = (gv * out[1]).sum(1)
    fd = (loss[1] - loss[2]) / (2 * h)
    print("wake FD", fd.item(), "analytic", grad[0][0, 2].item())
    assert fd.abs() > 0.001
    torch.testing.assert_close(fd, grad[0][0, 2], atol=1e-4, rtol=0.01)
    result = dict(
        q=out[0].cpu().numpy(),
        v=out[1].cpu().numpy(),
        warm=out[2].cpu().numpy(),
        qbar=grad[0].cpu().numpy(),
        vbar=grad[1].cpu().numpy(),
        ubar=grad[2].cpu().numpy(),
        info=out[3].cpu().numpy(),
    )
    if args.save:
        np.savez(args.save, **result)
    if args.reference:
        with np.load(args.reference) as ref:
            for k, a in result.items():
                print(k, "max abs", np.max(abs(a - ref[k])))
                np.testing.assert_array_equal(a, ref[k])
    if args.sleeping:

        def masks(x):
            records = x[-1].cpu().numpy().reshape(batch, args.substeps, -1)
            return tape.decode(records, m, 8, 96, sleeping=True)["awake_mask"]

        mask = masks(out)
        touched = ((1 << 9) - 1) | (1 << (m.ntree - 1)) if args.chain else 7
        assert (mask[: batch // 2] == touched).all() and (mask[batch // 2 :] == touched - 2).all(), mask
        ones = torch.ones_like(v)
        dq, dv, *_ = ffi.backward(
            out[-1], fr, com, ones, ones, ctrl=u, substeps=args.substeps, clamp_kv=0, normal=3
        )
        for g in (dq, dv):
            idle = g[:, 10:-1] if args.chain else g[:, 4:]
            assert not idle.any() and not g[batch // 2 :, 2].any()
        if not args.chain:
            # Stationary without contact, a control-only wake, threshold
            # boundaries, stale warm starts, and the high word of the mask.
            q0, v0, u0 = q.clone(), v.clone(), u.clone()
            q.zero_()
            q[:, 2] = 0.5
            v.zero_()
            u.zero_()
            warm.fill_(3.0)
            u[1] = 0.1
            v[2, -1] = 5e-7
            v[3, -1] = 2e-6
            test = step()
            states = masks(test)
            assert list(states[:4, 0]) == [0, 1, 0, 1 << (m.ntree - 1)], states
            assert not test[2][0].any()
            assert torch.equal(test[0][2], q[2]) and torch.equal(test[1][2], v[2])
            assert not any(g[0].any() for g in adjoint(test)[:3])
            # The arm crosses the gap during the first substep. The second
            # must see the sleeping door in collision and wake it immediately.
            q.zero_()
            v.zero_()
            warm.zero_()
            q[:, 0] = -0.009
            v[:, 0] = 0.6
            wake = ffi.forward(q, v, warm, u, fr, com, tape=True, substeps=2)
            trace = tape.decode(wake[-1].cpu().numpy().reshape(batch, 2, -1), m, 8, 96, sleeping=True)
            assert (trace["awake_mask"] == [1, 3]).all()
            assert (wake[1][:, 2] > 0).all()
            q.copy_(q0)
            u.copy_(u0)
            v.copy_(v0)
            warm.zero_()
        print("awake masks and stop gradients passed")

    # Separate graphs keep CPU launch overhead out of the timing.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            adjoint(step())
    torch.cuda.current_stream().wait_stream(stream)
    fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd, stream=stream):
        x = step()
    with torch.cuda.graph(bwd, stream=stream):
        grads = adjoint(x)
    fwd.replay()
    bwd.replay()
    for a, b in zip(x[:3] + grads[:3], out[:3] + grad[:3]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.reps)]
    for start, mid, end in events:
        start.record()
        fwd.replay()
        mid.record()
        bwd.replay()
        end.record()
    torch.cuda.synchronize()
    times = [[a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)] for a, b, c in events]
    print("forward/adjoint/total ms", np.median(times, axis=0))


def check_loads():
    from nablaengine.params import PhysicsParams

    m = mujoco.MjModel.from_xml_string("""
    <mujoco>
    <default><geom contype="0" conaffinity="0"/></default>
    <option integrator="implicitfast" gravity="0 0 0"/>
    <worldbody>
    <body name="a"><freejoint/><geom name="ball" type="sphere" size=".1" mass="2"/></body>
    <body name="b" pos="2 0 0"><freejoint/><geom name="box" type="box" size=".1 .2 .3" mass="1"/></body>
    <body name="c" pos="5 0 0"><joint name="j" limited="true" range="-10 10"/><geom type="sphere" size=".1"/></body>
    </worldbody>
    <contact><pair geom1="ball" geom2="box"/></contact>
    <actuator><motor joint="j"/></actuator></mujoco>""")
    engines.prefer_forest(m)
    params = PhysicsParams(("gravity", "xfrc"), xfrc_bodies=("a",))
    info = ffi.init(
        model=m,
        foot_pairs=[],
        max_contacts=8,
        max_rows=96,
        params=params,
        sleeping=True,
        islands=True,
        capacity_diag=True,
    )
    q = torch.tensor(m.qpos0, dtype=torch.float32, device="cuda").repeat(5, 1)
    v = torch.zeros((5, m.nv), device="cuda")
    u = torch.zeros((5, m.nu), device="cuda")
    q[4, -1] = 0.5
    v[3, 10] = 0.3
    f = torch.ones(5, device="cuda")
    com = torch.zeros((5, info["com_words"]), device="cuda")
    g, x = np.zeros((5, 3), np.float32), np.zeros((5, 9), np.float32)
    g[1, 2] = -9.81
    x[2, 0] = 10.0
    com[:, -info["param_words"] :] = torch.tensor(params.pack(m.nv, gravity=g, xfrc=x), device="cuda")
    out = ffi.forward(q, v, v, u, f, com, tape=True, substeps=1)
    grad = ffi.backward(
        out[-1], f, com, torch.ones_like(q), torch.ones_like(v), substeps=1, clamp_kv=0, normal=3, ctrl=u
    )
    mask = tape.decode(out[-1].cpu().numpy(), m, 8, 96, sleeping=True)["awake_mask"]
    print("rest/gravity/wrench/spin/limit masks", mask)
    assert list(mask) == [0, 3, 1, 2, 4]
    assert abs(out[1][1, 2].item() + 9.81 * m.opt.timestep) < 1e-6
    assert abs(out[1][2, 0].item() - 5 * m.opt.timestep) < 1e-6
    assert all(torch.isfinite(t).all() for t in out[:3] + grad)
    assert not grad[0][0].any() and not grad[1][0].any()
    assert not grad[0][2, 7:14].any() and not grad[1][2, 6:12].any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="build only the exact adjoint variant")
    parser.add_argument("--loads", action="store_true")
    parser.add_argument("--sleeping", action="store_true")
    parser.add_argument("--islands", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--doors", type=int, default=16)
    parser.add_argument("--chain", action="store_true")
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args()
    if args.quick:
        ffi.VARIANTS = jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT,)
    if args.loads:
        check_loads()
    else:
        if args.doors < (9 if args.chain else 3):
            parser.error("need at least 9 doors with --chain, 3 otherwise")
        model, info = init(args)
        check(model, info, args)
