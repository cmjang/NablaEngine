"""ACP 23-DOF G1 schedule regression and CUDA-event timing. Run in separate processes.

    META=../nabla_g1_23dof/acp_g1_23dof_nabla_meta.json
    python scripts/torch_ctrl_schedule_check.py "$META" --save /tmp/off.pt
    python scripts/torch_ctrl_schedule_check.py "$META" --z-cull --reference /tmp/off.pt

Build from the XML and DR layout. Split calls are a numerical reference only.
No training artifacts are updated.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, terrain, torch_ffi as ffi
from nablaengine.params import PhysicsParams


def setup(args):
    meta = json.loads(args.meta.read_text())
    spec = json.loads(Path(meta["artifact"]).read_text())
    m = mujoco.MjModel.from_xml_path(str(args.meta.parent / meta["xml"]))
    engines.prefer_forest(m)
    params = PhysicsParams(tuple(spec["params"][:-1]), **spec["params"][-1])
    cfg = terrain.TerrainConfig(**dict(spec["terrain"], z_cull=args.z_cull))
    info = ffi.init(model=m, foot_pairs=spec["foot_pairs"], terrain=cfg, params=params,
                    contact_forces="substeps", max_contacts=spec["maxcon"], max_rows=spec["nefc"],
                    contact_surrogate=not args.contact_grad, contact_grad=args.contact_grad,
                    com_body=spec["com_body"])
    z = bool(info["terrain"].get("z_cull"))
    print(info["artifact"], "z_cull", z, "B", args.batch, "S", args.steps)
    assert info["ctrl_schedule"] and info["compact_grid"]
    assert z == args.z_cull and info["contact_grad"] == args.contact_grad
    # Overlap all floors in XY to exercise vertical rejection, including rays.
    boxes = np.array([[0, 0, 4 * k - .1, *np.eye(3).ravel(), 2, 2, .1] for k in range(5)])
    ffi.set_terrain(terrain.Terrain(boxes=boxes))
    return m, nominal_com(meta, info, args.batch)


def nominal_com(meta, info, batch):
    """Nominal ACP per-world DR buffer for the 23-DOF G1 checks."""
    com = torch.zeros(batch, info["com_words"], device="cuda")
    for name, (start, width) in info["com_layout"].items():
        if name == "com_offset":
            continue
        if name == "params.body_inertial":
            val = [[mass, *inertia, 0, 0, 0] for mass, inertia in
                   zip(meta["nominal_leg_masses"], meta["nominal_leg_inertias"], strict=True)]
        else:
            val = meta["nominal_" + name.split(".")[1].removeprefix("actuator_").removeprefix("dof_")]
        com[:, start:start + width] = torch.tensor(val, device="cuda").reshape(-1)
    return com


def compare(label, actual, expected):
    print(label)
    assert actual.keys() == expected.keys()
    for name, a in actual.items():
        b = expected[name].to(a.device)
        x, y = a.detach().double(), b.detach().double()
        diff = (x - y).abs()
        rel = diff / y.abs().clamp_min(1e-12)
        msg = f"{name:14s} max_abs={diff.max().item():.12e} max_rel={rel.max().item():.12e}"
        if name in ("dqpos", "dqvel", "dctrl"):
            cos = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)
            msg += f" cos={cos.item():.15f}"
        print(msg)
        assert torch.isfinite(x).all()
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def benchmark(calls, reps, train):
    # Pre-sliced inputs for both paths. No contact decoding or gradient packing in the timed region.
    for _ in range(6):
        for fn in calls:
            fn()
    graphs = [torch.cuda.CUDAGraph() for _ in calls]
    outputs = []
    for graph, fn in zip(graphs, calls, strict=True):
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs.append(fn())
        graph.replay()
    torch.cuda.synchronize()
    split_out, fused_out = outputs
    if train:
        split_out = (*split_out[:2], torch.stack(split_out[2:], 1))
    for a, b in zip(split_out, fused_out, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for mode, functions in (("eager", calls), ("graph", [g.replay for g in graphs])):
        events = [[], []]
        for j in range(reps):
            for i in (j % 2, 1 - j % 2):
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                functions[i]()
                b.record()
                events[i].append((a, b))
        torch.cuda.synchronize()
        times = np.array([[a.elapsed_time(b) for a, b in group] for group in events])
        split, fused = np.median(times, axis=1)
        print(f"{mode} median of {reps}: split={split:.6f} ms schedule={fused:.6f} ms speedup={split/fused:.4f}x")


def benchmark_adjoint(q, v, w, schedule, fr, com, cq, cv, reps):
    """Separate CUDA events for taped forward and adjoint on the same XI_LAG inputs."""
    steps = schedule.shape[1]
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(reps)]
    for i in range(-30, reps):
        if i >= 0:
            a, b, c = events[i]
            a.record()
        out = ffi.forward(q, v, w, schedule, fr, com, substeps=steps, contacts=True, tape=True)
        if i >= 0:
            b.record()
        ffi.backward(out[-1], fr, com, cq, cv, ctrl=schedule, substeps=steps)
        if i >= 0:
            c.record()
    torch.cuda.synchronize()
    times = [[a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)] for a, b, c in events]
    print("taped forward / adjoint / combined median ms", np.median(times, axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("--contact-grad", action="store_true")
    parser.add_argument("--z-cull", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--reps", type=int, default=101)
    args = parser.parse_args()
    torch.manual_seed(174)
    m, com = setup(args)
    B, S = args.batch, args.steps
    q = torch.tensor(m.qpos0, device="cuda", dtype=torch.float32).repeat(B, 1)
    q[:, 2].uniform_(.778, .805)
    q[:, 7:].normal_(0, .008)
    v = torch.randn(B, m.nv, device="cuda") * .03
    w = torch.randn_like(v)
    fr = torch.empty(B, device="cuda").uniform_(.7, 1.2)
    cq, cv = torch.randn_like(q), torch.randn_like(v)
    random = torch.randn(B, S, m.nu, device="cuda") * .04
    lag = torch.arange(B, device="cuda")[:, None] % (S + 1)
    schedule = torch.where((lag > torch.arange(S, device="cuda"))[..., None], random[:, :1], random[:, -1:])
    q.requires_grad_()
    v.requires_grad_()
    decay = .73

    def step(state, u, count, first, clamp):
        return ffi.step(*state, u, fr, com, substeps=count, contacts=True, grad_decay=decay if first else 1.,
                        clamp_kv=clamp, normal=3)

    def evaluate(ctrl, split, clamp=0):
        state, tables = (q, v, w), []
        for k in range(S if split else 1):
            u = ctrl[:, k].contiguous() if split and ctrl.ndim == 3 else ctrl
            *state, con = step(state, u, 1 if split else S, k == 0, clamp)
            tables.append(con)
        raw = torch.cat(tables, dim=1)
        table = ffi.contact_table(raw, substeps=S)
        assert table["force"].abs().amax() > 0
        outputs, cots = state[:2], [cq, cv]
        if args.contact_grad:
            outputs.append(table["force"])
            cots.append(torch.full_like(table["force"], 1e-4))
        grads = torch.autograd.grad(outputs, (q, v, ctrl), cots)
        if ctrl.ndim == 3:
            assert grads[2].abs().amax(dim=(0, 2)).min() > 0
        return dict(qpos=state[0], qvel=state[1], warm=state[2], contacts=raw, force=table["force"],
                    dqpos=grads[0], dqvel=grads[1], dctrl=grads[2])

    shared = random[:, 0].contiguous().requires_grad_()
    schedule.requires_grad_()
    baseline = evaluate(shared, False)
    repeated = evaluate(shared[:, None].expand(-1, S, -1).contiguous(), False)
    for key in baseline.keys() - {"dctrl"}:
        torch.testing.assert_close(baseline[key], repeated[key], rtol=0, atol=0)
    ffi.read_diagnostics()
    result = evaluate(schedule, False)
    torch.testing.assert_close(ffi.last_contacts()["force"], result["force"], rtol=0, atol=0)
    counters = ffi.read_diagnostics()
    print("schedule calls", counters["fwd_calls"], counters["bwd_calls"])
    assert counters["fwd_calls"] == counters["bwd_calls"] == 1
    assert not (counters["nonfinite_rows"] or counters["fwd_contact_overflow_worlds"]
                or counters["fwd_row_overflow_worlds"])
    print("valid contacts/substep", ffi.contact_table(result["contacts"])["valid"].sum((0, 2)).tolist())
    compare("XI_LAG vs split", result, evaluate(schedule, True))
    for clamp in (0, 1, 2):
        u = random.detach().requires_grad_()
        compare(f"distinct controls clamp_kv={clamp} vs split", evaluate(u, False, clamp), evaluate(u, True, clamp))
    try:
        ffi.step(q, v, w, schedule, fr, com, substeps=S + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid schedule accepted")
    scan = ffi.raycast(q[:, :3].detach(), torch.eye(3, device="cuda").expand(B, 3, 3), *ffi.grid_pattern(device="cuda"))
    data = {"2D": baseline, "3D": result, "rays": scan}
    if args.reference:
        ref = torch.load(args.reference, weights_only=True, map_location="cpu")
        for name in data:
            compare(name + " vs reference", data[name], ref[name])
    if args.save:
        torch.save({k: {n: x.detach().cpu() for n, x in d.items()} for k, d in data.items()}, args.save)

    # Check the packed DR tail after S controls and the low-level, non-autograd API.
    def manual(u):
        out = ffi.forward(q, v, w, u, fr, com, substeps=S, tape=True)
        return ffi.backward(out[-1], fr, com, cq, cv, ctrl=u, substeps=S)

    g = manual(shared)
    h = manual(shared[:, None].expand(-1, S, -1).contiguous())
    assert h[2].shape == schedule.shape
    for i in (0, 1, 3, 4, 5):
        torch.testing.assert_close(g[i], h[i], rtol=0, atol=0)
    total = torch.zeros_like(g[2])
    for part in reversed(h[2].unbind(1)):
        total += part
    # 2D accumulates with fused multiply-add. Summing already rounded
    # 3D gradients has an additional rounding per term.
    err = (total - g[2]).abs()
    print("2D vs sum of rounded 3D dctrl", f"max_abs={err.max().item():.12e}",
          f"max_rel={(err / g[2].abs().clamp_min(1e-12)).max().item():.12e}")
    assert (err <= 2 * S * torch.finfo(total.dtype).eps * h[2].abs().sum(1)).all()
    print("repeated controls and shared DR gradients passed")
    if not args.reps:
        return
    # Fresh leaves keep AccumulateGrad nodes from the checks off the capture stream.
    q, v, schedule = (t.detach().requires_grad_() for t in (q, v, schedule))
    parts = tuple(x.detach().contiguous().requires_grad_() for x in schedule.unbind(1))

    def timed(controls, train):
        state = (q, v, w)
        with torch.set_grad_enabled(train):
            for k, u in enumerate(controls):
                state = step(state, u, S if u.ndim == 3 else 1, k == 0, 0)[:3]
            if train:
                return torch.autograd.grad(state[:2], (q, v, *controls), (cq, cv))
            return state

    ffi.set_diagnostics(False)
    benchmark_adjoint(q, v, w, schedule, fr, com, cq, cv, args.reps)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for train in (False, True):
            print("forward + backward" if train else "forward (no grad)")
            benchmark([lambda: timed(parts, train), lambda: timed((schedule,), train)], args.reps, train)


if __name__ == "__main__":
    main()
