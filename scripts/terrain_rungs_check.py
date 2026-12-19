"""Time a taped G1 step and its adjoint, then check cylinder gradients on a fixed contact set.

    python scripts/terrain_rungs_check.py ../nabla_g1_23dof/acp_g1_23dof_nabla_meta.json

The poses and rung heights assume the ACP 23-DOF G1 with capsule feet. Each
trial starts at the same inputs. The three courses have equal outer dimensions
for boxes and cylinders, but different contact counts. Compare each course to
itself across revisions. --save DIR writes the outputs for that comparison.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, terrain, torch_ffi as ffi


def benchmark(m, args):
    batch = args.worlds
    torch.manual_seed(123)
    q = torch.tensor(m.qpos0, dtype=torch.float32, device="cuda").repeat(batch, 1)
    q[:, 0].uniform_(-0.08, 0.08)
    q[:, 1].uniform_(-0.1, 0.1)
    q[:, 2].uniform_(0.788, 0.792)
    q[:, 7:].normal_(0, 0.008)
    v = torch.randn(batch, m.nv, device="cuda") * 0.03
    u = torch.zeros(batch, m.nu, device="cuda")
    fr = torch.ones(batch, device="cuda")
    com = torch.zeros(batch, 3, device="cuda")
    gq, gv = torch.randn_like(q), torch.randn_like(v)

    def step(contacts=False):
        return ffi.forward(q, v, torch.zeros_like(v), u, fr, com, iterations=10, substeps=1, tape=True,
                           contacts=contacts)

    def adjoint(x):
        return ffi.backward(x[-1], fr, com, gq, gv, ctrl=u, substeps=1)

    print("course      contacts/world  forward_ms  adjoint_ms  total_ms")
    for kind in ("boxes", "cylinders", "capsules"):
        size = [0.03, 0.03, 0.6] if kind == "boxes" else [0.03, 0.6, 0]
        rows = np.array([[0.04 + 0.18 * i, 0, -0.03, 1, 0, 0, 0, 0, 1, 0, -1, 0, *size] for i in range(-4, 5)])
        ffi.set_terrain(terrain.Terrain(**{kind: rows}))
        for _ in range(10):
            adjoint(step())
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.reps)]
        for start, mid, end in events:
            start.record()
            x = step()
            mid.record()
            y = adjoint(x)
            end.record()
        torch.cuda.synchronize()
        times = [[a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)] for a, b, c in events]
        x = step(contacts=True)
        ct = ffi.contact_table(x[4])
        count = ct["valid"].sum().item() / batch
        print(f"{kind:10s} {count:15.3f}", *(f"{t:10.4f}" for t in np.median(times, axis=0)))
        assert count > 0 and all(torch.isfinite(z).all() for z in x[:3] + y[:3])
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            data = dict(zip(("q", "v", "gq", "gv", "gu"), x[:2] + y[:3]))
            data.update({k: z for k, z in ct.items() if torch.is_tensor(z)})
            np.savez(args.save / kind, **{k: z.cpu().numpy() for k, z in data.items()})


def check_gradients(m):
    # A horizontal bar across the right foot, then the flat cap below the left.
    q = torch.tensor(m.qpos0, dtype=torch.float32, device="cuda")
    q[2] += 0.1
    v = torch.linspace(-0.01, 0.01, m.nv, device="cuda")
    v[:2] = torch.tensor([0.02, 0.01], device="cuda")
    u = torch.linspace(-0.03, 0.03, m.nu, device="cuda")
    gq = torch.linspace(0.1, 0.3, m.nq, device="cuda")[None]
    gv = torch.linspace(-0.2, 0.2, m.nv, device="cuda")[None]
    h = 2e-4
    delta = h * torch.eye(m.nq + m.nu, device="cuda")
    states = torch.cat((q, u)) + torch.cat((torch.zeros_like(delta[:1]), delta, -delta))
    qs, us = (z.contiguous() for z in states.split((m.nq, m.nu), dim=1))
    vs = v.repeat(len(states), 1)
    fr = torch.ones(len(states), device="cuda")
    com = torch.zeros(len(states), 3, device="cuda")
    for name, row in (("bar", [0.03, -0.118, 0.0394, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0.05, 0.12, 0]),
                      ("cap", [0.04, 0.118, -0.01, *np.eye(3).ravel(), 0.13, 0.10, 0])):
        ffi.set_terrain(terrain.Terrain(cylinders=np.array([row])))
        out = ffi.forward(qs, vs, torch.zeros_like(vs), us, fr, com, iterations=10, substeps=1, tape=True, contacts=True)
        pairs = ffi.contact_table(out[4])["pair"]
        assert (pairs[0] >= 0).any() and (pairs == pairs[0]).all(), f"{name}: contact set changed"
        loss = (out[0] * gq).sum(-1) + (out[1] * gv).sum(-1)
        plus, minus = loss[1:].chunk(2)
        fd = (plus - minus) / (2 * h)
        grad = ffi.backward(out[-1], fr, com, gq.repeat(len(states), 1), gv.repeat(len(states), 1), ctrl=us, substeps=1)
        for label, ref, actual in (("qpos", fd[:m.nq], grad[0][0]), ("ctrl", fd[m.nq:], grad[2][0])):
            error = ((actual - ref).norm() / ref.norm().clamp_min(1e-8)).item()
            print(f"{name} {label} relative FD error {error:.3g}")
            assert error < 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=60)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text())
    m = mujoco.MjModel.from_xml_path(str(args.meta.parent / meta["xml"]))
    engines.prefer_forest(m)
    cfg = terrain.TerrainConfig(geoms="body", mode="native", cap_points=5, maxcon=64)
    ffi.init(model=m, foot_pairs=meta["foot_pair_ids"], terrain=cfg, max_contacts=64, max_rows=320,
             contact_forces=True, com_body="torso_link")
    benchmark(m, args)
    check_gradients(m)


if __name__ == "__main__":
    main()
