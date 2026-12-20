"""Compare analytic rollout VJPs with centered FP32-engine differences on the ACP G1.

    python scripts/contact_onset_grad_check.py ../nabla_g1_23dof/acp_g1_23dof_nabla_meta.json

One step is one physics tick. Differentiate a terminal height / velocity
probe w.r.t. initial height, joint angles and velocities (including base
velocities), and the first control. Later targets are constant. FD includes
any changes to the contact set and warm starts. A discontinuity has no
unique derivative. Report the fraction of columns with different contact
counts on the two sides, plus FD sensitivity to halving h. The norm ratio
is ||adj|| / ||FD||. Sign agreement excludes |FD| <= 1e-4.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import terrain, torch_ffi as ffi
from torch_ctrl_schedule_check import nominal_com


def metrics(grad, fd):
    g, f = grad.double(), fd.double()
    valid = f.abs() > 1e-4
    return dict(cos=float(torch.nn.functional.cosine_similarity(g, f, dim=0)),
                norm_ratio=float(g.norm() / f.norm().clamp_min(1e-15)),
                sign=float((g[valid].sign() == f[valid].sign()).double().mean()),
                max_abs=float((g-f).abs().max()), adj_norm=float(g.norm()), fd_norm=float(f.norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--eps", type=float, default=2e-4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 5e-5 <= args.eps <= .001:
        parser.error("use 5e-5 <= --eps <= .001 to bracket the contact transition")
    meta = json.loads(args.meta.read_text())
    m = mujoco.MjModel.from_xml_path(str(args.meta.parent / meta["xml"]))
    info = ffi.init(artifact=args.artifact or meta["artifact"])
    assert info["contact_surrogate"] and m.nu == 23 and info["nu"] == m.nu
    print(info["artifact"], "dt", m.opt.timestep, "h", args.eps)
    ffi.set_terrain(terrain.Terrain(boxes=np.array([[0, 0, -.1, *np.eye(3).ravel(), 2, 2, .1]])))
    com = nominal_com(meta, info, 1)
    q0 = torch.tensor(m.qpos0, device="cuda", dtype=torch.float32)
    v0 = torch.zeros(m.nv, device="cuda")
    dims = 1 + m.nu + m.nv + m.nu
    horizons = (1, 4, 16, 32)
    variants = dict(default={}, cone=dict(cone_mu=.1), clip=dict(impulse_clip=.5),
                    surrogate=dict(cone_mu=.1, impulse_clip=.5), decay=dict(grad_decay=.95))

    def rollout(z, vz, dx, steps, opts):
        B = len(dx)
        dq, dv, du = dx.split([1 + m.nu, m.nv, m.nu], 1)
        q = torch.cat((q0[:2].expand(B, -1), z + dq[:, :1], q0[3:7].expand(B, -1), dq[:, 1:]), 1)
        v = v0.clone()
        v[2] = vz
        v = v + dv
        w = torch.zeros_like(v)
        fr = torch.ones(B, device="cuda")
        packed = com.expand(B, -1).contiguous()
        ctrl = torch.zeros_like(du, memory_format=torch.contiguous_format)
        values, counts = {}, []
        for k in range(1, steps + 1):
            q, v, w, con = ffi.step(q, v, w, du.contiguous() if k == 1 else ctrl,
                                    fr, packed, substeps=1, contacts=True, **opts)
            counts.append(ffi.contact_table(con)["valid"].reshape(B, -1).sum(1))
            if k in horizons:
                # Accumulate the scalar probe in double to limit cancellation.
                values[k] = q[:, 2].double() + .1*v[:, 2].double() + .03*v[:, 0].double() + .02*v[:, 4].double()
        return values, torch.stack(counts, 1)

    # Locate the first foot contact using the actual engine (no assumed ankle radius).
    z = torch.linspace(.74, .85, 2201, device="cuda")[:, None]
    _, n = rollout(z, -1., z.new_zeros(len(z), dims), 1, {})
    transition = ((n[:-1, 0] > 0) & (n[1:, 0] == 0)).nonzero().flatten()
    assert transition.numel() == 1
    i = int(transition[0])
    touch = float((z[i] + z[i+1]) * .5)
    print("first-contact bracket", float(z[i]), float(z[i+1]), "center", touch)
    eye = torch.eye(dims, device="cuda") * args.eps
    perturb = torch.cat([eye, -eye, .5*eye, -.5*eye])
    rows = []
    print("scene  ticks  mode  cos  norm_ratio  sign  max_abs  adj_norm  fd_norm  count_flip  fd_half_rel")
    for scene, height, vz in (("air", touch + 1., 0.), ("stance", touch - .002, 0.), ("onset", touch, -1.)):
        values, counts = rollout(height, vz, perturb, max(horizons), {})
        if scene == "air":
            assert not counts.any()
        if scene == "onset":
            assert counts[0, 0] == 0 and counts[dims, 0] > 0
        if scene == "stance":
            assert (counts > 0).all()
        for mode, opts in variants.items():
            x = eye.new_zeros(1, dims, requires_grad=True)
            results, nominal = rollout(height, vz, x, max(horizons), opts)
            for k in horizons:
                plus, minus, hp, hm = values[k].chunk(4)
                fd = (plus - minus) / (2 * args.eps)
                half = (hp - hm) / args.eps
                grad = torch.autograd.grad(results[k].sum(), x, retain_graph=k != max(horizons))[0][0]
                assert torch.isfinite(grad).all() and torch.isfinite(fd).all()
                flips = (counts[:dims, :k] != counts[dims:2*dims, :k]).any(1)
                stats = metrics(grad, fd)
                stats.update(count_flip=float(flips.double().mean()),
                             fd_half_rel=float((fd-half).norm()/fd.norm().clamp_min(1e-15)))
                print(scene, k, mode, *(f"{t:.7g}" for t in stats.values()))
                rows.append(dict(scene=scene, ticks=k, mode=mode, **stats,
                                 height_grad=float(grad[0]), height_fd=float(fd[0]), height_half=float(half[0]),
                                 contacts=nominal[0, :k].tolist()))
    if args.output:
        args.output.write_text(json.dumps(dict(eps=args.eps, touch=touch, variants=variants, rows=rows), indent=2))


if __name__ == "__main__":
    main()
