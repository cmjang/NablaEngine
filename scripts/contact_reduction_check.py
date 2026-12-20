"""G1 link reduction, huge slab and vertical culling. Run each build in its own process.

    python scripts/contact_reduction_check.py META --dense --save /tmp/dense.pt
    python scripts/contact_reduction_check.py META --z-cull --dense --reference /tmp/dense.pt
    python scripts/contact_reduction_check.py META --z-cull --reference /tmp/dense.pt

META is the ACP 23-DOF DR meta JSON. --artifact loads an existing library instead.
Timings are medians of CUDA Graph replays on the current GPU.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import terrain, torch_ffi as ffi
from torch_ctrl_schedule_check import nominal_com, setup

LINKS = ("left_knee_link", "right_knee_link", "pelvis", "left_ankle_roll_link", "right_ankle_roll_link",
         "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


def measure(fn, repeats):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    for _ in range(5):
        graph.replay()
    times = []
    for _ in range(11):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(repeats):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / repeats)
    assert result is not None
    return np.median(times)


def reduction(raw, meta, info):
    slots = [LINKS.index(b) if b in LINKS else -1 for b in meta["pair_source_bodies"]]
    slots += [slots[p] for _, p, _ in info["terrain_geoms"]]
    ids = torch.tensor(slots, device="cuda")
    B, S, L = len(raw), 4, len(LINKS)

    def scatter(z=False):
        table = ffi.contact_table(raw, S)
        p, f = table["pair"], table["force"]
        slot = ids[p.clamp(0, len(ids)-1).long()]
        hit = (p >= 0) & (p < len(ids)) & (slot >= 0)
        dst = torch.where(hit, slot, L)
        if z:
            out = f.new_zeros((B, S, L+1))
            out.scatter_add_(2, dst, torch.where(hit, f[..., 2], 0.))
            return out[:, :, :L].abs().amax(1)
        # Apply ACP's original rank-3 scatter independently to each component.
        xyz = []
        for component in f.unbind(-1):
            out = f.new_zeros((B, S, L+1))
            out.scatter_add_(2, dst, torch.where(hit, component, 0.))
            xyz.append(out[:, :, :L])
        return torch.stack(xyz, -1)

    def fast():
        return ffi.reduce_contacts(raw, ids, L, S)["force_xyz"]

    def peak():
        return ffi.reduce_contacts(raw, ids, L, S, peaks=True)

    result = peak()
    leaf = raw.detach().requires_grad_()
    reference = ffi.reduce_contacts(leaf, ids, L, S, peaks=True)
    grad, = torch.autograd.grad(reference["force_xyz"].sum(), leaf)
    table = ffi.contact_table(raw, S)
    pair = table["pair"]
    dst = ids[pair.clamp(0, len(ids)-1).long()]
    valid = (pair >= 0) & (pair < len(ids)) & (dst >= 0)
    # Independent ordered FP32 reference without scatter or atomic operations.
    serial = raw.new_zeros((B, S, L, 3))
    links = torch.arange(L, device=raw.device)
    for k in range(pair.shape[-1]):
        hit = valid[..., k, None] & (dst[..., k, None] == links)
        serial += torch.where(hit[..., None], table["force"][:, :, k, None, :], 0.)
    print("ordered_xyz max_abs", float((serial - result["force_xyz"]).abs().max()))
    assert torch.equal(serial, result["force_xyz"])
    assert torch.equal(ffi.contact_table(grad, S)["force"], valid[..., None].expand(-1, -1, -1, 3).float())
    # The graph must read the new input on replay and not cache the peak.
    buf = torch.empty_like(raw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = ffi.reduce_contacts(buf, ids, L, S, peaks=True)
    for source in (torch.zeros_like(raw), raw):
        buf.copy_(source)
        graph.replay()
        for key, value in ffi.reduce_contacts(source, ids, L, S, peaks=True).items():
            assert torch.equal(replayed[key], value)
    print("graph replay and force gradient passed")
    assert result["force_xyz"].abs().max() > 0
    for name, a, b in (("xyz", fast(), scatter()), ("peak_z", fast()[..., 2].abs().amax(1), scatter(True)),
                       *((key, result[key], reference[key]) for key in result)):
        diff = float((a-b).detach().abs().max())
        print(name, "max_abs", diff)
        assert diff < 1e-5
    # Invalid pairs, no hits, cross-warp slots and deterministic ties.
    synthetic = raw[:3].clone().zero_()
    rows = synthetic.view(3, S, info["maxcon"], -1)
    rows[..., 0] = -1
    rows[1, 1, 2, 0] = 0
    rows[1, 1, 2, 8] = 2
    rows[1, 1, 2, 2] = 5
    rows[1, 2, 37, 0] = 0
    rows[1, 2, 37, 8] = -2
    rows[2, 0, 0, 0] = 50000
    check = ffi.reduce_contacts(synthetic, ids.new_tensor([33]), 35, S, peaks=True)
    assert check["peak_pos"][1, 33, 0] == 5 and check["force_xyz"].abs().sum() == 4
    print("reduction us", {k: round(float(measure(fn, 100)), 4) for k, fn in
          (("scatter_xyz", scatter), ("native_xyz", fast), ("with_peaks", peak), ("scatter_z", lambda: scatter(True)),
           ("compact_z", lambda: fast()[..., 2].abs().amax(1)))})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("meta", type=Path)
    ap.add_argument("--artifact", type=Path)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--z-cull", action="store_true")
    ap.set_defaults(contact_grad=False, steps=4)
    args = ap.parse_args()
    torch.manual_seed(342)
    B = args.batch
    meta = json.loads(args.meta.read_text())
    if args.artifact:
        info = ffi.init(artifact=args.artifact)
        m = mujoco.MjModel.from_xml_path(str(args.meta.parent / meta["xml"]))
        com = nominal_com(meta, info, B)
    else:
        m, com = setup(args)
        info = ffi.init()
    z = info["terrain"].get("z_cull", False)
    assert info["compact_grid"]
    compact = not args.dense
    print(info["artifact"], "z", z, "compact", compact)
    q = torch.tensor(m.qpos0, device="cuda", dtype=torch.float32).repeat(B, 1)
    q[:, :2].uniform_(-.1, .1)
    q[:, 2].uniform_(.778, .805)
    q[:, 7:].normal_(0, .008)
    # Outside the local grid, slab boundary and outside the slab.
    q[:5, 0] = q.new_tensor([25., 499.99, -499.99, 501., -501.])
    v = torch.randn(B, m.nv, device="cuda")*.03
    w, fr = torch.zeros_like(v), torch.ones(B, device="cuda")
    u = torch.randn(B, m.nu, device="cuda")*.03
    cq, cv = torch.randn_like(q), torch.randn_like(v)
    rays = ffi.grid_pattern(device="cuda")
    rot = torch.eye(3, device="cuda").expand(B, 3, 3)
    data = {}
    ffi.set_diagnostics(False)
    for name in ("stack", "slab"):
        def box(x, z, size):
            return [x, 0, z-.1, *np.eye(3).ravel(), size, size, .1]
        if name == "stack":
            boxes = [box(0, 4*k, 2.) for k in range(12)]
        else:
            boxes = [box(1., .1, .25), box(0., 0., 500.), box(-1., .2, .3)]
        scene = terrain.Terrain(boxes=np.array(boxes))
        start = time.perf_counter()
        ffi.set_terrain(scene, compact=compact)
        upload = time.perf_counter()-start
        arrays = ffi._TERRAIN[torch.cuda.current_device()]["uploads"][0]
        starts = arrays["cell_start"].cpu().numpy()
        n = max(0, -int(starts[0]))
        local = np.diff(starts[7:] if n else starts)
        mem = sum(arrays[k].nbytes for k in ("cell_items", "cell_start", "elem_cell", "grid"))
        print(name, "grid_bytes", mem, "global", n, "local_refs", local.sum(),
              "max_local", local.max(initial=0), "upload_s", round(upload, 4))

        def forward():
            return ffi.forward(q, v, w, u, fr, com, substeps=4, tape=True, contacts=True)

        def scan(extended=False):
            return ffi.raycast(q[:, :3], rot, *rays, return_ids=extended)

        out = forward()
        grad = ffi.backward(out[-1], fr, com, cq, cv, ctrl=u, substeps=4)
        edge = torch.tensor([[.8, 0., -.6], [-.8, 0., -.6], [0., .8, -.6], [0., -.8, -.6]], device="cuda")
        angled = [t for extended in (False, True)
                  for t in ffi.raycast(q[:, :3], rot, torch.zeros_like(edge), edge, return_ids=extended).values()]
        data[name] = [t.cpu() for t in (*out[:-1], *grad, *scan().values(), *scan(True).values(), *angled)]
        print(name, "step_us", measure(forward, 9), "rays_us", measure(scan, 30))
        if name == "slab":
            reduction(out[4], meta, info)
    if args.reference:
        ref = torch.load(args.reference, weights_only=True)
        for name, rows in data.items():
            for a, b in zip(rows, ref[name], strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            print(name, "max_abs=0 states, info, contacts, adjoint, rays, extended rays")
    if args.save:
        torch.save(data, args.save)


if __name__ == "__main__":
    main()
