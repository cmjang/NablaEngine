"""Replay recorded G1 steps on a room and stacked copies, checking Z culling against a saved run."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from nablaengine import engines, terrain, torch_ffi as ffi
from nablaengine.params import PhysicsParams


def measure(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    for _ in range(5):
        graph.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(5):
        a.record()
        for i in range(30):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)/30)
    assert result is not None
    return np.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("room")
    parser.add_argument("inputs")
    parser.add_argument("reference", type=Path)
    parser.add_argument("--z-cull", action="store_true")
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text())
    art = json.loads(Path(meta["artifact"]).read_text())
    m = mujoco.MjModel.from_xml_path(str(args.meta.parent / meta["xml"]))
    engines.prefer_forest(m)
    cfg = terrain.TerrainConfig(**art["terrain"], z_cull=args.z_cull)
    params = PhysicsParams(tuple(art["params"][:-1]), **art["params"][-1])
    info = ffi.init(model=m, foot_pairs=meta["foot_pair_ids"], terrain=cfg, params=params,
                    contact_forces="substeps", max_contacts=64, max_rows=320,
                    contact_surrogate=True, com_body=art["com_body"])
    print("artifact", info["key"])
    ter = terrain.Terrain.load(args.room)
    steps, rays = torch.load(args.inputs, weights_only=False)
    print("steps", len(steps), steps[0][0].shape, "rays", len(rays))
    args.reference.mkdir(exist_ok=True)
    for levels in (1, 5):
        rows = np.tile(ter.meshes, (levels, 1))
        rows[:, 2] += np.repeat(np.arange(levels)*4., len(ter.meshes))
        tables = dict(ter.mesh_data, c_gmesh=np.tile(ter.mesh_data["c_gmesh"], levels))
        scene = replace(ter, meshes=rows, mesh_data=tables, material=None)
        ffi.set_terrain(scene, cell=.25)
        times = []
        for i, row in enumerate(steps):
            q, v, w, u, fr, com, it, ss = row
            def forward():
                return ffi.forward(q, v, w, u, fr, com, iterations=it, substeps=ss, tape=True, contacts=True)
            out = forward()
            gv, gq = torch.ones_like(v), torch.zeros_like(q)
            def reverse():
                return ffi.backward(out[-1], fr, com, gq, gv, ctrl=u, substeps=ss)
            grad = reverse()
            path = args.reference / f"{levels}-{i}.pt"
            data = [x.detach().cpu() for x in (*out[:3], out[4], *grad) if torch.is_tensor(x)]
            assert all(torch.isfinite(x).all() for x in data)
            if args.z_cull:
                for a, b in zip(data, torch.load(path, weights_only=True), strict=True):
                    assert torch.equal(a, b), (levels, i, a.shape, (a-b).abs().max())
            else:
                torch.save(data, path)
            if i in (0, len(steps)//2, len(steps)-1):
                times.append([measure(forward), measure(reverse)])
        ra, kw = rays[0]
        def cast():
            return ffi.raycast(*ra, **kw)
        scan = cast()
        path = args.reference / f"scan-{levels}.pt"
        if args.z_cull:
            for key, value in torch.load(path, weights_only=True).items():
                assert torch.equal(scan[key], value)
        else:
            torch.save(scan, path)
        print(levels, "mean forward / adjoint ms", np.mean(times, axis=0),
              "scan", scan["distances"].shape, measure(cast), "ms")


if __name__ == "__main__":
    main()
