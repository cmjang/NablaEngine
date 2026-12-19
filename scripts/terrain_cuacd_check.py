"""GPU CuACD startup, native sphere contacts and step adjoints on a concave U-channel."""
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cuacd
import mujoco
import numpy as np
import torch
import trimesh

from nablaengine import engines, terrain as T, torch_ffi as ffi


def init_engine(count):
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
    cfg = T.TerrainConfig(geoms="body", mode="native", objects=count, maxcon=8)
    ffi.init(model=model, foot_pairs=[0], terrain=cfg, contact_forces=True, max_contacts=8, max_rows=96)
    return model


def channel():
    # Extrude a single U outline, including the base, with outward winding.
    xy = np.array([[-.4, -.3], [.4, -.3], [.4, .3], [.25, .3],
                   [.25, -.15], [-.25, -.15], [-.25, .3], [-.4, .3]])
    v = np.vstack([np.column_stack((xy, np.full(8, z))) for z in (-.2, .2)])
    top = np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4], [0, 5, 6], [0, 6, 7]])
    f = np.vstack([top[:, ::-1], 8 + top, [[i, (i+1) % 8, 8 + (i+1) % 8] for i in range(8)],
                   [[i, 8 + (i+1) % 8, i+8] for i in range(8)]])
    return v, f


def startup(directory, p, R):
    v, f = channel()
    options = dict(threshold=.025, cache_dir=directory)
    with patch.dict(sys.modules, {"cuacd": None}):
        solid = T.Terrain.from_mesh(v, f, pos=p, rot=R)
        try:
            T.decompose_mesh(v, f, cache=False)
        except ImportError as exc:
            assert "pip install cuacd" in str(exc)
        else:
            raise AssertionError("expected a missing CuACD error")

    with np.testing.assert_raises_regex(ValueError, "pool_bytes"):
        T.decompose_mesh(v, f, pool_bytes=0, **options)
    memory = []

    class MeasuredContext(cuacd.Context):
        def __enter__(self):
            memory.append(torch.cuda.mem_get_info()[0])
            return super().__enter__()

    before = torch.cuda.mem_get_info()[0]
    start = time.perf_counter()
    with patch.object(cuacd, "Context", MeasuredContext):
        clouds = T.decompose_mesh((v, f), **options)
    cold = time.perf_counter() - start
    after = torch.cuda.mem_get_info()[0]
    assert len(memory) == 1 and after - memory[0] >= 480 << 20
    with patch.object(cuacd, "Context", MeasuredContext), patch.object(
            cuacd.Context, "lookahead_decompose", side_effect=RuntimeError("injected failure")):
        with np.testing.assert_raises_regex(RuntimeError, "injected failure"):
            T.decompose_mesh(v, f, cache=False)
    assert len(memory) == 2 and torch.cuda.mem_get_info()[0] - memory[1] >= 480 << 20
    with patch.object(cuacd, "Context", side_effect=AssertionError("cache miss")):
        start = time.perf_counter()
        cached = T.decompose_mesh(v.copy(), f.copy(), **options)
        hot = time.perf_counter() - start
        static = T.Terrain.from_mesh(v, f, pos=p, rot=R, decompose="cuacd", **options)
    print(f"{len(clouds)} hulls, cold {cold*1e3:.2f} ms, cached {hot*1e3:.2f} ms, "
          f"free MiB before/during/after {before >> 20}/{memory[0] >> 20}/{after >> 20}")
    assert len(clouds) > 1
    for i, (cloud, copy) in enumerate(zip(clouds, cached, strict=True)):
        np.testing.assert_array_equal(cloud, copy)
        row = static.meshes[i]
        data = static.mesh_data
        asset = data["c_gmesh"][i]
        start, size = data["c_mvadr"][asset], data["c_mvnum"][asset]
        local = data["c_mvert"].reshape(-1, 3)[start:start + size]
        world = row[:3] + local @ row[3:12].reshape(3, 3).T
        expected = p + cloud @ R.T
        distances = np.linalg.norm(world[:, None] - expected[None, :], axis=2)
        assert max(distances.min(0).max(), distances.min(1).max()) < 1e-6
    asset = T.Terrain.from_hulls(clouds)
    templates, slots = asset.mesh_slots(p, R)
    assert sum(templates.counts) == 0 and (slots[:, -1] == -6).all()
    np.testing.assert_allclose(slots[:, :12], static.meshes[:, :12], atol=1e-6)

    T.decompose_mesh(v, f, **dict(options, threshold=.03))
    T.decompose_mesh(v * 2, f, **options)
    assert len(list(directory.glob("*.npz"))) == 3
    path = directory / "sphere.obj"
    trimesh.creation.icosphere(subdivisions=2).export(path)
    sphere = T.Terrain.from_mesh(path, decompose="cuacd", pool_bytes=256 << 20, **options)
    assert len(sphere.meshes) == 1 and 4 <= sphere.mesh_data["c_mvnum"][0] <= T.MESH_CAPACITY
    # A missing face triggers the automatic remeshing path.
    repaired = T.Terrain.from_mesh(v, f[:-1], decompose="cuacd", cache=False)
    assert len(repaired.meshes) and max(repaired.mesh_data["c_mvnum"]) <= T.MESH_CAPACITY
    return solid, static, templates, slots


def check_mujoco(terrain, p, R):
    spec = mujoco.MjSpec()
    terrain.add_to_spec(spec)
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.05, 0, 0], mass=1.)
    m = spec.compile()
    d = mujoco.MjData(m)
    for x, y in ((0., 0.), (0., .1), (.205, 0.), (-.205, 0.)):
        d.qpos[:3] = p + R @ [x, y, 0.]
        mujoco.mj_forward(m, d)
        assert d.ncon == int(x != 0.)
        if x:
            np.testing.assert_allclose(d.contact.dist, -.005, atol=1e-6)
            np.testing.assert_allclose(d.contact.pos[0], p + np.sign(x) * .2525 * R[:, 0], atol=1e-6)


def contacts(model, name, terrain, slots, p, R):
    ffi.set_terrain(terrain)
    # 5 mm penetration on either inner wall. Perturb along the channel's X axis.
    h = 2e-4
    x = np.array([0., .205, .205 + h, .205 - h, -.205, -.205 + h, -.205 - h, 0.])
    batch = len(x)
    q = torch.tensor(model.qpos0, device="cuda", dtype=torch.float32).repeat(batch, 1)
    q[:, :3] = torch.as_tensor(p + x[:, None] * R[:, 0], device="cuda")
    # Probe both the opening and the center. At exact symmetry the single
    # hull's deep penetration can go undetected, so use the opening as control.
    q[0, :3] += torch.tensor(.10 * R[:, 1], device="cuda")
    v = torch.zeros(batch, model.nv, device="cuda")
    u = torch.zeros(batch, model.nu, device="cuda")
    fr = torch.ones(batch, device="cuda")
    com = T.pack_com(torch.zeros(batch, 3, device="cuda"), torch.tensor(slots, device="cuda").repeat(batch, 1, 1))
    out = ffi.forward(q, v, v, u, fr, com, substeps=1, tape=True, contacts=True)
    table = ffi.contact_table(out[4])
    counts = table["valid"].sum(1).tolist()
    print(name, "contacts", counts)
    if name == "single hull":
        assert counts[0] > 0
        return
    assert counts == [0, 1, 1, 1, 1, 1, 1, 0]
    elements = table["element"][1:7, 0]
    assert ((elements >= T.OBJ_E0) == (name == "slots")).all()
    direction = torch.tensor(R[:, 0], device="cuda", dtype=torch.float32)
    gv = torch.zeros_like(v)
    gv[:, :3] = direction
    grad = ffi.backward(out[-1], fr, com, torch.zeros_like(q), gv, ctrl=u, substeps=1)
    assert all(torch.isfinite(t).all() for t in out[:3] + grad[:3])
    loss = out[1][:, :3] @ direction
    for i, sign in ((1, 1), (4, -1)):
        dist = table["dist"][i, 0].item()
        normal = table["normal"][i, 0].cpu().numpy()
        point = table["pos"][i, 0].cpu().numpy()
        fd = ((loss[i + 1] - loss[i + 2]) / (2 * h)).item()
        adj = (grad[0][i, :3] @ direction).item()
        print(f"  wall {sign:+d} dist {dist:.7f}, normal {normal}, FD {fd:.6g}, adjoint {adj:.6g}")
        np.testing.assert_allclose(dist, -.005, atol=2e-5)
        np.testing.assert_allclose(normal, -sign * R[:, 0], atol=2e-4)
        np.testing.assert_allclose(point, p + sign * .2525 * R[:, 0], atol=2e-5)
        assert abs(fd) > 1e-3 and abs(adj / fd - 1) < .01


def main():
    p = np.array([.14, -.3, 1.2])
    R = trimesh.transformations.rotation_matrix(.47, [1., -2., 3.])[:3, :3]
    with tempfile.TemporaryDirectory() as tmp:
        solid, static, templates, slots = startup(Path(tmp), p, R)
    check_mujoco(static, p, R)
    model = init_engine(len(slots))
    contacts(model, "single hull", solid, np.zeros_like(slots), p, R)
    contacts(model, "static", static, np.zeros_like(slots), p, R)
    contacts(model, "slots", templates, slots, p, R)


if __name__ == "__main__":
    main()
