"""RTX scene integration checks. Optional --room points to a saved SuzhouHotel Terrain."""
import argparse

import mujoco as mj
import numpy as np
import torch

from nablaengine import engines, terrain as t, torch_ffi as ffi
from nablaengine.sensors import raycore
from nablaengine.sensors.cameras import DepthCamera
from nablaengine.sensors.torch_rays import BodyScene, SceneRays

K = 96


def gpu(x):
    return torch.as_tensor(np.asarray(x), device="cuda", dtype=torch.float32)


def init():
    model = mj.MjModel.from_xml_string("""
    <mujoco><option gravity="0 0 0"/><worldbody>
      <geom name="floor" type="plane" size="5 5 .1"/>
      <body><freejoint/><geom name="probe" type="sphere" size=".05" mass="1"/></body>
    </worldbody><contact><pair geom1="floor" geom2="probe" condim="3"/></contact></mujoco>""")
    engines.prefer_forest(model)
    cfg = t.TerrainConfig(geoms="body", mode="native", objects=K, maxcon=8, z_cull=True, terrain_bank=True)
    ffi.init(model=model, foot_pairs=[0], terrain=cfg, contact_forces=True, max_contacts=8, max_rows=96)


def reference(m, data, origin, rays, exclude=-1):
    out = []
    for p, v in zip(*rays, strict=True):
        gid = np.full(1, -1, np.int32)
        n = np.zeros(3)
        d = mj.mj_ray(m, data, origin + p, v.astype(float), None, True, exclude, gid, n)
        out.append([d, *n, gid[0]] if 0 <= d <= 10 else [-1, 0, 0, 0, -1])
    return np.array(out)


def compare(name, actual, ref, ids):
    dist, gid, normal = [x.cpu().numpy() for x in actual]
    assert np.isfinite(dist).all() and np.isfinite(normal).all()
    np.testing.assert_array_equal(gid, ids)
    err = np.max(np.abs(dist-ref[..., 0]))
    ne = np.max(np.linalg.norm(normal-ref[..., 1:4], axis=-1))
    print(name, dist.size, "hits", (gid >= 0).sum(), "range", err, "normal", ne)
    assert err < 5e-4 and ne < 3e-3


def camera(scene, origin, name):
    spec = mj.MjSpec()
    scene.add_to_spec(spec)
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    cam = DepthCamera("", (0, 0, 0), (0, 0, 0), width=48, height=31)
    off, dirs = cam.rays()
    rng = np.random.default_rng(711)
    random = rng.normal(size=(1024, 3))
    random /= np.linalg.norm(random, axis=-1, keepdims=True)
    rays = (np.vstack((off, np.zeros_like(random))).astype("f"), np.vstack((dirs, random)).astype("f"))
    ref = reference(model, data, np.array(origin), rays)[None]
    g = ref[..., 4].astype(int)
    ids = np.where(g < len(scene.boxes), g, raycore.ID_SHAPE + g)
    args = (gpu([origin]), gpu([np.eye(3)]), *map(gpu, rays))
    sensor = SceneRays(terrain=scene, cell=.25)
    result = sensor.cast(*args, normals=True)
    compare(name, result, ref, ids)
    # Independent camera intrinsics. Sharing world zero's pattern would
    # silently reverse every pixel in world one.
    pos, rot, off_t, dir_t = args
    both = sensor.cast(pos.repeat(2, 1), rot.repeat(2, 1, 1), off_t.repeat(2, 1, 1),
                       torch.stack([dir_t, dir_t.flip(0)]), normals=True)
    for paired, single in zip(both, result):
        torch.testing.assert_close(paired, torch.cat([single, single.flip(1)]), atol=0, rtol=0)
    depth = cam.depth(result[0].cpu().numpy()[:, :len(dirs)], dirs)
    np.testing.assert_allclose(depth, cam.depth(ref[:, :len(dirs), 0], dirs), atol=5e-4)
    rows = []
    for group, make, n in ((scene.boxes, t.box_object, 3), (scene.capsules, t.capsule_object, 2),
                           (scene.cylinders, t.cylinder_object, 2), (scene.spheres, t.sphere_object, 1),
                           (scene.ellipsoids, t.ellipsoid_object, 3)):
        for b in group:
            rows.append(make(b[:3], b[3:12], b[12:]) if n == 3 else make(b[:3], b[3:12], *b[12:12+n]))
    templates = t.Terrain()
    if len(scene.meshes):
        templates, mesh = scene.mesh_slots()
        rows.extend(mesh)
    slots = gpu([rows])
    obj = SceneRays(terrain=templates)
    ids = np.where(g < 0, -1, raycore.ID_OBJECT + g)
    compare(name+" slots", obj.cast(*args, objects=slots, normals=True), ref, ids)
    if ffi._STATE:
        ffi.set_terrain([templates], world_terrain_id=torch.zeros(1, device="cuda", dtype=torch.int32))
        r = ffi.raycast(*args, objects=slots)
        compare(name+" ffi", (r["distances"], r["geom_ids"], r["normals_w"]), ref, ids)
        np.testing.assert_allclose(r["hit_pos_w"].cpu(), origin + rays[1] * ref[..., :1].clip(min=0), atol=5e-4)


def moving():
    m = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
    <body pos="1 -.6 0"><joint axis="0 0 1"/><geom type="box" size=".04 .45 .5" pos="0 .45 0"/></body>
    <body pos="1 .6 0"><freejoint/><geom type="box" size=".2 .2 .2"/></body>
    <body pos=".4 0 0"><freejoint/><geom type="sphere" size=".1"/></body>
    </worldbody></mujoco>""")
    data = mj.MjData(m)
    scene = BodyScene(m, exclude_bodies=[3])
    cam = DepthCamera("", (0, 0, 0), (0, 0, 0), width=32, height=21)
    poses, refs = [], []
    for a in (-.4, 0., .48):
        data.qpos[0], data.qpos[3] = a, .6 + .3*a
        mj.mj_forward(m, data)
        poses.append((data.xpos.copy(), data.xquat.copy()))
        refs.append(reference(m, data, np.zeros(3), cam.rays(), 3))
    pos, rot = gpu(np.zeros((3, 3))), gpu([np.eye(3)]*3)
    ffi.set_terrain([t.Terrain()], world_terrain_id=torch.zeros(3, device="cuda", dtype=torch.int32))
    xp, xq = map(gpu, zip(*poses))
    r = ffi.raycast(pos, rot, *map(gpu, cam.rays()), scene=scene, xpos=xp, xquat=xq)
    ref = np.array(refs)
    g = ref[..., 4].astype(int)
    assert set(np.unique(g)) == {-1, 0, 1}
    compare("door + free box", (r["distances"], r["geom_ids"], r["normals_w"]), ref, np.where(g < 0, -1, (6 << 24)+g))


def physics(channel):
    eye = np.eye(3)
    box = t.Terrain(boxes=np.array([t.box_object([0, 0, .02], eye, [.5, .5, .05])]))
    cyl = t.Terrain(cylinders=np.array([np.r_[0, 0, .1, eye.ravel(), .45, .03, 0]]))
    hf = t.Terrain(hf_head=np.array([np.r_[0, 0, .25, eye.ravel(), .5, .5, .1, .1]]),
                   hf_int=np.array([[3, 3, 0, 0]]), hf_data=np.zeros(9))
    templates, rows = channel.mesh_slots()
    bank = [box, cyl, channel, hf, templates]
    ids = torch.arange(5, device="cuda", dtype=torch.int32).repeat_interleave(3)
    B = len(ids)
    p = gpu([[.03, -.23, z] for z in [.07, .13, .2, .25, .2]]).repeat_interleave(3, 0)
    slots = torch.zeros(B, K, 15, device="cuda")
    slots[:, 0] = gpu(t.sphere_object([4, 4, 4], eye, .1))
    slots[:, 71] = gpu(t.cylinder_object([2, 2, 2], eye, .1, .1))
    slots[-3:, -len(rows):] = gpu(rows)
    com = t.pack_com(torch.zeros_like(p), slots)
    v = torch.zeros(B, 6, device="cuda")
    u, fr = v[:, :0].contiguous(), torch.ones(B, device="cuda")
    q = gpu([[0, 0, 0, 1, 0, 0, 0]]*B)
    q[:, :3] = p
    q[:, 2] += .047 + gpu([0, .0001, -.0001]).repeat(5)
    rot = gpu([eye]*B)
    ray = (p+gpu([0, 0, 1]), rot, gpu([[0, 0, 0]]), gpu([[0, 0, -1]]))

    def step(check=False):
        out = ffi.forward(q, v, v, u, fr, com, substeps=1, tape=True, contacts=True)
        gv = v.clone()
        gv[:, 2] = 1.
        grad = ffi.backward(out[-1], fr, com, torch.zeros_like(q), gv, ctrl=u, substeps=1)
        if check:
            assert ffi.contact_table(out[4])["valid"].any(-1).all()
        return out[0], out[1], out[4], *grad[:3]

    ffi.set_terrain(bank, cell=.25, world_terrain_id=ids)
    hit = ffi.raycast(*ray, com=com)
    torch.testing.assert_close(hit["distances"], torch.ones_like(hit["distances"]), atol=1e-5, rtol=0)
    static = ffi.raycast(*ray)["distances"]
    assert (static[-3:] == -1).all()
    torch.testing.assert_close(static[:-3], hit["distances"][:-3])
    result = step(True)
    fd = (result[1][1::3, 2]-result[1][2::3, 2])/.0002
    rel = ((fd-result[3][::3, 2])/fd).abs()
    print("96 slots + mixed terrain FD errors", rel.tolist())
    assert rel.max() < .01
    for k, ter in enumerate(bank):
        ffi.set_terrain([ter], cell=.25, world_terrain_id=torch.zeros_like(ids))
        idx = ids == k
        for a, b in zip(step(), result, strict=True):
            assert torch.equal(a[idx], b[idx])


def occlusion(xml):
    from nablaengine.sensors import robot_mesh
    m = mj.MjModel.from_xml_path(xml)
    d = mj.MjData(m)
    torso = m.body("torso_link").id
    d.joint("left_shoulder_pitch_joint").qpos[0] = -1.38
    mj.mj_forward(m, d)
    meshes = robot_mesh.load(xml, m, group=1)
    cam = DepthCamera("", (0, 0, 0), (0, 0, 0), width=50, height=34)
    off, dirs = cam.rays()
    origin = d.xpos[torso]+[.06, 0, .32]
    a = .47
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    mask = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    ref = []
    for v in dirs @ R.T:
        gid = np.full(1, -1, np.int32)
        dist = mj.mj_ray(m, d, origin, v, mask, True, torso, gid)
        ref.append((dist, gid[0]))
    ref = np.array(ref)
    arm = [i for i in np.unique(ref[:, 1].astype(int)) if i >= 0 and "left_" in m.body(m.geom_bodyid[i]).name]
    print("robot meshes", len(meshes["mgeom"]), "left links", [m.body(m.geom_bodyid[i]).name for i in arm])
    assert arm
    poses = dict(xpos=gpu(d.xpos[None]), xquat=gpu(d.xquat[None]))
    args = (gpu([origin]), gpu([R]), gpu(off), gpu(dirs))
    robot = SceneRays(robot=meshes, nbody=m.nbody, exclude_body=torso)
    dist, idx = robot.cast(*args, **poses)
    ids = np.where(idx.cpu() < 0, -1, meshes["source_geom"][idx.clamp_min(0).cpu().numpy() & raycore.ID_MASK])
    np.testing.assert_array_equal(ids[0], ref[:, 1])
    err = np.abs(dist[0].cpu().numpy()-ref[:, 0])
    print("self-occlusion", len(err), (ids >= 0).sum(), "max/mean", err.max(), err.mean())
    assert err.max() < .0005
    front = SceneRays(robot=meshes, nbody=m.nbody, exclude_body=torso, cull_backfaces=True)
    facing = front.cast(*args, **poses)[0]
    pinhole = front.cast(args[0], args[1], None, args[3][None], **poses)[0]
    torch.testing.assert_close(facing, pinhole, rtol=0, atol=0)
    assert (facing - dist).abs().max() < .0005
    if ffi._STATE:
        ffi.set_terrain([t.Terrain()], world_terrain_id=torch.zeros(1, device="cuda", dtype=torch.int32))
        for obj in (None, gpu([[t.box_object(origin+[2, 0, 0], np.eye(3), [.1, 2, 2])]])):
            direct = robot.cast(*args, **poses, objects=obj)[0]
            result = ffi.raycast(*args, robot=robot, **poses, objects=obj)
            torch.testing.assert_close(result["distances"], direct)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--room")
    parser.add_argument("--robot")
    parser.add_argument("--sensors-only", action="store_true")
    args = parser.parse_args()
    if not args.sensors_only:
        init()
    from terrain_cuacd_check import channel
    hull = t.Terrain.from_mesh(*channel(), decompose="cuacd", threshold=.025)
    if not args.sensors_only:
        physics(hull)
        moving()
    model = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom type="sphere" size=".14" pos="1 -.62 0"/>
      <geom type="capsule" size=".08 .2" pos="1 -.31 0" euler="25 10 5"/>
      <geom type="cylinder" size=".12 .19" pos="1 0 0" euler="25 10 5"/>
      <geom type="ellipsoid" size=".1 .14 .19" pos="1 .39 0" euler="25 10 5"/>
      <geom type="box" size=".08 .1 .13" pos="1 .68 0"/>
    </worldbody></mujoco>""")
    camera(t.Terrain.from_model(model), [0, 0, 0], "primitives")
    camera(hull, [-1, 0, 0], "CuACD")
    if args.robot:
        occlusion(args.robot)
    if args.room:
        room = t.Terrain.load(args.room)
        assert len(room.meshes) == 129
        camera(room, [0, 0, 1.15], "room")


if __name__ == "__main__":
    main()
