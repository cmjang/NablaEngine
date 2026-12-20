"""PyTorch interface of the ray library (raycore): SceneRays holds the scene on one CUDA device (terrain, per-world
object capacity, robot meshes) and casts batched rays; cast(..., grad="first_order") makes the hit distance
differentiable (raygrad: w.r.t. the sensor pose, the robot's body poses and the object slots' poses)."""
import ctypes

import numpy as np

from nablaengine.sensors import raycore, raygrad


_EXTRA = dict(cap="capsules", cyl="cylinders", spheres="spheres", ellipsoids="ellipsoids", meshes="meshes")
_EXTRA.update({k: k for k in ("c_mvert", "c_mpnorm", "c_gmesh", "c_mvadr", "c_mpadr", "c_mpnum", "c_mpvadr", "c_mpvert")})
_BASE = dict(box="boxes", hfh="hf_head", hfd="hf_data", grid="grid", hfi="hf_int", cstart="cell_start", citems="cell_items")


class _Scene(ctypes.Structure):
    _fields_ = [("box", ctypes.c_void_p), ("hfh", ctypes.c_void_p), ("hfd", ctypes.c_void_p), ("grid", ctypes.c_void_p),
                ("cellz", ctypes.c_void_p),
                ("hfi", ctypes.c_void_p), ("cstart", ctypes.c_void_p), ("citems", ctypes.c_void_p),
                ("has_floor", ctypes.c_int), ("floor_z", ctypes.c_float), ("zmax", ctypes.c_float),
                ("nobj", ctypes.c_int),
                ("obj", ctypes.c_void_p), ("nmesh", ctypes.c_int), ("nbody", ctypes.c_int),
                ("exclude_body", ctypes.c_int), ("mgeom", ctypes.c_void_p), ("mroot", ctypes.c_void_p),
                ("nodeb", ctypes.c_void_p), ("nodei", ctypes.c_void_p), ("tri", ctypes.c_void_p),
                ("xpos", ctypes.c_void_p), ("xquat", ctypes.c_void_p), ("mpose", ctypes.c_void_p),
                *[(key, ctypes.c_void_p) for key in _EXTRA],
                ("bank", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("count", ctypes.c_int),
                ("mmask", ctypes.c_void_p)]


_LIB = {}


def cell_tops(terrain, pk):
    """The highest point of each broad-phase cell's elements (nx ny,): a box's top corner, a heightfield's top
    (pos z + size z); -inf for an empty cell."""
    tops = [b[2] + float(np.abs(np.asarray(b[3:12]).reshape(3, 3)[2]) @ np.asarray(b[12:15])) for b in terrain.boxes]
    tops += [h[2] + abs(h[11]) * h[14] + abs(h[9]) * h[12] + abs(h[10]) * h[13] for h in terrain.hf_head]
    if any(terrain.counts[2:]):
        tops.extend(terrain.z_intervals()[len(tops):, 1])
    tops = np.asarray(tops + [0.0], np.float64)
    nx, ny = int(pk["grid"][3]), int(pk["grid"][4])
    start, items = pk["cell_start"], pk["cell_items"]
    if start[0] < 0:
        # One shared top outside the cropped rectangle, followed by local
        # cell tops including the covering boxes. See cast_terrain.
        ng = -int(start[0])
        base = tops[items[:ng]].max() + 1e-4
        out = np.full(int(start[5]) * int(start[6]) + 1, base, np.float32)
        for c, (lo, hi) in enumerate(zip(start[7:-1], start[8:], strict=True), 1):
            if hi > lo:
                out[c] = max(base, tops[items[lo:hi]].max() + 1e-4)
        return out
    out = np.full(nx * ny, -1e30, np.float32)
    for c in range(nx * ny):
        if start[c + 1] > start[c]:
            out[c] = tops[items[start[c]:start[c + 1]]].max() + 1e-4
    return out


def _lib(arch, cull_backfaces=False):
    key = (arch, cull_backfaces)
    if key not in _LIB:
        lib = ctypes.cdll.LoadLibrary(str(raycore.build(arch, cull_backfaces=cull_backfaces)))
        vp = ctypes.c_void_p
        f = ctypes.c_float
        lib.dk_scene_rays.argtypes = [vp, vp, ctypes.c_int, ctypes.c_int, vp, vp, vp, vp, f, f, f, f, vp, vp, vp]
        lib.dk_scene_rays_pw.argtypes = [*lib.dk_scene_rays.argtypes, ctypes.c_int]
        assert lib.dk_scene_size() == ctypes.sizeof(_Scene), "Scene layout mismatch"
        lib.dk_rays_stats.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _LIB[key] = lib
    return _LIB[key]


class SceneRays:
    """scene = SceneRays(device, terrain=None, cell=1.0, floor_z=None, robot=None (robot_mesh.load's dict), nbody=0,
    exclude_body=-1); scene.cast(pos, rot, off, dir, max_distance, xpos, xquat, objects) -> dist (B, N), id (B, N) int32,
    normal (B, N, 3). objects: None or (B, K, 15) per-world Terrain object slots. grad="first_order": dist differentiable (autograd)
    w.r.t. pos, rot, off, dir, xpos, xquat, objects (raygrad; the forward outputs are the same as grad="none")."""

    def __init__(self, device="cuda", terrain=None, cell=1.0, floor_z=None, robot=None, nbody=0, exclude_body=-1,
                 *, cull_backfaces=False, _uploaded=None):
        import torch
        self.torch, self.device = torch, torch.device(device)
        cc = torch.cuda.get_device_capability(self.device)
        self.lib = _lib(f"sm_{cc[0]}{cc[1]}", cull_backfaces)
        def t(x, dt):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=self.device)
        self._keep = []
        s = _Scene()
        if _uploaded is not None:
            # Reuse the physics buffers. Only the DDA cell tops and descriptors are new.
            desc = []
            for scene, tensors in zip(_uploaded["scenes"], _uploaded["uploads"], strict=True):
                entry = _Scene()
                self._bind(entry, scene, scene.pack(_uploaded["cell"], compact=_uploaded.get("compact", False)), tensors)
                desc.append(bytes(entry))
            ids = _uploaded["ids"]
            if ids is None:
                s = entry
            else:
                bank = torch.tensor(list(b"".join(desc)), device=self.device, dtype=torch.uint8)
                s.bank, s.ids, s.count = bank.data_ptr(), ids.data_ptr(), len(desc)
                self._keep.extend([bank, ids])
        elif terrain is not None:
            from nablaengine.terrain import device_pack
            pk = device_pack(terrain, cell)
            keys = (_BASE | _EXTRA).values()
            arrs = {k: t(pk[k].reshape(-1) if pk[k].size else np.zeros(1), torch.int32 if pk[k].dtype == np.int32
                         else torch.float32) for k in keys}
            self._bind(s, terrain, pk, arrs)
        s.has_floor, s.floor_z = int(floor_z is not None), float(floor_z or 0.0)
        if robot is not None:
            r = {k: t(robot[k], torch.int32 if k in ("mroot", "nodei") else torch.float32)
                 for k in ("mgeom", "mroot", "nodeb", "nodei", "tri")}
            self._keep += list(r.values())
            s.nmesh = len(robot["mgeom"])
            s.mgeom, s.mroot, s.nodeb, s.nodei, s.tri = (r[k].data_ptr() for k in ("mgeom", "mroot", "nodeb", "nodei", "tri"))
        s.nbody, s.exclude_body = int(nbody), int(exclude_body)
        self.scene = s
        self.mbody = t(np.asarray(robot["mgeom"])[:, 0].astype(np.int32) if robot is not None
                       else np.zeros(1, np.int32), torch.int64)
        self.mbody32 = self.mbody.to(torch.int32)
        self.arch = f"sm_{cc[0]}{cc[1]}"

    def _bind(self, s, terrain, pk, arrs):
        ct = cell_tops(terrain, pk)
        tops = self.torch.as_tensor(ct, device=self.device)
        s.zmax, s.cellz = float(ct.max()), tops.data_ptr()
        self._keep.extend([tops, *arrs.values()])
        fields = _BASE | _EXTRA if any(terrain.counts[2:]) or terrain.mesh_data else _BASE
        for name, key in fields.items():
            setattr(s, name, arrs[key].data_ptr())

    def ray_vjp(self, coef, pos, rot, off, dirs, xpos, xquat, objects, dist, gid, nrm, spec=None,
                min_cos=raygrad.MIN_COS, light=(0.0, 0.0, 0.0)):
        """The fused backward (raygrad_cuda, as jax_rays.ray_vjp): cotangents (pos, rot, xpos, xquat, objects) of the
        per-ray coefficients coef (B, N, 1 | 4 | 5)."""
        torch = self.torch
        from nablaengine.sensors import raygrad_cuda
        lib = _vjp_lib(self.arch)
        B, N = dist.shape
        nb, K = xpos.shape[1], objects.shape[1]
        ptype, par = raygrad_cuda.params(spec, min_cos, light)
        A = raygrad_cuda.VjpArgs(B, N, nb, K, self.scene.nmesh, coef.shape[2], ptype, *[float(x) for x in par[:3]])
        A.acam[:], A.awld[:], A.light[:] = ([float(x) for x in par[i:i + 3]] for i in (3, 6, 9))
        def c(x):
            return x.detach().contiguous()
        ins = [c(pos), c(rot), c(off), c(dirs), c(xpos), c(xquat), c(objects), self.mbody32, c(dist), c(gid), c(nrm),
               c(coef)]
        out = torch.empty(B, 12 + 12 * (nb + K), device=self.device)
        st = torch.cuda.current_stream(self.device).cuda_stream
        rc = lib.dk_ray_vjp(st, ctypes.byref(A), *[x.data_ptr() if x.numel() else None for x in ins], out.data_ptr())
        if rc:
            raise RuntimeError(f"dk_ray_vjp failed ({rc})")
        bod = out[:, 12:12 + 12 * nb].reshape(B, nb, 12)
        with torch.enable_grad():
            q = xquat.detach().requires_grad_(True)
            cq, = torch.autograd.grad(raygrad.qmat(torch, q), q, bod[..., 3:].reshape(B, nb, 3, 3))
        co = torch.cat([out[:, 12 + 12 * nb:].reshape(B, K, 12), torch.zeros(B, K, 3, device=self.device)], -1)
        return out[:, :3], out[:, 3:12].reshape(B, 3, 3), bod[..., :3].contiguous(), cq, co

    def cast_image(self, spec, value_fn, sigma, pos, rot, off, dirs, max_distance=10.0, xpos=None, xquat=None,
                   objects=None, min_cos=raygrad.MIN_COS):
        """An image sensor's value with the smoothed gradient (as jax_rays.cast_image; the fused backward; no RGB):
        value_fn(dist, gid, nrm, pos, rot) -> (image (B, H, W), aux, m (B, H, W), None, normal); sigma None: the
        per-pixel value tangent alone. Returns (image, aux)."""
        torch = self.torch
        B = pos.shape[0]
        def f(x):
            return x.to(self.device, torch.float32)
        nb = max(self.scene.nbody, 1)
        xpos = f(xpos) if xpos is not None else torch.zeros(B, nb, 3, device=self.device)
        xquat = f(xquat) if xquat is not None else torch.zeros(B, nb, 4, device=self.device)
        objects = f(objects) if objects is not None else torch.zeros(B, 0, 15, device=self.device)
        img, aux = _image_function().apply(self, spec, value_fn, sigma, float(max_distance), float(min_cos), f(pos),
                                           f(rot).reshape(B, 3, 3), f(off), f(dirs), xpos, xquat, objects)
        return img, aux

    def _cone(self, dirs):
        key = (dirs.data_ptr(), tuple(dirs.shape))
        if getattr(self, "_cone_key", None) != key:
            cx = float(dirs[:, 0].min().clamp(-1, 1))
            self._cone_key, self._cone_val = key, (cx, float(np.sqrt(max(0.0, 1 - cx * cx))))
        return self._cone_val

    def cast(self, pos, rot, off, dirs, max_distance=10.0, xpos=None, xquat=None, objects=None, normals=False,
             grad="none", min_cos=raygrad.MIN_COS, impl="fused"):
        """Cast a shared (N,3) pattern, or per-world (B,N,3) patterns with grad="none"."""
        pinhole = off is None
        if pinhole:
            if grad != "none":
                raise ValueError("For differentiable rays pass explicit offsets")
            off = self.torch.zeros_like(dirs)
        per_world = off.ndim == 3
        if off.shape != dirs.shape or off.ndim not in (2, 3) or off.shape[-1] != 3:
            raise ValueError("Expected matching offsets and directions of shape (N,3) or (B,N,3)")
        if per_world and (off.shape[0] != pos.shape[0] or grad != "none"):
            raise ValueError("Per-world rays need the pose batch size and grad='none'")
        if grad == "first_order":
            torch = self.torch
            B = pos.shape[0]
            def f(x):
                return x.to(self.device, torch.float32)
            nb = max(self.scene.nbody, 1)
            xpos = f(xpos) if xpos is not None else torch.zeros(B, nb, 3, device=self.device)
            xquat = f(xquat) if xquat is not None else torch.zeros(B, nb, 4, device=self.device)
            objects = f(objects) if objects is not None else torch.zeros(B, 0, 15, device=self.device)
            dist, gid, nrm = _autograd_function().apply(self, impl, float(max_distance), float(min_cos), f(pos),
                                                   f(rot).reshape(B, 3, 3), f(off), f(dirs), xpos, xquat, objects)
            return (dist, gid, nrm) if normals else (dist, gid)
        if grad != "none":
            raise ValueError(f"grad {grad!r}: 'none' or 'first_order'")
        torch = self.torch
        B, N = pos.shape[0], off.shape[-2]
        def f(x):
            return x.to(self.device, torch.float32).contiguous()
        pos, rot, off, dirs = f(pos), f(rot).reshape(B, 9), f(off), f(dirs)
        s = _Scene.from_buffer_copy(self.scene)
        keep = []
        if self.scene.nmesh:
            assert xpos is not None and xquat is not None, "robot meshes need the body poses xpos, xquat"
            xpos, xquat = f(xpos), f(xquat)
            if xpos.shape != (B, s.nbody, 3) or xquat.shape != (B, s.nbody, 4):
                raise ValueError(f"Expected xpos and xquat for {s.nbody} bodies")
            mpose = torch.empty(B, self.scene.nmesh, 12, device=self.device)
            mmask = torch.empty(B, max(2, (s.nmesh+31)//32), dtype=torch.int32, device=self.device)
            keep += [xpos, xquat, mpose, mmask]
            s.xpos, s.xquat, s.mpose, s.mmask = xpos.data_ptr(), xquat.data_ptr(), mpose.data_ptr(), mmask.data_ptr()
        if objects is not None:
            objects = f(objects)
            if objects.ndim != 3 or objects.shape[0] != B or objects.shape[2] != 15:
                raise ValueError("objects must have shape (B, K, 15)")
            keep.append(objects)
            s.nobj, s.obj = objects.shape[1], objects.data_ptr()
        dist = torch.empty(B, N, device=self.device)
        gid = torch.empty(B, N, dtype=torch.int32, device=self.device)
        nrm = torch.empty(B, N, 3, device=self.device) if normals else None
        st = torch.cuda.current_stream(self.device).cuda_stream
        # No device-to-host reductions during graph capture. The enclosing
        # sphere and per-mesh ray test still apply without the frustum test.
        capture = per_world or (s.nmesh and torch.cuda.is_current_stream_capturing())
        cone = self._cone(dirs) if s.nmesh and not capture else (-1., 0.)
        radius = 0.
        if not pinhole and N and s.nmesh:
            radius = 1e10 if capture else float(off.norm(dim=1).max())
        rc = self.lib.dk_scene_rays_pw(st, ctypes.byref(s), B, N, pos.data_ptr(), rot.data_ptr(), off.data_ptr(),
                                    dirs.data_ptr(), float(max_distance), cone[0], cone[1],
                                    radius, dist.data_ptr(),
                                    gid.data_ptr(), nrm.data_ptr() if normals else None, int(per_world))
        if rc:
            raise RuntimeError(f"dk_scene_rays failed ({rc})")
        return (dist, gid, nrm) if normals else (dist, gid)


def _autograd_function():
    if "fn" in _LIB:
        return _LIB["fn"]
    import torch

    class CastFirstOrder(torch.autograd.Function):
        """SceneRays.cast with dist differentiable: forward = the kernel unchanged; backward = the transpose of
        raygrad.tangent_dist's derivative at the saved hits in closed form (raygrad.vjp_torch)."""

        @staticmethod
        def forward(ctx, scene, impl, maxd, min_cos, pos, rot, off, dirs, xpos, xquat, objects):
            nobj = objects if objects.shape[1] else None
            dist, gid, nrm = scene.cast(pos, rot, off, dirs, maxd, xpos, xquat, nobj, normals=True)
            ctx.scene, ctx.min_cos, ctx.impl = scene, min_cos, impl
            ctx.save_for_backward(pos, rot, off, dirs, xpos, xquat, objects, dist, gid, nrm)
            ctx.mark_non_differentiable(gid, nrm)
            return dist, gid, nrm

        @staticmethod
        def backward(ctx, gdist, _gid, _nrm):
            pos, rot, off, dirs, xpos, xquat, objects, dist, gid, nrm = ctx.saved_tensors
            ins = (pos, rot, off, dirs, xpos, xquat, objects)
            need = ctx.needs_input_grad[4:]
            if ctx.impl == "fused":
                cp, cr, cx, cq, co = ctx.scene.ray_vjp(gdist.contiguous()[..., None], *ins, dist, gid, nrm, None,
                                                       ctx.min_cos)
                out = [cp, cr, None, None, cx, cq, co]
                out = [o if n else None for o, n in zip(out, need)]
            else:
                out = raygrad.vjp_torch(gdist, *ins, dist, gid, nrm, ctx.scene.mbody, ctx.min_cos, need)
            return (None, None, None, None, *out)

    _LIB["fn"] = CastFirstOrder
    return CastFirstOrder



def _vjp_lib(arch):
    key = ("vjp", arch)
    if key not in _LIB:
        from nablaengine.sensors import raygrad_cuda
        lib = ctypes.cdll.LoadLibrary(str(raygrad_cuda.build(arch)))
        lib.dk_ray_vjp.argtypes = [ctypes.c_void_p, ctypes.POINTER(raygrad_cuda.VjpArgs)] + [ctypes.c_void_p] * 13
        assert lib.dk_ray_vjp_args_size() == ctypes.sizeof(raygrad_cuda.VjpArgs), "VjpArgs layout mismatch"
        _LIB[key] = lib
    return _LIB[key]


def _image_function():
    if "img" in _LIB:
        return _LIB["img"]
    import torch

    class CastImage(torch.autograd.Function):
        """SceneRays.cast_image: forward = the kernel and value_fn; backward = raygrad.image_transpose and the fused
        backward."""

        @staticmethod
        def forward(ctx, scene, spec, value_fn, sigma, maxd, min_cos, pos, rot, off, dirs, xpos, xquat, objects):
            nobj = objects if objects.shape[1] else None
            dist, gid, nrm = scene.cast(pos, rot, off, dirs, maxd, xpos, xquat, nobj, normals=True)
            img, aux, m, _, nf = value_fn(dist, gid, nrm, pos, rot)
            ctx.scene, ctx.spec, ctx.sigma, ctx.min_cos = scene, spec, sigma, min_cos
            ctx.save_for_backward(pos, rot, off, dirs, xpos, xquat, objects, dist, gid, nf, img, m.to(torch.float32))
            ctx.mark_non_differentiable(aux)
            return img, aux

        @staticmethod
        def backward(ctx, c, _aux):
            pos, rot, off, dirs, xpos, xquat, objects, dist, gid, nf, img, m = ctx.saved_tensors
            B, N = dist.shape
            sp = ctx.spec
            if ctx.sigma is None:
                cV, cc, cr = m * c, torch.zeros_like(m), torch.zeros_like(m)
            else:
                cV, cc, cr = raygrad.image_transpose(raygrad.Smoother(torch, sp.H, sp.W, ctx.sigma, like=c), img, m,
                                                     dist.reshape(m.shape), c)
            coef = torch.stack([torch.zeros_like(dist), cV.reshape(B, N), cc.reshape(B, N), cr.reshape(B, N)], -1)
            cp, crot, cx, cq, co = ctx.scene.ray_vjp(coef, pos, rot, off, dirs, xpos, xquat, objects, dist, gid, nf,
                                                     sp, ctx.min_cos)
            need = ctx.needs_input_grad[6:]
            out = [cp, crot, None, None, cx, cq, co]
            return (None,) * 6 + tuple(o if n else None for o, n in zip(out, need))

    _LIB["img"] = CastImage
    return CastImage


class BodyScene:
    """Precompute MJCF collision geoms for batched body poses (MuJoCo wxyz).

    Pass body IDs to exclude_bodies to hide the robot. By default only moving,
    collidable geoms are selected. geom_ids can explicitly select a subset.
    """
    def __init__(self, model, device="cuda", *, exclude_bodies=(), geom_ids=None):
        import mujoco
        import torch
        from nablaengine import terrain as t

        self.nbody = model.nbody
        G = mujoco.mjtGeom
        bodies = model.geom_bodyid
        excluded = set(exclude_bodies)
        if geom_ids is None:
            geom_ids = [g for g, b in enumerate(bodies) if model.body_weldid[b] and
                        (model.geom_contype[g] or model.geom_conaffinity[g])]
        ids = [g for g in geom_ids if bodies[g] not in excluded]
        if not ids:
            raise ValueError("No scene geometry selected")
        meshes, rows = [], []
        for g in ids:
            kind, size = model.geom_type[g], model.geom_size[g]
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, model.geom_quat[g])
            args = (model.geom_pos[g], R)
            if kind == G.mjGEOM_MESH:
                row = t.mesh_object(*args, len(meshes))
                meshes.append(g)
            elif kind == G.mjGEOM_BOX:
                row = t.box_object(*args, size)
            elif kind == G.mjGEOM_ELLIPSOID:
                row = t.ellipsoid_object(*args, size)
            elif kind == G.mjGEOM_SPHERE:
                row = t.sphere_object(*args, size[0])
            elif kind in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
                make = t.capsule_object if kind == G.mjGEOM_CAPSULE else t.cylinder_object
                row = make(*args, *size[:2])
            else:
                raise ValueError(f"Unsupported dynamic geom {g} of type {kind}")
            rows.append(row)
        self.rays = SceneRays(device, terrain=t.Terrain.mesh_templates(model, meshes))
        self.local = torch.as_tensor(np.stack(rows), device=device)
        self.body = torch.as_tensor(bodies[ids], device=device, dtype=torch.long)
        self.geom_ids = torch.tensor(ids, device=device, dtype=torch.int32)

    def slots(self, xpos, xquat):
        """Map (B, nbody, 3/4) to (B, K, 15), including compiled mesh frame offsets."""
        import torch
        if xpos is None or xquat is None or xpos.shape[1:] != (self.nbody, 3) or xquat.shape != (len(xpos), self.nbody, 4):
            raise ValueError(f"Expected xpos/xquat for {self.nbody} bodies")
        w, x, y, z = xquat.float().index_select(1, self.body).unbind(-1)
        R = torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                         2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                         2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).unflatten(-1, (3, 3))
        p = xpos.float().index_select(1, self.body) + (R * self.local[:, None, :3]).sum(-1)
        rot = (R.unsqueeze(-1) * self.local[:, 3:12].reshape(-1, 1, 3, 3)).sum(-2)
        return torch.cat((p, rot.flatten(-2), self.local[:, 12:].expand(len(p), -1, -1)), -1)
