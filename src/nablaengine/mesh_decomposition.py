"""Optional startup-time CuACD decomposition. All returned points are in the input mesh frame."""
import hashlib
import json
import os
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import mujoco
import numpy as np

# CuACD 0.1 has one process-global CUDA pool, even across Context instances.
_context_lock = threading.Lock()


def mesh_arrays(vertices, faces):
    if isinstance(vertices, (str, os.PathLike)):
        if faces is not None:
            raise ValueError("Pass a mesh path without faces")
        try:
            import trimesh
        except ImportError as exc:
            raise ImportError("pip install trimesh") from exc
        mesh = trimesh.load(vertices, force="mesh")
        vertices, faces = mesh.vertices, mesh.faces
    elif faces is None and isinstance(vertices, (tuple, list)) and len(vertices) == 2:
        vertices, faces = vertices
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or not np.isfinite(v).all():
        raise ValueError("Expected at least four finite mesh vertices (N, 3)")
    if faces is None:
        return v, None
    f = np.asarray(faces)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v) or f.max() > np.iinfo(np.int32).max):
        raise ValueError("Expected triangle faces (M, 3) indexing the mesh vertices")
    return v, np.ascontiguousarray(f, dtype=np.int32)


def _cache_path(cache_dir, v, f, params):
    if cache_dir is None:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        cache_dir = Path(os.environ.get("DK_CACHE_DIR") or base / "nablaengine") / "cuacd"
    # Bump the schema if the normalization or search defaults change.
    key = [2, version("cuacd"), mujoco.__version__, v.shape, f.shape, params]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode())
    digest.update(v)
    digest.update(f)
    return Path(cache_dir).expanduser() / (digest.hexdigest() + ".npz")


def _bounded_hull(points, limit):
    # CuACD has no vertex budget. Let MuJoCo's maxhullvert select the
    # support points, then undo its asset frame before caching them.
    if len(points) > limit:
        from nablaengine.terrain import Terrain
        terrain = Terrain.from_hulls([points], maxhullvert=limit)
        row = terrain.meshes[0]
        points = terrain._vertices(0) @ row[3:12].reshape(3, 3).T + row[:3]
    if not 4 <= len(points) <= limit or not np.isfinite(points).all():
        raise ValueError(f"Invalid CuACD hull, expected 4..{limit} finite vertices")
    return points


def decompose_mesh(vertices, faces=None, *, threshold=0.05, preprocess="auto", resolution=64,
                   device=-1, pool_bytes=512 << 20, cache=True, cache_dir=None, **options):
    """Return a tuple of convex vertex clouds for Terrain.from_hulls, in source coordinates.

    Pass vertices and triangle indices together or separately, or a file path.
    Additional options go to cuacd.Context.lookahead_decompose. The CUDA pool
    exists only for the duration of a cache miss. Set cache=False to bypass disk.
    """
    from nablaengine.terrain import MESH_CAPACITY
    if not isinstance(pool_bytes, (int, np.integer)) or pool_bytes <= 0:
        raise ValueError("pool_bytes must be a positive byte count (0 would reserve 70% of free VRAM)")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if preprocess not in ("auto", "on", "off"):
        raise ValueError("preprocess must be 'auto', 'on' or 'off'")
    try:
        import cuacd
    except ImportError as exc:
        raise ImportError("pip install cuacd") from exc
    v, f = mesh_arrays(vertices, faces)
    if f is None:
        raise ValueError("CuACD needs triangle faces")
    params = dict(threshold=threshold, width=30, n_concave_edges=16, decompose_components=True, merge_hulls=True)
    params.update(options)
    params = {k: v.item() if isinstance(v, np.generic) else v for k, v in params.items()}
    if cache:
        path = _cache_path(cache_dir, v, f, [MESH_CAPACITY, preprocess, int(resolution), params])
        try:
            with np.load(path, allow_pickle=False) as z:
                hulls = tuple(z[f"h{i}"] for i in range(len(z.files)))
            if hulls and all(h.ndim == 2 and h.shape[1] == 3 and 4 <= len(h) <= MESH_CAPACITY
                             and np.isfinite(h).all() for h in hulls):
                return hulls
        except (FileNotFoundError, BadZipFile, EOFError, ValueError, KeyError, TypeError):
            pass

    # Center before the first float32 conversion, even for remeshing.
    offset = (v.min(0) + v.max(0)) / 2
    v = np.ascontiguousarray(v - offset, dtype=np.float32)
    if not np.isfinite(v).all() or not v.any():
        raise ValueError("Mesh has zero or invalid extent")
    with _context_lock, cuacd.Context(device=device, pool_bytes=int(pool_bytes)) as ctx:
        if preprocess == "on" or (preprocess == "auto" and ctx.check_mesh(v, f)["needs_remesh"]):
            v, f = ctx.preprocess(v, f, resolution=resolution)
            if not len(v) or not len(f):
                raise ValueError("CuACD remeshing returned an empty mesh")
            # Remeshing can turn a few triangles into tens of thousands.
            # Limit simultaneous plane cuts to keep scratch space bounded.
            params.setdefault("max_n_cutting", 1)
            params.setdefault("depth", 1)
        # Match the CLI's unit box, including any changes from remeshing.
        lo, hi = v.min(0), v.max(0)
        center, scale = (lo + hi) / 2, (hi - lo).max() / 2
        if not np.isfinite(scale) or not scale > 0:
            raise ValueError("Invalid mesh extent for CuACD decomposition")
        parts = ctx.lookahead_decompose((v - center) / scale, f, **params)
    if not parts:
        raise ValueError("CuACD returned no hulls")
    hulls = tuple(_bounded_hull(hv[np.unique(ht)].astype(np.float64) * scale + center + offset, MESH_CAPACITY)
                  for _, _, hv, ht in parts)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent startup processes must never read a partially written file.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                np.savez(tmp, **{f"h{i}": h for i, h in enumerate(hulls)})
                tmp.flush()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return hulls
