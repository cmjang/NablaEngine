"""Terrain for the engine: shared static geometry and per-world kinematic slots."""
from dataclasses import dataclass, field, fields

import mujoco
import numpy as np

from nablaengine.g1_engine.mesh_tables import MESH_LAYOUT, mesh_tables
from nablaengine.mesh_decomposition import decompose_mesh, mesh_arrays

# Shared by both CUDA uploaders and the generated TerrainPtrs declaration.
TERRAIN_ABI = 6  # TerrainPtrs now includes c_mextrema (27 support seeds per mesh)
MESH_CAPACITY = 64  # per polygon / vertex fan, not the size of a hull
DEVICE_ORDER = ("boxes", "hf_head", "hf_int", "hf_data", "grid", "cell_start", "cell_items", "elem_cell",
                "capsules", "cylinders", "material", "spheres", "ellipsoids", "meshes",
                *(name for name, _, _ in MESH_LAYOUT))

BOX_WORDS = 15
HF_WORDS = 16
HF_INTS = 4
OBJ_WORDS = 15
OBJ_VEL_WORDS = 18
OBJ_MAT_WORDS = 7
TER_MAT_WORDS = 8
TER_MAT_MODES = {"none": 0, "max": 1, "override": 2}
TER_SAND_WORDS = 4
TER_MAT_SAND_WORDS = TER_MAT_WORDS + TER_SAND_WORDS
OBJ_E0 = 0xFF00
MAX_OBJECTS = (1 << 16) - OBJ_E0


def pack_com(com, objects, velocities=None, materials=None):
    """com (B, 3) and objects (B, K, OBJ_WORDS) -> the com input of a build with K object slots, (B, 3 + OBJ_WORDS K)
    (NumPy, JAX or torch arrays; the concatenation of the library's namespace). velocities (B, K, OBJ_VEL_WORDS), a
    build with TerrainConfig.object_velocity: each slot's motion words (TerrainConfig; slot_velocity), appended after
    all slots: (B, 3 + (OBJ_WORDS + OBJ_VEL_WORDS) K). materials (B, K, OBJ_MAT_WORDS), a build with
    TerrainConfig.object_material: each slot's contact material (slot_material), after the velocities."""
    B = com.shape[0]
    parts = ([com, objects.reshape(B, -1)] + ([] if velocities is None else [velocities.reshape(B, -1)])
             + ([] if materials is None else [materials.reshape(B, -1)]))
    if hasattr(com, "new_zeros"):
        import torch
        return torch.cat(parts, 1).contiguous()
    try:
        import jax.numpy as jnp
        if not isinstance(com, np.ndarray):
            return jnp.concatenate(parts, 1)
    except ImportError:
        pass
    return np.concatenate(parts, 1)


def slot_velocity(v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), s=(0.0, 0.0, 0.0), a=(0.0, 0.0, 0.0), al=(0.0, 0.0, 0.0),
                  sd=(0.0, 0.0, 0.0)):
    """One slot's motion words (OBJ_VEL_WORDS,) for pack_com (TerrainConfig.object_velocity; NumPy), at the start of
    the control step: v, w the slot's linear velocity at its position and angular velocity (world frame); s a surface
    velocity in the slot's frame (its tangential part at each contact; the pose stays); a, al the linear and angular
    acceleration (world frame); sd the rate of s. Within the control step the engine moves the slot and its velocities
    with them (MuJoCo's semi-implicit Euler: v_k = v + k h a, pos_k = pos + h sum_{j<=k} v_j), and the contacts take
    the slot's velocity and acceleration (a moving body's J v and J qacc in MuJoCo's contact rows)."""
    return np.concatenate([np.asarray(x, np.float32) for x in (v, w, s, a, al, sd)])


def slot_material(friction=1.0, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5)):
    """One slot's contact material (OBJ_MAT_WORDS,) for pack_com (TerrainConfig.object_material; NumPy): the sliding
    friction mu, solref (time constant, damping ratio; or MuJoCo's direct form, each entry <= 0: -stiffness,
    -damping) and solimp (dmin, dmax, width, midpoint; the power stays the terrain pairs' own) of every contact of the
    slot, in place of the robot geom's terrain-pair parameters (and of the friction input / foot_solref / foot_solimp
    for foot pairs). The defaults are MuJoCo's (geom friction 1, solref (0.02, 1), solimp (0.9, 0.95, 0.001, 0.5))."""
    sr, si = np.asarray(solref, np.float32).reshape(2), np.asarray(solimp, np.float32).reshape(-1)
    if si.size == 5:
        si = si[:4]
    if si.size != 4:
        raise ValueError("slot_material: solimp (dmin, dmax, width, midpoint)")
    return np.concatenate([np.asarray([friction], np.float32), sr, si])


def terrain_material(friction=1.0, mode="max", solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5), sand=None):
    """One terrain element's material (TER_MAT_WORDS,) for Terrain.material (TerrainConfig.terrain_material; NumPy);
    with sand (sand_fields(), or its arguments as a tuple (k, s_max, yield_force, rate)) the row of TER_MAT_SAND_WORDS
    with the sand fields after the material (TerrainConfig.terrain_sand).
    mode "max": the element's contacts take max(the robot side's friction, friction), as MuJoCo mixes two geoms'
    frictions (the robot side: the geom's floor pair's mu, or for a foot pair the per-world friction input); solref /
    solimp stay the pair's. mode "override": the contacts take friction, solref and solimp outright (the friction input
    and foot_solref / foot_solimp included), as MuJoCo does for a geom of higher priority. mode "none": the pair's
    parameters (the default of every element)."""
    if mode not in TER_MAT_MODES:
        raise ValueError(f"terrain_material: mode {mode!r}: one of {tuple(TER_MAT_MODES)}")
    sr, si = np.asarray(solref, np.float32).reshape(2), np.asarray(solimp, np.float32).reshape(-1)[:4]
    row = np.concatenate([np.asarray([friction], np.float32), sr, si, np.asarray([TER_MAT_MODES[mode]], np.float32)])
    if sand is None:
        return row
    sd = np.asarray(sand, np.float32).reshape(-1)
    if sd.size != TER_SAND_WORDS:
        raise ValueError("terrain_material: sand (k, s_max, yield_force, rate)")
    return np.concatenate([row, sand_fields(*sd)])


def sand_fields(k=1.0, s_max=0.0, yield_force=0.0, rate=0.0):
    """One element's sand fields (TER_SAND_WORDS,): k in [0, 1] (0 hard ground, 1 full sand: TerrainConfig.terrain_sand),
    s_max (m), the yield force F_y (body weights per foot) and the sinkage rate (m/s per body weight of normal force
    above the yield). The engine applies k (the foot_offset sinkage k s(x)); it returns s_max, F_y and the rate per foot
    (contact_table's foot_sand_params) without using them."""
    v = np.asarray([k, s_max, yield_force, rate], np.float64)
    if not 0.0 <= v[0] <= 1.0 or (v[1:] < 0).any() or not np.isfinite(v).all():
        raise ValueError(f"sand_fields: k in [0, 1], s_max / yield_force / rate >= 0 (got {v.tolist()})")
    return v.astype(np.float32)


# Slot size encoding (terrain_native.terrain_object_type). Keep every legacy
# box and the motion/material offsets unchanged. A negative last word tags
# shapes with <= 2 parameters. Ellipsoids need three, so negate radius y.
def _object(pos, rot, size):
    return np.concatenate([np.asarray(pos, np.float32).reshape(3), np.asarray(rot, np.float32).reshape(9),
                           np.asarray(size, np.float32).reshape(3)])


def box_object(pos, rot, half):
    """One slot from a position, a rotation matrix (3, 3) and half sizes (NumPy)."""
    return _object(pos, rot, half)


def _round_object(pos, rot, radius, half_length, kind):
    if not (np.isfinite(radius) and radius > 0 and np.isfinite(half_length) and half_length >= 0):
        raise ValueError("Expected finite positive radius and nonnegative half_length")
    return _object(pos, rot, (radius, half_length, -kind))


def sphere_object(pos, rot, radius):
    """Sphere slot. Rotation sets the local frame for surface motion."""
    return _round_object(pos, rot, radius, 0, 1)


def capsule_object(pos, rot, radius, half_length):
    """Capsule slot along local Z. half_length excludes the hemispheres."""
    return _round_object(pos, rot, radius, half_length, 2)


def cylinder_object(pos, rot, radius, half_length):
    """Cylinder slot along local Z."""
    return _round_object(pos, rot, radius, half_length, 5)


def ellipsoid_object(pos, rot, radii):
    """Ellipsoid slot with local X, Y and Z radii."""
    r = np.asarray(radii, np.float32).reshape(3)
    if not (np.isfinite(r).all() and (r > 0).all()):
        raise ValueError("Expected three finite positive radii")
    return _object(pos, rot, (r[0], -r[1], r[2]))


def _mesh_pose(pos, rot):
    p = np.asarray(pos, np.float64).reshape(3)
    R = np.eye(3) if rot is None else np.asarray(rot, np.float64).reshape(3, 3)
    if (not np.isfinite(p).all() or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or np.linalg.det(R) <= 0):
        raise ValueError("Expected a finite position and a proper rotation matrix")
    return p, R


def mesh_object(pos, rot, mesh_id):
    """Convex hull at the compiled geom pose, indexed in Terrain.mesh_data["c_gmesh"].

    Use Terrain.mesh_templates or reuse a static mesh by its index in Terrain.meshes.
    For decomposed bodies, supply one slot per hull at its own world pose.
    """
    if not isinstance(mesh_id, (int, np.integer)) or not 0 <= mesh_id < 2**24:
        raise ValueError("mesh_id must be a nonnegative integer below 2**24")
    return _object(pos, rot, (1, mesh_id, -6))


def absent_object():
    """An inactive slot, compatible with zero-filled legacy box arrays."""
    return np.zeros(OBJ_WORDS, np.float32)


@dataclass
class TerrainConfig:
    """Compile-time terrain options. geoms: "feet" (the robot geoms of the foot-floor pairs), "body" (every robot
    geom with a floor pair) or a list of robot geoms (names or geom ids; each needs a floor pair, whose parameters its
    terrain contacts take). The terrain broad phase handles one geom per lane of a warp: up to 32 geoms take one pass,
    more a second (the G1's "body" has 33: a list of at most 32 avoids the second pass); floor: keep the model's floor plane pairs too (a terrain usually has its own ground);
    cap_points: heightfield samples per capsule; mode: heightfield contacts, "analytic"
    (sample points against the triangle below) or "native" (MuJoCo's prisms, each measured
    exactly, at most 4 contacts per geom and heightfield: step.py, TERRAIN_HF_NATIVE); maxcon: contact capacity per
    world (None: the model's, step.maxcon); objects: per-world kinematic slots (OBJ_WORDS floats each: pos, rot row major,
    encoded size, see the *_object helpers, zero = absent) given with each step after the COM offset. The caller sets
    their poses and shapes per world at any step (no recompilation). They collide with the same
    robot geoms as the terrain (pack_com); object_velocity (forest engine): each slot also has motion words
    (OBJ_VEL_WORDS, pack_com's velocities, slot_velocity): v, w the slot's rigid velocity (world frame, v at its
    position), s a surface velocity in the slot's frame, a, al the rigid motion's accelerations, sd the rate of s.
    Within a control step the engine moves the slot with them (semi-implicit Euler per substep; the caller sets the
    next step's pose), and at a contact point p its surface moves with u = v + w x (p - pos) + the tangential part of
    R s and accelerates with a + al x (p - pos) + the tangential part of R sd: the contact rows act on the robot's
    motion relative to the slot's (a moving platform, a pusher: (v, w, a, al); a conveyor belt or an escalator: a
    fixed pose and s, sd). Off: the slots are at rest (the default; the build and com layout unchanged).
    terrain_material (forest engine): the static terrain's elements may carry a material (Terrain.material,
    terrain_material: friction mixed as MuJoCo's max, or friction / solref / solimp overriding, as a geom of higher
    priority); not differentiable (the terrain is static). Off: every element takes the pair's parameters (the default;
    the build unchanged).
    object_material (forest engine): each slot also has its contact material (OBJ_MAT_WORDS, pack_com's materials,
    slot_material: friction mu, solref, solimp) per world, used by every contact of the slot in place of the terrain
    pair's; the step's gradients include the words' cotangents. Off: the slots' contacts take the terrain pairs'
    parameters (the default; the build and com layout unchanged).
    terrain_sand (forest engine, with the foot_offset parameter): the elements' material rows
    carry sand fields (TER_MAT_SAND_WORDS: terrain_material(sand=...), sand_fields: k, s_max, F_y, rate; 8-word rows
    and elements without a row are hard ground, k = 0): a foot contact on element e takes the distance d + k_e s(x),
    s(x) the per-world foot_offset; contact_table splits foot_normal into the sand and hard parts and returns the feet's
    sand presence and sand parameters (docs/terrain.md). sand_other: (k, s_max, F_y, rate) of the foot contacts with
    anything other than a terrain element (the floor plane, the object slots): k = 1 (the default) keeps foot_offset's
    behaviour there. The material words (friction, solref, solimp, mode) act only with terrain_material as well (without
    it, as there, every mode must be "none"). k is piecewise per element (no blend at element edges; a ledge in the
    support of k s at a sand / hard boundary, physical). Off: the build unchanged."""
    geoms: object = "feet"
    floor: bool = False
    cap_points: int = 3
    mode: str = "analytic"
    maxcon: int = None
    objects: int = 0
    object_velocity: bool = False
    object_material: bool = False
    terrain_material: bool = False
    terrain_sand: bool = False
    sand_other: tuple = (1.0, 0.0, 0.0, 0.0)

    terrain_bank: bool = False
    # None lets Torch select vertical culling for new native full-body forest builds.
    z_cull: bool | None = None

    def __post_init__(self):
        if self.terrain_bank and self.terrain_sand:
            raise ValueError("terrain_bank requires terrain_sand=False (sand state uses shared element IDs)")
        if isinstance(self.geoms, str):
            if self.geoms not in ("feet", "body"):
                raise ValueError(f"TerrainConfig.geoms {self.geoms!r}: 'feet', 'body' or a list of geom names / ids")
        else:
            try:
                gs = list(self.geoms)
            except TypeError:
                raise ValueError(f"TerrainConfig.geoms {self.geoms!r}: 'feet', 'body' or a list of geom names / ids")
            if not gs or not all(isinstance(g, str) or (isinstance(g, (int, np.integer)) and not isinstance(g, bool))
                                 for g in gs):
                raise ValueError(f"TerrainConfig.geoms {self.geoms!r}: a non-empty list of geom names (str) or ids (int)")
            self.geoms = tuple(g if isinstance(g, str) else int(g) for g in gs)
        if not 0 <= int(self.objects) <= MAX_OBJECTS:
            raise ValueError(f"TerrainConfig.objects {self.objects}: 0 .. {MAX_OBJECTS}")
        if self.object_velocity and not int(self.objects):
            raise ValueError("TerrainConfig.object_velocity: needs object slots (objects > 0)")
        if self.object_material and not int(self.objects):
            raise ValueError("TerrainConfig.object_material: needs object slots (objects > 0)")
        if self.mode not in ("analytic", "native"):
            raise ValueError(f"TerrainConfig.mode {self.mode!r}: 'analytic' (sample points) or 'native' (prisms)")
        self.sand_other = tuple(float(x) for x in sand_fields(*self.sand_other))

    def key(self):
        k = dict(geoms=self.geoms if isinstance(self.geoms, str) else list(self.geoms), floor=self.floor, cap_points=self.cap_points, mode=self.mode,
                 maxcon=self.maxcon)
        if self.z_cull:
            k["z_cull"] = True
        if self.terrain_bank:
            k["terrain_bank"] = True
        if self.objects:
            k["objects"] = int(self.objects)
        if self.object_velocity:
            k["object_velocity"] = True
        if self.object_material:
            k["object_material"] = True
        if self.terrain_material:
            k["terrain_material"] = True
        if self.terrain_sand:
            k["terrain_sand"] = True
            k["sand_other"] = list(self.sand_other)
        return k

    def velocity_words(self):
        """Floats per world of the slots' velocities (object_velocity: OBJ_VEL_WORDS per slot), else 0."""
        return OBJ_VEL_WORDS * int(self.objects) if self.object_velocity else 0

    def material_words(self):
        """Floats per world of the slots' contact materials (object_material: OBJ_MAT_WORDS per slot), else 0."""
        return OBJ_MAT_WORDS * int(self.objects) if self.object_material else 0

    def com_words(self):
        """Floats per world of the com input: the COM offset (3), the object slots, their velocities and materials."""
        return 3 + (OBJ_WORDS + (OBJ_VEL_WORDS if self.object_velocity else 0)) * int(self.objects) + self.material_words()


@dataclass
class Terrain:
    """Static terrain data in world coordinates (float64 here, float32 on the device)."""
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, BOX_WORDS)))
    hf_head: np.ndarray = field(default_factory=lambda: np.zeros((0, HF_WORDS)))
    hf_int: np.ndarray = field(default_factory=lambda: np.zeros((0, HF_INTS), np.int64))
    hf_data: np.ndarray = field(default_factory=lambda: np.zeros(0))
    material: np.ndarray = None
    # Appended to preserve the original positional constructor. Each row is
    # position (3), row-major rotation (9), MuJoCo size (radius, half-length, 0).
    capsules: np.ndarray = field(default_factory=lambda: np.zeros((0, BOX_WORDS)))
    cylinders: np.ndarray = field(default_factory=lambda: np.zeros((0, BOX_WORDS)))

    spheres: np.ndarray = field(default_factory=lambda: np.zeros((0, BOX_WORDS)))
    ellipsoids: np.ndarray = field(default_factory=lambda: np.zeros((0, BOX_WORDS)))
    # Mesh rows are compiled poses and geom_size. mesh_data uses the engines'
    # MESH_LAYOUT: c_gmesh maps instances to shared assets, c_mvert is local,
    # c_mgraph contains hull adjacency, c_mp* are faces and incidence lists.
    meshes: np.ndarray = field(default_factory=lambda: np.zeros((0, BOX_WORDS)))
    mesh_data: dict = field(default_factory=dict)

    @property
    def counts(self):
        """Element counts in grid, material, and add_to_spec order."""
        return tuple(map(len, (self.boxes, self.hf_head, self.capsules, self.cylinders,
                               self.spheres, self.ellipsoids, self.meshes)))

    @staticmethod
    def from_mesh(vertices, faces=None, *, decompose=None, pos=(0, 0, 0), rot=None, **options):
        """Compile a point cloud, triangle mesh or file as static convex terrain.

        The default is a single convex hull. With decompose="cuacd", options
        go to decompose_mesh. pos and rot place the source frame in the world.
        """
        if decompose == "cuacd":
            hulls = decompose_mesh(vertices, faces, **options)
        elif decompose is None and not options:
            hulls = [mesh_arrays(vertices, faces)[0]]
        else:
            raise ValueError('Use decompose="cuacd" for decomposition options, or omit both')
        return Terrain.from_hulls(hulls, pos=pos, rot=rot)

    @staticmethod
    def from_hulls(hulls, *, pos=(0, 0, 0), rot=None, maxhullvert=None):
        """Compile convex vertex clouds in a common source frame via MuJoCo."""
        p, R = _mesh_pose(pos, rot)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        spec = mujoco.MjSpec()
        for i, points in enumerate(hulls):
            v, _ = mesh_arrays(points, None)
            # Keep local coordinates small before conversion to MuJoCo floats.
            center = (v.min(0) + v.max(0)) / 2
            name = f"hull{i}"
            mesh = spec.add_mesh(name=name, uservert=(v - center).ravel().tolist())
            if maxhullvert is not None:
                mesh.maxhullvert = maxhullvert
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                                    pos=(p + R @ center).tolist(), quat=quat.tolist())
        return Terrain.from_model(spec.compile())

    def mesh_slots(self, pos=(0, 0, 0), rot=None):
        """Return template-only terrain and (K, 15) slots for this terrain's meshes.

        Apply the given rigid transform to each compiled pose, including
        MuJoCo's per-hull centering and principal-axis rotation.
        """
        if not 0 < len(self.meshes) <= MAX_OBJECTS:
            raise ValueError(f"mesh_slots needs 1..{MAX_OBJECTS} mesh instances")
        p, R = _mesh_pose(pos, rot)
        slots = [mesh_object(p + R @ row[:3], R @ row[3:12].reshape(3, 3), i)
                 for i, row in enumerate(self.meshes)]
        return Terrain(mesh_data=self.mesh_data), np.stack(slots)

    @staticmethod
    def mesh_fields(m, d, geoms):
        """Terrain constructor arguments for selected compiled convex mesh instances."""
        if not len(geoms):
            return {}
        return dict(meshes=np.column_stack((d.geom_xpos[geoms], d.geom_xmat[geoms], m.geom_size[geoms])),
                    mesh_data=Terrain.mesh_templates(m, geoms).mesh_data)

    @staticmethod
    def mesh_templates(m, geoms):
        """Build a template-only terrain from compiled mesh geom IDs, in mesh_id order.

        Mesh vertices are in MuJoCo's compiled local frame. Use geom_xpos and
        geom_xmat for the corresponding world pose, including asset centering.
        No instances enter the static grid. Repeated assets share hull data.
        """
        geoms = np.asarray(geoms).reshape(-1)
        if not len(geoms):
            return Terrain()
        if (geoms.dtype.kind not in "iu" or np.any(geoms < 0) or np.any(geoms >= m.ngeom)
                or np.any(m.geom_type[geoms] != mujoco.mjtGeom.mjGEOM_MESH)):
            raise ValueError("mesh_templates expects mesh geom IDs")
        tables = mesh_tables(m, geoms)
        arrays = {key: np.asarray(tables["arrays"][key], np.int32 if kind == "i" else np.float32)
                  for key, kind, _ in MESH_LAYOUT}
        if np.any(arrays["c_mpnum"] <= 0):
            raise ValueError("Terrain meshes need compiled convex hull polygons")
        return Terrain(mesh_data=arrays)

    def _vertices(self, asset):
        t = self.mesh_data
        va, vn = t["c_mvadr"][asset], t["c_mvnum"][asset]
        verts = t["c_mvert"].reshape(-1, 3)[va:va + vn]
        ga = t["c_mgadr"][asset]
        if ga < 0 or vn < 10:
            return verts
        # MuJoCo can limit a hull to a subset of the source vertices.
        graph = t["c_mgraph"][ga:]
        n = graph[0]
        return verts[graph[2+n:2+2*n]]

    @staticmethod
    def from_model(m, d=None):
        """The finite static geoms of MjModel m: those of the world body and of bodies welded to it (mjlab's
        "terrain" body; poses from mj_kinematics on d, or a fresh MjData)."""
        if d is None:
            d = mujoco.MjData(m)
            mujoco.mj_kinematics(m, d)
        boxes, head, ints, data = [], [], [], []
        capsules, cylinders, spheres, ellipsoids, meshes = [], [], [], [], []
        adr = 0
        for g in range(m.ngeom):
            if m.body_weldid[m.geom_bodyid[g]] != 0:
                continue
            t = int(m.geom_type[g])
            pos, rot = d.geom_xpos[g].copy(), d.geom_xmat[g].copy()
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                boxes.append(np.concatenate([pos, rot, m.geom_size[g]]))
            elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                rows = capsules if t == mujoco.mjtGeom.mjGEOM_CAPSULE else cylinders
                rows.append(np.concatenate([pos, rot, m.geom_size[g]]))
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                spheres.append(np.r_[pos, rot, m.geom_size[g, 0], 0., 0.])
            elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                ellipsoids.append(np.r_[pos, rot, m.geom_size[g]])
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                meshes.append(g)
            elif t == mujoco.mjtGeom.mjGEOM_HFIELD:
                h = int(m.geom_dataid[g])
                nrow, ncol = int(m.hfield_nrow[h]), int(m.hfield_ncol[h])
                a = int(m.hfield_adr[h])
                head.append(np.concatenate([pos, rot, m.hfield_size[h]]))
                ints.append([nrow, ncol, adr, 0])
                data.append(m.hfield_data[a:a + nrow * ncol])
                adr += nrow * ncol
        t = Terrain(capsules=np.asarray(capsules, np.float64).reshape(-1, BOX_WORDS),
                    cylinders=np.asarray(cylinders, np.float64).reshape(-1, BOX_WORDS),
                    spheres=np.asarray(spheres, np.float64).reshape(-1, BOX_WORDS),
                    ellipsoids=np.asarray(ellipsoids, np.float64).reshape(-1, BOX_WORDS),
                    **Terrain.mesh_fields(m, d, meshes))
        if boxes:
            t.boxes = np.asarray(boxes, np.float64)
        if head:
            t.hf_head, t.hf_int = np.asarray(head, np.float64), np.asarray(ints, np.int64)
            t.hf_data = np.concatenate(data).astype(np.float64)
        return t

    def save(self, path):
        """Write the terrain to an .npz file (load() reads it back)."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self)
                  if f.name != "mesh_data" and getattr(self, f.name) is not None}
        np.savez(path, **arrays, **self.mesh_data)

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as z:
            arrays = {f.name: z[f.name] for f in fields(Terrain) if f.name != "mesh_data" and f.name in z}
            return Terrain(**arrays, mesh_data={key: z[key] for key, _, _ in MESH_LAYOUT if key in z})

    def add_to_spec(self, spec, prefix="ter"):
        """Add the terrain to an MjSpec's world body as native primitive and hfield geoms (the reverse of from_model, e.g. for a
        MuJoCo / MuJoCo Warp reference scene); returns the geom names."""
        import mujoco
        names = []
        wb = spec.worldbody
        for i, b in enumerate(self.boxes):
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(b[3:12], np.float64))
            n = f"{prefix}_box{i}"
            wb.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_BOX, size=b[12:15].tolist(), pos=b[:3].tolist(), quat=q.tolist())
            names.append(n)
        for j, (h, hi) in enumerate(zip(self.hf_head, self.hf_int)):
            nrow, ncol, adr = int(hi[0]), int(hi[1]), int(hi[2])
            n = f"{prefix}_hf{j}"
            spec.add_hfield(name=n, size=h[12:16].tolist(), nrow=nrow, ncol=ncol,
                            userdata=self.hf_data[adr:adr + nrow * ncol].tolist())
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(h[3:12], np.float64))
            wb.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=n, pos=h[:3].tolist(), quat=q.tolist())
            names.append(n)
        for kind, rows, geom_type in (
            ("capsule", self.capsules, mujoco.mjtGeom.mjGEOM_CAPSULE),
            ("cylinder", self.cylinders, mujoco.mjtGeom.mjGEOM_CYLINDER),
            ("sphere", self.spheres, mujoco.mjtGeom.mjGEOM_SPHERE),
            ("ellipsoid", self.ellipsoids, mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        ):
            for i, b in enumerate(rows):
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, np.asarray(b[3:12], np.float64))
                n = f"{prefix}_{kind}{i}"
                wb.add_geom(name=n, type=geom_type, size=b[12:15].tolist(),
                            pos=b[:3].tolist(), quat=q.tolist())
                names.append(n)
        assets = {}
        for i, b in enumerate(self.meshes):
            asset = self.mesh_data["c_gmesh"][i]
            if asset not in assets:
                assets[asset] = f"{prefix}_hull{asset}"
                spec.add_mesh(name=assets[asset], uservert=self._vertices(asset).ravel().tolist())
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(b[3:12], np.float64))
            n = f"{prefix}_mesh{i}"
            wb.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=assets[asset],
                        pos=b[:3].tolist(), quat=q.tolist())
            names.append(n)
        return names

    def _material_rows(self):
        n = sum(self.counts)
        if self.material is None:
            return None
        a = np.asarray(self.material, np.float32)
        if a.ndim != 2 or a.shape[1] not in (TER_MAT_WORDS, TER_MAT_SAND_WORDS):
            raise ValueError(f"Terrain.material: rows of {TER_MAT_WORDS} words (terrain_material) or "
                             f"{TER_MAT_SAND_WORDS} (with the sand fields), got shape {a.shape}")
        if len(a) != n:
            raise ValueError(f"Terrain.material: {len(a)} rows for {n} elements (boxes, heightfields, capsules, cylinders, spheres, ellipsoids, meshes)")
        if a.shape[1] == TER_MAT_WORDS:
            a = np.concatenate([a, np.zeros((n, TER_SAND_WORDS), np.float32)], 1)
        return a

    def material_array(self):
        """(n elements, TER_MAT_WORDS) float32: Terrain.material's material words, mode 0 (none) where it is None."""
        n = sum(self.counts)
        a = self._material_rows()
        if a is None:
            return np.zeros((n, TER_MAT_WORDS), np.float32)
        a = np.ascontiguousarray(a[:, :TER_MAT_WORDS])
        if not np.isin(a[:, 7], (0, 1, 2)).all():
            raise ValueError("Terrain.material: mode words 0, 1 or 2 (terrain_material)")
        return a

    def sand_array(self):
        """(n elements, TER_SAND_WORDS) float32: the elements' sand fields (k, s_max, F_y, rate); 0 (hard ground) for
        8-word rows or material None."""
        n = sum(self.counts)
        a = self._material_rows()
        if a is None:
            return np.zeros((n, TER_SAND_WORDS), np.float32)
        sd = np.ascontiguousarray(a[:, TER_MAT_WORDS:])
        if not (np.isfinite(sd).all() and (sd[:, 0] >= 0).all() and (sd[:, 0] <= 1).all() and (sd[:, 1:] >= 0).all()):
            raise ValueError("Terrain.material: sand fields k in [0, 1], s_max / yield / rate >= 0 (sand_fields)")
        return sd

    def material_upload(self, cfg=None):
        """The device's element words for a build's TerrainConfig (or its key() dict): (n, 8) material words; with
        terrain_sand (n, 12) the material and sand fields."""
        get = (cfg.get if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))) if cfg is not None else \
            (lambda k, d=None: d)
        mat = self.material_array()
        if not get("terrain_sand", False):
            return mat
        return np.ascontiguousarray(np.concatenate([mat, self.sand_array()], 1).astype(np.float32))

    def element_aabbs(self):
        """(n, 4) xmin, ymin, xmax, ymax of the elements: boxes, heightfields, capsules, cylinders, spheres, ellipsoids, meshes."""
        out = []
        for b in self.boxes:
            R, hs = b[3:12].reshape(3, 3), b[12:15]
            ext = np.abs(R) @ hs
            out.append([b[0] - ext[0], b[1] - ext[1], b[0] + ext[0], b[1] + ext[1]])
        for h in self.hf_head:
            R, sz = h[3:12].reshape(3, 3), h[12:16]
            ext = np.abs(R[:2, :2]) @ sz[:2]
            out.append([h[0] - ext[0], h[1] - ext[1], h[0] + ext[0], h[1] + ext[1]])
        for rows, capsule in ((self.capsules, True), (self.cylinders, False)):
            for b in rows:
                axis = b[3:12].reshape(3, 3)[:, 2]
                radius, half = b[12:14]
                ext = half * np.abs(axis)
                ext += radius if capsule else radius * np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
                out.append([b[0] - ext[0], b[1] - ext[1], b[0] + ext[0], b[1] + ext[1]])
        for rows, sphere in ((self.spheres, True), (self.ellipsoids, False)):
            for b in rows:
                radii = b[12] if sphere else b[12:15]
                ext = np.linalg.norm(b[3:12].reshape(3, 3)[:2] * radii, axis=1)
                out.append(np.r_[b[:2] - ext, b[:2] + ext])
        for i, b in enumerate(self.meshes):
            v = self._vertices(self.mesh_data["c_gmesh"][i])
            xy = b[:2] + v @ b[3:12].reshape(3, 3)[:2].T
            out.append(np.r_[xy.min(0), xy.max(0)])
        return np.asarray(out, np.float64).reshape(-1, 4)

    def z_intervals(self):
        """Conservative world Z bounds in element order, including asymmetric compiled hulls."""
        out = []
        for rows in (self.boxes, self.hf_head, self.capsules, self.cylinders, self.spheres, self.ellipsoids):
            for b in rows:
                axis = b[9:12]
                if rows is self.hf_head:
                    # Analytic heightfields can remain active below their base.
                    out.append((-np.inf, b[2] + np.abs(axis) @ np.r_[b[12:14], max(b[14:16])]))
                    continue
                if rows is self.capsules or rows is self.cylinders:
                    dz = abs(axis[2]) * b[13] + b[12] * (1 if rows is self.capsules else np.linalg.norm(axis[:2]))
                elif rows is self.spheres:
                    dz = b[12]
                elif rows is self.ellipsoids:
                    dz = np.linalg.norm(axis * b[12:15])
                else:
                    dz = np.abs(axis) @ b[12:15]
                out.append((b[2] - dz, b[2] + dz))
        for i, b in enumerate(self.meshes):
            z = self._vertices(self.mesh_data["c_gmesh"][i]) @ b[9:12] + b[2]
            out.append((z.min(), z.max()))
        z = np.asarray(out, np.float64).reshape(-1, 2)
        return (z + (1 + np.abs(z)) * [-1e-5, 1e-5]).astype(np.float32)

    def pack(self, cell=1.0, *, compact=False):
        """Float32 poses, integer tables and XY grid in counts order.
        Preserve the six- or nine-word grid for scenes using the original types.
        compact=True allows a shared list for covering boxes. Negative
        cell_start[0] denotes [-count, max_col, max_row, x, y, w, h, *offsets].
        The first count cell_items are global. Remaining offsets index the
        cropped rectangle in the original grid coordinates (TerrainCell).
        """
        if not np.isfinite(cell) or cell <= 0:
            raise ValueError("Terrain.pack: cell must be finite and positive")
        if len(self.meshes) > len(self.mesh_data.get("c_gmesh", ())):
            raise ValueError("Terrain.meshes must have one c_gmesh index per instance")
        for key in ("c_mpvnum", "c_mpmnum"):
            if max(self.mesh_data.get(key, ()), default=0) > MESH_CAPACITY:
                raise ValueError(f"Terrain mesh polygon or vertex degree exceeds {MESH_CAPACITY}")
        aabb = self.element_aabbs()
        nbox = len(self.boxes)
        if len(aabb) >= OBJ_E0:
            raise ValueError(f"{len(aabb)} terrain elements: at most {OBJ_E0 - 1} (the tape's 16-bit element index, "
                             "the per-world objects above)")
        if len(aabb):
            x0, y0 = aabb[:, 0].min() - 1e-3, aabb[:, 1].min() - 1e-3
            nx = max(1, int(np.ceil((aabb[:, 2].max() - x0) / cell)) + 1)
            ny = max(1, int(np.ceil((aabb[:, 3].max() - y0) / cell)) + 1)
        else:
            x0 = y0 = 0.0
            nx = ny = 1
        # Keep the original grid origin, cell rounding and all element ids.
        # A slab spanning the occupied grid need only be listed once. Keep
        # the extra padding row/column empty, even for boundary queries.
        lo = ((aabb[:, :2] - [x0, y0]) / cell).astype(np.int32)
        hi = np.minimum(((aabb[:, 2:] - [x0, y0]) / cell).astype(np.int32), [nx - 1, ny - 1])
        large = np.zeros(len(aabb), bool)
        x, y, w, h = 0, 0, nx, ny
        if compact and nbox and nx * ny >= 4096:
            last = hi.max(axis=0)
            large[:nbox] = (lo[:nbox] == 0).all(1) & (hi[:nbox] == last).all(1)
        ng = int(large.sum())
        if ng:
            if ng < len(aabb):
                x, y = map(int, lo[~large].min(axis=0))
                w, h = map(int, hi[~large].max(axis=0) - [x, y] + 1)
            else:
                w = h = 0
        lists = [[] for _ in range(w * h)]
        for e in np.flatnonzero(~large).tolist():
            c0, r0 = lo[e]
            c1, r1 = hi[e]
            for r in range(r0 - y, r1 - y + 1):
                for c in range(c0 - x, c1 - x + 1):
                    lists[r * w + c].append(e)
        start = np.empty(w * h + 1, np.int32)
        start[0] = ng
        start[1:] = ng + np.cumsum([len(row) for row in lists])
        items = np.asarray((np.flatnonzero(large).tolist() + [e for row in lists for e in row]) or [0], np.int32)
        if ng:
            start = np.concatenate((np.array([-ng, *last, x, y, w, h], np.int32), start))
        tables = {key: np.asarray(self.mesh_data.get(key, ()), np.int32 if kind == "i" else np.float32)
                  for key, kind, _ in MESH_LAYOUT}
        return dict(**tables,
                    spheres=np.asarray(self.spheres, np.float32).reshape(-1, BOX_WORDS),
                    ellipsoids=np.asarray(self.ellipsoids, np.float32).reshape(-1, BOX_WORDS),
                    meshes=np.asarray(self.meshes, np.float32).reshape(-1, BOX_WORDS),
                    boxes=np.asarray(self.boxes, np.float32).reshape(-1, BOX_WORDS),
                    capsules=np.asarray(self.capsules, np.float32).reshape(-1, BOX_WORDS),
                    cylinders=np.asarray(self.cylinders, np.float32).reshape(-1, BOX_WORDS),
                    hf_head=np.asarray(self.hf_head, np.float32).reshape(-1, HF_WORDS),
                    hf_int=np.asarray(self.hf_int, np.int32).reshape(-1, HF_INTS),
                    hf_data=np.asarray(self.hf_data, np.float32).reshape(-1),
                    grid=np.asarray([x0, y0, 1.0 / cell, nx, ny, nbox] +
                                    (list(self.counts[1:]) if any(self.counts[4:]) else list(self.counts[1:4])
                                     if len(self.capsules) or len(self.cylinders) else []), np.float32),
                    cell_start=start, cell_items=items, elem_cell=lo,
                    material=self.material_array(), sand=self.sand_array())


def _geom_ids(m, geoms):
    out = []
    for g in geoms:
        if isinstance(g, str):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gid < 0:
                raise ValueError(f"TerrainConfig.geoms: no geom named {g!r} in the model")
        else:
            gid = int(g)
            if not 0 <= gid < m.ngeom:
                raise ValueError(f"TerrainConfig.geoms: geom id {gid} out of range (the model has {m.ngeom} geoms)")
        out.append(gid)
    return out


def robot_terrain_geoms(m, foot_pairs, which):
    """[(robot geom, its floor pair index, foot flag)] of the geoms that collide with the terrain: which = "feet" (the
    foot-floor pairs' robot geoms), "body" (every robot geom with a floor pair) or a list of geom names / ids (each
    with a floor pair), in floor-pair order."""
    foot = set(int(p) for p in foot_pairs)
    sel = None
    if not isinstance(which, str):
        sel = set(_geom_ids(m, which))
    elif which not in ("feet", "body"):
        raise ValueError(f"terrain geoms {which!r}: 'feet', 'body' or a list of geom names / ids")
    out = []
    for p in range(m.npair):
        g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        t1, t2 = int(m.geom_type[g1]), int(m.geom_type[g2])
        if mujoco.mjtGeom.mjGEOM_PLANE not in (t1, t2):
            continue
        g = g2 if t1 == mujoco.mjtGeom.mjGEOM_PLANE else g1
        if (sel is None and which == "feet" and p not in foot) or (sel is not None and g not in sel):
            continue
        if int(m.geom_type[g]) not in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                       mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError(f"terrain contacts of robot geom {m.geom(g).name or g} "
                             f"({mujoco.mjtGeom(int(m.geom_type[g])).name}): only spheres, capsules and boxes collide "
                             "with the terrain (TerrainConfig.geoms='feet' when only the feet are)")
        out.append((g, p, int(p in foot)))
    if sel is not None:
        missing = sel - {g for g, _, _ in out}
        if missing:
            raise ValueError("TerrainConfig.geoms: " + ", ".join(repr(m.geom(g).name or g) for g in sorted(missing))
                             + " without a floor pair (a terrain geom takes its floor pair's contact parameters)")
    return out


def device_pack(terrain, cell=1.0, *, z_cull=False, compact=False):
    """Device ABI: grid header, mesh template count and bounds, and rows with cached wxyz quaternions.

    The public pack/serialization format remains compatible with legacy terrain.
    """
    packed = terrain.pack(cell, compact=compact)
    # Mesh IDs address c_gmesh, including templates without a static instance.
    # Bound around the compiled local origin, even for asymmetric hulls.
    # Use the same support set as CCD (including MuJoCo's reduced hulls).
    # geom_size alone loses the offset of an asymmetric local AABB.
    vertices = [terrain._vertices(i) for i in range(len(packed["c_mvadr"]))]
    # A saved point cloud may predate the support table. Reconstruct it in
    # hull graph order, including for template-only kinematic mesh slots.
    seeds = packed["c_mextrema"]
    if vertices and not seeds.size:
        dirs = np.indices((3, 3, 3)).reshape(3, -1) - 1
        seeds = packed["c_mextrema"] = np.concatenate([(v @ dirs).argmax(0) for v in vertices]).astype(np.int32)
    if seeds.size != 27 * len(vertices) or any(
            np.any((row < 0) | (row >= len(v))) for row, v in zip(seeds.reshape(-1, 27), vertices, strict=True)):
        raise ValueError("Invalid terrain mesh support seeds")
    radii = np.asarray([np.linalg.norm(v, axis=1).max() for v in vertices])
    bounds = np.asarray([np.concatenate((v.min(0), v.max(0))) for v in vertices])
    ids = packed["c_gmesh"]
    if len(ids) > 2**24 or np.any(ids < 0) or np.any(ids >= len(radii)):
        raise ValueError("Invalid terrain mesh template indices")
    # Static instances and slots index the same radii and six-word local bounds.
    packed["grid"] = np.r_[packed["grid"][:6], terrain.counts[1:], len(ids),
                           radii[ids], bounds[ids].ravel()].astype(np.float32)
    for name in ("capsules", "cylinders", "spheres", "ellipsoids", "meshes"):
        rows = packed[name]
        if name == "spheres":
            rows = rows.copy()
            rows[:, 13:15] = 0
        if name == "ellipsoids" and np.any(rows[:, 12:15] <= 0):
            raise ValueError("Terrain.ellipsoids: all three radii must be positive")
        if not np.isfinite(rows).all() or np.any(rows[:, 12] <= 0) or np.any(rows[:, 13] < 0):
            raise ValueError(f"Terrain.{name}: finite rows, positive radii and nonnegative half lengths required")
        out = np.zeros((len(rows), 19), np.float32)
        out[:, :15] = rows
        for i, row in enumerate(rows):
            R = row[3:12].reshape(3, 3).astype(np.float64)
            # Largest quaternion component avoids division near a half turn.
            diag = np.r_[1 + np.trace(R), 1 + 2*np.diag(R) - np.trace(R)]
            k = int(np.argmax(diag))
            q = np.zeros(4)
            q[k] = .5*np.sqrt(max(diag[k], 0))
            den = 4*q[k]
            if k == 0:
                q[1:] = [R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]
                q[1:] /= den
            else:
                a, b, c = k-1, k%3, (k+1)%3
                q[0] = (R[c,b]-R[b,c])/den
                q[b+1] = (R[b,a]+R[a,b])/den
                q[c+1] = (R[c,a]+R[a,c])/den
            out[i, 15:] = q / np.linalg.norm(q)
        packed[name] = out
    if z_cull:
        packed["grid"] = np.concatenate((packed["grid"], terrain.z_intervals().ravel()))
    return packed
