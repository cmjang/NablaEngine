"""Dynamic slot pool for large interactive scenes (hundreds of articulated cabinets/drawers/objects).

A compiled NablaEngine model keeps a small fixed pool of K articulated (hinge/slide root) or free-body slots
(total DOFs <= 64 or <= 128). At episode reset, each parallel world binds up to K items from an arbitrarily large
scene catalog into those slots via per-world PhysicsParams (body_pose, geom_size, jnt_range, body_inertial) and
initial qpos/qvel. Unused slots are parked out of collision range and stay asleep under sleeping="persistent".
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from nablaengine.params import PhysicsParams


@dataclass(frozen=True)
class CatalogItem:
    """One interactable cabinet door, drawer, or free object in a scene catalog."""

    kind: str  # "hinge", "slide", or "free"
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    size: tuple[float, float, float] = (0.1, 0.1, 0.1)
    mass: float = 1.0
    inertia: tuple[float, float, float] = (0.01, 0.01, 0.01)
    jnt_range: tuple[float, float] = (0.0, 1.57)
    init_q: float = 0.0
    geom_pos: tuple[float, float, float] | None = None
    terrain_elem_id: int = -1


@dataclass(frozen=True)
class SlotDef:
    """Mapping from one template slot in MjModel to its body, geom, and joint names."""

    kind: str  # "hinge", "slide", or "free"
    body: str
    geom: str
    joint: str


class DynamicSlotPool:
    """Bind per-world active catalog items (B, K) into K compiled NablaEngine slots."""

    def __init__(
        self,
        model: mujoco.MjModel,
        slots: list[SlotDef] | tuple[SlotDef, ...],
        catalog: list[CatalogItem] | tuple[CatalogItem, ...],
        size_max: tuple[float, float, float] | list[tuple[float, float, float]],
        park_z: float = -50.0,
    ):
        self.model = model
        self.slots = tuple(slots)
        self.catalog = tuple(catalog)
        self.park_z = float(park_z)

        self.pose_slots: list[int] = []
        self.range_slots: list[int] = []
        self.body_ids: list[int] = []
        self.geom_ids: list[int] = []
        self.jnt_ids: list[int] = []
        self.qadr: list[int] = []
        self.dadr: list[int] = []

        for idx, sl in enumerate(self.slots):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sl.body)
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sl.geom)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, sl.joint)
            if bid < 1 or gid < 0 or jid < 0:
                raise ValueError(f"DynamicSlotPool: invalid slot {sl}")
            self.body_ids.append(bid)
            self.geom_ids.append(gid)
            self.jnt_ids.append(jid)
            self.qadr.append(int(model.jnt_qposadr[jid]))
            self.dadr.append(int(model.jnt_dofadr[jid]))
            if sl.kind in ("hinge", "slide"):
                self.pose_slots.append(idx)
                if bool(model.jnt_limited[jid]):
                    self.range_slots.append(idx)

        mx = np.broadcast_to(np.asarray(size_max, np.float64), (len(self.slots), 3))
        self.size_max = tuple(tuple(float(v) for v in row) for row in mx)

    @staticmethod
    def should_use_pool(
        total_dofs: int,
        total_trees: int = 0,
        *,
        dof_threshold: int = 64,
        tree_threshold: int = 32,
    ) -> bool:
        """Enable dynamic slot pooling only when scene complexity exceeds static-compilation thresholds."""
        return int(total_dofs) > int(dof_threshold) or int(total_trees) > int(tree_threshold)

    def physics_params(
        self,
        extra_fields: tuple[str, ...] = (),
        *,
        use_geom_pos: bool = False,
        use_terrain_mask: bool = False,
        **extra_kw,
    ) -> PhysicsParams:
        """Build the PhysicsParams specification required by this slot pool."""
        fields = list(extra_fields)
        kw = dict(extra_kw)
        if self.pose_slots and "body_pose" not in fields:
            fields.append("body_pose")
            kw["pose_bodies"] = tuple(self.slots[i].body for i in self.pose_slots)
        if self.slots and "geom_size" not in fields:
            fields.append("geom_size")
            kw["size_geoms"] = tuple(sl.geom for sl in self.slots)
            kw["size_max"] = self.size_max
        if use_geom_pos and self.slots and "geom_pos" not in fields:
            fields.append("geom_pos")
            kw["pos_geoms"] = tuple(sl.geom for sl in self.slots)
        if self.range_slots and "jnt_range" not in fields:
            fields.append("jnt_range")
            kw["range_joints"] = tuple(self.slots[i].joint for i in self.range_slots)
        if use_terrain_mask and self.slots and "terrain_mask" not in fields:
            fields.append("terrain_mask")
            kw["terrain_mask_count"] = len(self.slots)
        if self.slots and "body_inertial" not in fields:
            fields.append("body_inertial")
            kw["inertial_bodies"] = tuple(sl.body for sl in self.slots)
        elif "body_inertial" in fields:
            existing = list(kw.get("inertial_bodies", ()))
            for sl in self.slots:
                if sl.body not in existing:
                    existing.append(sl.body)
            kw["inertial_bodies"] = tuple(existing)
        return PhysicsParams(tuple(fields), **kw)

    def pack_reset(
        self,
        selection: np.ndarray,
        info: dict,
        params: PhysicsParams,
        base_qpos: np.ndarray | None = None,
        base_qvel: np.ndarray | None = None,
        extra_param_values: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pack (qpos, qvel, com) for B worlds given catalog indices selection (B, K) (-1 = parked/unused)."""
        sel = np.asarray(selection, dtype=np.int64)
        if sel.ndim != 2 or sel.shape[1] != len(self.slots):
            raise ValueError(f"selection shape {sel.shape}: expected (B, {len(self.slots)})")
        B, K = sel.shape
        m = self.model

        qpos = (
            np.broadcast_to(np.asarray(m.qpos0, np.float32), (B, m.nq)).copy()
            if base_qpos is None
            else np.asarray(base_qpos, np.float32).copy()
        )
        qvel = (
            np.zeros((B, m.nv), np.float32)
            if base_qvel is None
            else np.asarray(base_qvel, np.float32).copy()
        )

        # Prepare per-world slot parameter arrays
        bpose = np.zeros((B, len(self.pose_slots), 7), np.float32)
        gsize = np.zeros((B, K, 3), np.float32)
        gpos = np.zeros((B, K, 3), np.float32)
        jrange = np.zeros((B, len(self.range_slots), 2), np.float32)
        tmask = np.full((B, K), -1.0, np.float32)
        inert_bodies = list(params.inertial_bodies)
        inert = np.zeros((B, len(inert_bodies), 7), np.float32)
        # Initialize non-slot inertial bodies to model defaults
        for bi_idx, b in enumerate(inert_bodies):
            bid = b if isinstance(b, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            inert[:, bi_idx, 0] = float(m.body_mass[bid])
            inert[:, bi_idx, 1:4] = np.asarray(m.body_inertia[bid], np.float32)

        slot_to_pose = {s_idx: p_idx for p_idx, s_idx in enumerate(self.pose_slots)}
        slot_to_range = {s_idx: r_idx for r_idx, s_idx in enumerate(self.range_slots)}
        slot_to_inert = {
            s_idx: inert_bodies.index(sl.body) if sl.body in inert_bodies else inert_bodies.index(self.body_ids[s_idx])
            for s_idx, sl in enumerate(self.slots)
        }

        for s_idx, sl in enumerate(self.slots):
            qa = self.qadr[s_idx]
            da = self.dadr[s_idx]
            gid = self.geom_ids[s_idx]
            bid = self.body_ids[s_idx]
            jid = self.jnt_ids[s_idx]
            p_idx = slot_to_pose.get(s_idx)
            r_idx = slot_to_range.get(s_idx)
            in_idx = slot_to_inert[s_idx]

            # Default parked state
            park_pos = np.array([100.0 + 3.0 * s_idx, 100.0, self.park_z - 3.0 * s_idx], np.float32)
            gsize[:, s_idx] = np.minimum(np.asarray(m.geom_size[gid], np.float32), np.asarray(self.size_max[s_idx], np.float32))
            gpos[:, s_idx] = np.asarray(m.geom_pos[gid], np.float32)
            inert[:, in_idx, 0] = float(m.body_mass[bid])
            inert[:, in_idx, 1:4] = np.asarray(m.body_inertia[bid], np.float32)
            if p_idx is not None:
                bpose[:, p_idx, :3] = park_pos
                bpose[:, p_idx, 3:] = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
            if r_idx is not None:
                jrange[:, r_idx] = np.asarray(m.jnt_range[jid], np.float32)
            if sl.kind == "free":
                qpos[:, qa : qa + 3] = park_pos
                qpos[:, qa + 3 : qa + 7] = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
                qvel[:, da : da + 6] = 0.0
            else:
                qpos[:, qa] = 0.0
                qvel[:, da] = 0.0

            # Fill active worlds
            col = sel[:, s_idx]
            for cid in np.unique(col):
                if cid < 0:
                    continue
                item = self.catalog[int(cid)]
                if item.kind != sl.kind:
                    raise ValueError(f"Slot {s_idx} expects kind={sl.kind!r}, got catalog[{cid}].kind={item.kind!r}")
                mask = col == cid
                q_norm = np.asarray(item.quat, np.float64)
                q_norm = (q_norm / np.linalg.norm(q_norm)).astype(np.float32)
                gsize[mask, s_idx] = np.asarray(item.size, np.float32)
                if item.geom_pos is not None:
                    gpos[mask, s_idx] = np.asarray(item.geom_pos, np.float32)
                tmask[mask, s_idx] = float(item.terrain_elem_id)
                inert[mask, in_idx, 0] = float(item.mass)
                inert[mask, in_idx, 1:4] = np.asarray(item.inertia, np.float32)
                if sl.kind == "free":
                    qpos[mask, qa : qa + 3] = np.asarray(item.pos, np.float32)
                    qpos[mask, qa + 3 : qa + 7] = q_norm
                else:
                    if p_idx is not None:
                        bpose[mask, p_idx, :3] = np.asarray(item.pos, np.float32)
                        bpose[mask, p_idx, 3:] = q_norm
                    if r_idx is not None:
                        jrange[mask, r_idx] = np.asarray(item.jnt_range, np.float32)
                    qpos[mask, qa] = float(item.init_q)

        pvals = dict(extra_param_values or {})
        if "body_pose" in params.fields:
            pvals["body_pose"] = bpose.reshape(B, -1)
        if "geom_size" in params.fields:
            pvals["geom_size"] = gsize.reshape(B, -1)
        if "geom_pos" in params.fields:
            pvals["geom_pos"] = gpos.reshape(B, -1)
        if "jnt_range" in params.fields:
            pvals["jnt_range"] = jrange.reshape(B, -1)
        if "terrain_mask" in params.fields:
            pvals["terrain_mask"] = tmask.reshape(B, -1)
        if "body_inertial" in params.fields:
            pvals["body_inertial"] = inert.reshape(B, -1)

        packed = params.pack(m.nv, **pvals)
        com = np.zeros((B, int(info["com_words"])), np.float32)
        lay = info["com_layout"]
        for fname, (po, pw) in params.layout(m.nv).items():
            co, cw = lay[f"params.{fname}"]
            assert cw == pw
            com[:, co : co + cw] = packed[:, po : po + pw]
        return qpos, qvel, com
