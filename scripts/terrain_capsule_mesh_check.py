"""Compare taped and recomputed capsule contacts on hull faces and edges."""
import mujoco
import torch

from nablaengine import engines, terrain, torch_ffi as ffi
from nablaengine.forest_engine import tape


def main():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 .1"/>
        <body>
          <freejoint/>
          <geom name="cap" type="capsule" size=".035 .085" quat="1 0 1 0" mass="1"/>
        </body>
      </worldbody>
      <contact><pair geom1="floor" geom2="cap" condim="3"/></contact>
    </mujoco>""")
    engines.prefer_forest(model)
    cfg = terrain.TerrainConfig(geoms="body", mode="native", objects=2, maxcon=8)
    ffi.init(model=model, foot_pairs=[0], terrain=cfg, contact_forces=True, max_contacts=8, max_rows=96)
    offset, width = tape.layout(model, max_contacts=8, terrain="native", max_rows=96)["taux"]

    hull = terrain.Terrain.from_hulls([[[x, y, z] for x in [-.5, .5] for y in [-.3, .3] for z in [-.05, .05]]])
    templates, rows = hull.mesh_slots()
    batch = 7
    h = .0002
    eye = torch.eye(3, device="cuda")
    v = torch.zeros(batch, 6, device="cuda")
    u = torch.zeros(batch, 0, device="cuda")
    fr = torch.ones(batch, device="cuda")
    gv = torch.tensor([.6, -.2, .8, .1, .2, .3], device="cuda").repeat(batch, 1)

    for dynamic in (False, True):
        ffi.set_terrain(templates if dynamic else hull)
        slots = torch.zeros(batch, 2, 15, device="cuda")
        if dynamic:
            slots[:, 0] = torch.as_tensor(rows[0], device="cuda")
        com = terrain.pack_com(torch.zeros(batch, 3, device="cuda"), slots)
        # Both endpoints inside, straddling one edge, then grazing it.
        for x in (.032, .46, .582):
            q = torch.tensor(model.qpos0, device="cuda", dtype=torch.float32).repeat(batch, 1)
            q[:, :3] = torch.tensor([x, .011, .082], device="cuda")
            q[1:, :3] += h * torch.cat([eye, -eye])
            out = ffi.forward(q, v, v, u, fr, com, substeps=1, tape=True, contacts=True)
            assert (ffi.contact_table(out[4])["valid"].sum(1) == 2).all()
            grad = ffi.backward(out[-1], fr, com, torch.zeros_like(q), gv, ctrl=u, substeps=1)
            assert all(torch.isfinite(t).all() for t in out[:3] + grad[:3])

            # Clearing the auxiliary words forces the ordinary GJK replay.
            replay = out[-1].clone()
            aux = replay.view(batch, -1)[:, offset:offset + width]
            assert (aux.view(torch.int32)[:, :2] != 0).all()
            aux.zero_()
            reference = ffi.backward(replay, fr, com, torch.zeros_like(q), gv, ctrl=u, substeps=1)
            for a, b in zip(grad[:3], reference[:3], strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

            loss = (gv * out[1]).sum(1)
            fd = (loss[1:4] - loss[4:7]) / (2 * h)
            error = ((grad[0][0, :3] - fd).norm() / fd.norm()).item()
            print("dynamic", dynamic, "x", x, "FD relative", error)
            assert error < .01


if __name__ == "__main__":
    main()
