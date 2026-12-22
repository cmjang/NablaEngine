"""Exercise high-word islands with a 128-DOF, 23-tree forest."""
import argparse
import os

import mujoco
import torch

from nablaengine import engines, torch_ffi as ffi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference")
    parser.add_argument("--save")
    parser.add_argument("--sparse", action="store_true", help="keep the default sparse mass factor")
    args = parser.parse_args()
    if not args.sparse:
        os.environ["DK_NV128_MCHOL"] = "dense"
    bodies = "".join(f'<body pos="{x} 0 0"><freejoint/><geom name="g{i}" size=".05"/></body>'
                     for i, x in enumerate([0]+list(range(1, 20))+[.093]))
    bodies += '<body pos="25 0 0"><joint damping=".01"/><geom pos=".3 0 0" size=".05"/></body>'*2
    m = mujoco.MjModel.from_xml_string(f"""
    <mujoco><default><geom contype="0" conaffinity="0"/></default><option gravity="0 0 0"/><worldbody>{bodies}</worldbody>
    <contact><pair geom1="g0" geom2="g20" condim="1"/></contact></mujoco>""")
    engines.prefer_forest(m)
    enabled = not args.save
    info = ffi.init(model=m, foot_pairs=[], max_contacts=8, max_rows=288, sleeping=enabled, islands=enabled)
    print(info["key"], m.nv, m.ntree, info["rec_words"])
    B = 128
    q = torch.tensor(m.qpos0, device="cuda", dtype=torch.float32).repeat(B, 1)
    q[1, 140] += .0001
    q[2, 140] -= .0001
    q[B//2:, 140] = .3
    v = torch.zeros(B, m.nv, device="cuda")
    v[:, 0], v[:, -1] = .2, -.25
    fr = torch.ones(B, device="cuda")
    u = torch.empty(B, 0, device="cuda")
    com = torch.zeros(B, info["com_words"], device="cuda")
    out = ffi.forward(q, v, v*0, u, fr, com, tape=True, substeps=1)
    gv = v*0
    gv[:B//2, 120] = 1
    gv[:, -1] = .5
    grad = ffi.backward(out[-1], fr, com, q*0, gv, ctrl=u, substeps=1)
    data = (*out[:2], *grad[:3])
    assert all(x.isfinite().all() for x in data)
    assert (out[3][:B//2, 1] == 1).all() and (out[3][B//2:, 1] == 0).all()
    fd = (out[1][1, 120]-out[1][2, 120])/.0002
    print("high DOF FD", fd.item(), grad[0][0, 140].item(), "last DOF", grad[1][0, -1].item())
    torch.testing.assert_close(grad[0][0, 140], fd, rtol=.005, atol=.0001)
    assert grad[1][0, -1] > 0
    if args.save:
        torch.save(data, args.save)
    if args.reference:
        for a, b in zip(data, torch.load(args.reference, weights_only=True), strict=True):
            if a.numel():
                print("max diff", (a-b).abs().max().item())
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
    if enabled:
        z = ffi.backward(out[-1], fr, com, q*0, torch.ones_like(v), ctrl=u, substeps=1)
        assert (z[1][:, 6:120] == 0).all() and (z[1][B//2:, 120:126] == 0).all()


if __name__ == "__main__":
    main()
