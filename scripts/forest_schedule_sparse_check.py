"""Wide sparse G1 + four objects: separate-process parity and CUDA-event timing.

Pass --model to g1_83nv.xml, --save for the baseline, then --sleeping
--reference for the schedule. Use --surrogate for both cone modes, and
DK_SPLIT_NCON=1 DK_SPLIT_NEFC=1 to force Hand::big.
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
from nablaengine import engines, torch_ffi as ffi, jax_ffi
from nablaengine.forest_engine import tape, nv128

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', type=Path, required=True)
p.add_argument('--sleeping', action='store_true')
p.add_argument('--islands', action='store_true')
p.add_argument('--surrogate', action='store_true')
p.add_argument('--save')
p.add_argument('--reference')
p.add_argument('--timing', action='store_true')
p.add_argument('--extra-hinges', type=int, choices=(0, 20), default=0, help='20 exercises four body passes (127 DOFs, 103 bodies)')
a = p.parse_args()
root = ET.parse(a.model).getroot()
# No gravity/contact support equilibrium is classified as asleep: verify
# unloaded sleep here, then explicitly wake the first object by hand contact.
root.find('option').set('gravity', '0 0 0')
key = root.find('keyframe')
if key is not None:
    root.remove(key)
world = root.find('worldbody')
parent = world
for i in range(a.extra_hinges):
    parent = ET.SubElement(parent, 'body', pos='10 0 0' if i == 0 else '0 0 0')
    ET.SubElement(parent, 'joint', armature='.01')
    ET.SubElement(parent, 'geom', type='sphere', size='.01', contype='0', conaffinity='0')
for i in range(4):
    body = ET.SubElement(world, 'body', name=f'object{i}', pos=f'{3+i} 0 .05')
    ET.SubElement(body, 'freejoint')
    ET.SubElement(body, 'geom', name=f'box{i}', type='box', size='.05 .05 .05', mass='1', contype='0', conaffinity='0')
    if i == 0:
        ET.SubElement(root.find('contact'), 'pair', geom1='left_f4_s4_col', geom2=f'box{i}', condim='3')
m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
engines.prefer_forest(m)
assert m.nv > 64 and m.nbody > 64 and nv128.sparse(m) and nv128.hsparse(m)
ffi.VARIANTS = jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT,)
artifact = ffi.build('sm_86', model=m, foot_pairs=[], max_contacts=128, max_rows=768,
                     sleeping=a.sleeping, islands=a.islands, contact_surrogate=a.surrogate, set_current=False)
info = ffi.init(artifact=str(artifact))
print('model/build', m.nv, m.nbody, m.ntree, info['key'], flush=True)
B, S = (4096, 4) if a.timing else (8, 1)
q = torch.tensor(m.qpos0, device='cuda', dtype=torch.float32).repeat(B, 1)
v = torch.zeros(B, m.nv, device='cuda')
u = q[:, 7:7+m.nu].clone()
fr = torch.full((B,), .6, device='cuda')
com = torch.zeros(B, info['com_words'], device='cuda')
res = {}
for touching in (False, True):
    if touching:
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'left_f4_s4_col')
        q[:, -28:-25] = torch.tensor(d.geom_xpos[g] + [.05, 0, 0], device='cuda', dtype=torch.float32)
    for mu in ((0., .5) if a.surrogate else (0.,)):
        def forward():
            return ffi.forward(q, v, v*0, u, fr, com, tape=True, substeps=S, iterations=10)
        torch.manual_seed(42)
        gq, gv = torch.randn_like(q), torch.randn_like(v)
        # Sleeping deliberately stops state derivatives. Parity is defined on
        # the awake outputs, with a separate all-ones stop-gradient assertion.
        gq[:, -28-a.extra_hinges:] = 0
        gv[:, -24-a.extra_hinges:] = 0
        if touching:
            gv[:, -24:-18] = 1
        def backward(out):
            return ffi.backward(out[-1], fr, com, gq, gv, ctrl=u, substeps=S, normal=3,
                                clamp_kv=0, **(dict(cone_mu=mu, impulse_clip=10. if mu else None) if a.surrogate else {}))
        out = forward()
        grad = backward(out)
        for name, t in zip(('q','v','dq','dv','du'), (*out[:2], *grad[:3])):
            arr = t.detach().cpu().numpy()
            assert np.isfinite(arr).all(), name
            res[f'{touching}_{mu}_{name}'] = arr
        assert not out[1][:, -18 if touching else -24:].any()
        if touching:
            assert out[1][:, -24:-18].abs().max() > 0
        if a.sleeping:
            masks = tape.decode(out[-1].cpu().numpy().reshape(B,S,-1), m, 128, 768, sleeping=True)['awake_mask']
            object_bit = 1 << (m.ntree - 4)
            assert not (masks & np.uint64(14*object_bit)).any(), masks
            assert ((masks & np.uint64(object_bit)) != 0).all() == touching, masks
            z = ffi.backward(out[-1], fr, com, torch.ones_like(q), torch.ones_like(v), ctrl=u, substeps=S)
            assert not z[0][:, -21 if touching else -28:].any()
            assert not z[1][:, -18 if touching else -24:].any()
        print('case', touching, mu, 'contacts/rows', out[3][0].tolist(), flush=True)
        if a.timing and not touching and mu == 0:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    backward(forward())
            torch.cuda.current_stream().wait_stream(stream)
            fg, bg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(fg, stream=stream):
                y = forward()
            with torch.cuda.graph(bg, stream=stream):
                z = backward(y)
            times=[]
            for _ in range(10):
                e=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                e[0].record()
                fg.replay()
                e[1].record()
                bg.replay()
                e[2].record()
                torch.cuda.synchronize()
                times.append([e[0].elapsed_time(e[1]),e[1].elapsed_time(e[2])])
            print('4096 worlds / 4 substeps / 10 Newton iterations: median fwd,bwd ms', np.median(times,axis=0).tolist(), flush=True)
if a.save:
    np.savez(a.save, **res)
if a.reference:
    ref=np.load(a.reference)
    for key, arr in res.items():
        diff=float(np.max(np.abs(arr-ref[key]), initial=0))
        print(key, 'max abs', diff, flush=True)
        assert diff < 1e-4, (key, diff)
print('PASS', flush=True)
