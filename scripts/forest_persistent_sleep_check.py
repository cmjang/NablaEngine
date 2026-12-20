"""Gravity-supported persistent sleep verification and RTX timing (separate builds).

python scripts/forest_persistent_sleep_check.py [--wide] [--baseline] [--benchmark]
"""
import argparse
import json
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from nablaengine import engines, jax_ffi, torch_ffi as ffi
from nablaengine.forest_engine import tape, nv128


def scene(wide):
    root = ET.fromstring('''<mujoco><option gravity="0 0 -9.81" timestep=".002" integrator="implicitfast"/>
      <default><geom contype="0" conaffinity="0" friction=".7 .005 .0001"/></default>
      <worldbody><geom name="floor" type="plane" size="0 0 .1"/></worldbody><contact/><actuator/></mujoco>''')
    world, pairs, act = root.find('worldbody'), root.find('contact'), root.find('actuator')
    # A driven horizontal pusher plus a stationary articulated robot.
    pusher = ET.SubElement(world, 'body', name='pusher', pos='-1 0 .1')
    ET.SubElement(pusher, 'joint', name='push', type='slide', axis='1 0 0', damping='1')
    ET.SubElement(pusher, 'geom', name='pushgeom', type='box', size='.1 .1 .1', mass='5')
    ET.SubElement(act, 'motor', joint='push')
    parent = world
    for i in range(69 if wide else 1):
        # Three 23-link trees keep sparse mass factors small.
        if i % 23 == 0:
            parent = world
        parent = ET.SubElement(parent, 'body', pos=f'{10+i} 0 1' if i % 23 == 0 else '0 0 .02')
        ET.SubElement(parent, 'joint', name=f'robot{i}', axis='0 0 1', damping='1', armature='.1')
        ET.SubElement(parent, 'geom', type='sphere', size='.01', mass='.1')
    ET.SubElement(act, 'position', joint='robot0', kp='1', kv='1')
    for i in range(8):
        body = ET.SubElement(world, 'body', name=f'box{i}', pos=f'{0 if i < 2 else i} 0 {.15 if i != 1 else .36}')
        ET.SubElement(body, 'freejoint')
        ET.SubElement(body, 'geom', name=f'boxgeom{i}', type='box', size='.1 .1 .1', mass='1')
        ET.SubElement(pairs, 'pair', geom1='floor', geom2=f'boxgeom{i}', condim='3')
    ET.SubElement(pairs, 'pair', geom1='boxgeom0', geom2='boxgeom1', condim='3')
    ET.SubElement(pairs, 'pair', geom1='pushgeom', geom2='boxgeom0', condim='3')
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    engines.prefer_forest(m)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wide', action='store_true')
    p.add_argument('--baseline', action='store_true')
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--loads', action='store_true')
    p.add_argument('--terrain', action='store_true')
    p.add_argument('--save', type=Path)
    p.add_argument('--reference', type=Path)
    a = p.parse_args()
    m = scene(a.wide)
    ffi.VARIANTS = jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT,)
    from nablaengine.params import PhysicsParams
    params = PhysicsParams(('xfrc',), xfrc_bodies=('box0',)) if a.loads else None
    from nablaengine.terrain import TerrainConfig, Terrain
    cfg = TerrainConfig(geoms=[f'boxgeom{i}' for i in range(8)], floor=False, mode='analytic') if a.terrain else None
    info = ffi.init(terrain=cfg, params=params, model=m, foot_pairs=[], max_contacts=48, max_rows=448,
                    sleeping=False if a.baseline else 'persistent', sleep_tol=.01,
                    contact_surrogate=a.wide)
    if a.terrain:
        ffi.set_terrain(Terrain(boxes=np.array([np.r_[0.,0.,-.1,np.eye(3).ravel(),10.,10.,.1]])))
    print('build', m.nv, m.nbody, m.ntree, info['key'], flush=True)
    if a.wide:
        assert m.nv > 64 and m.nbody > 64 and nv128.sparse(m) and nv128.hsparse(m)
    B = 4096 if a.benchmark else 4
    q = torch.tensor(m.qpos0, dtype=torch.float32, device='cuda').repeat(B, 1)
    v = torch.zeros(B, m.nv, device='cuda'); warm = v.clone()
    u = torch.zeros(B, m.nu, device='cuda'); u[:,1] = .1; fr = torch.ones(B, device='cuda')
    com = torch.zeros(B, info['com_words'], device='cuda')
    if not a.baseline:
        ffi.sleep_state(com, reset=True, min_awake=10)
    off = info['com_words'] - (2+3*m.ntree+m.nq+m.nv)
    def step(q, v, warm, **kw):
        return ffi.forward(q, v, warm, u, fr, com, iterations=10, **kw)
    for k in range(400):
        out = step(q, v, warm, substeps=4)
        q, v, warm = out[:3]
    torch.cuda.synchronize()
    bodies = [m.body(f'box{i}').id for i in range(8)]
    trees = [int(m.body_treeid[b]) for b in bodies]
    qa = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in bodies]
    va = [int(m.body_dofadr[b]) for b in bodies]
    print('heights', q[0, [x+2 for x in qa]].tolist(), flush=True)
    assert .08 < q[0,qa[0]+2] < .12 and .28 < q[0,qa[1]+2] < .32
    if not a.baseline:
        counts = com[:,off+2:off+2+m.ntree]
        print('counters', counts[0].tolist(), flush=True)
        assert (counts[:,trees] == 0).all()
        asleep = step(q,v,warm,substeps=1,tape=True)
        assert not asleep[3][:,1].any(), 'sleeping contacts must be omitted'
        assert not asleep[1][:,va[0]:].any()
        g = ffi.backward(asleep[-1],fr,com,torch.ones_like(q),torch.ones_like(v),ctrl=u,substeps=1,clamp_kv=0,normal=3)
        for x,y in zip(qa,va):
            torch.testing.assert_close(g[0][:,x:x+7],torch.ones_like(g[0][:,x:x+7]),rtol=0,atol=0)
            assert not g[1][:,y:y+6].any()
        saved_com = com.clone()
        def assert_stack_wake(test_q, test_v):
            w = step(test_q,test_v,warm,substeps=1,tape=True)
            bits = tape.decode(w[-1].cpu().numpy(),m,48,448,sleeping='persistent',terrain='analytic' if a.terrain else False)['awake_mask']
            assert all((bits & (1 << t)).all() for t in trees[:2])
            com.copy_(saved_com)
        changed_v = v.clone(); changed_v[:,va[1]] = .001
        assert_stack_wake(q,changed_v)
        changed_q = q.clone(); changed_q[:,qa[1]] += .001
        assert_stack_wake(changed_q,v)
        if a.loads:
            com[:,off-info['param_words']] = 1.0
            assert_stack_wake(q,v)
        print('pose/velocity wake checks passed' + ('; external wrench passed' if a.loads else ''), flush=True)
        if not a.benchmark:
            # The transition's velocity assignment is part of the taped VJP.
            ffi.sleep_state(com,reset=True,min_awake=1)
            tq,tv,tw=q.clone(),v.clone(),warm.clone()
            transition_seen=False
            for _ in range(12):
                tr=step(tq,tv,tw,substeps=1,tape=True)
                trace=tape.decode(tr[-1].cpu().numpy(),m,48,448,sleeping='persistent',terrain='analytic' if a.terrain else False)
                if ((trace['zero_velocity_mask'] & (1 << trees[0])) != 0).all():
                    seed=torch.zeros_like(v); seed[:,va[0]:va[1]+6]=1
                    tg=ffi.backward(tr[-1],fr,com,torch.zeros_like(q),seed,ctrl=u,substeps=1,clamp_kv=0,normal=3)
                    assert not tg[0].any() and not tg[1].any() and not tg[2].any()
                    transition_seen=True
                    break
                tq,tv,tw=tr[:3]
            assert transition_seen
            com.copy_(saved_com)
            aq=q.detach().clone().requires_grad_(); av=v.detach().clone().requires_grad_()
            aq1,av1,aw1=ffi.step(aq,av,warm,u,fr,com,substeps=1,clamp_kv=0,normal=3)
            aq2,av2,_=ffi.step(aq1,av1,aw1,u,fr,com,substeps=1,clamp_kv=0,normal=3)
            aq2[:,qa[0]:qa[1]+7].sum().backward()
            assert torch.isfinite(aq.grad).all() and torch.isfinite(av.grad).all()
            torch.testing.assert_close(aq.grad[:,qa[0]:qa[1]+7],torch.ones_like(aq.grad[:,qa[0]:qa[1]+7]),rtol=0,atol=0)
            com.copy_(saved_com)
            compiled=torch.compile(lambda q,v,w: step(q,v,w,substeps=1),backend='eager',fullgraph=True)
            compiled(q,v,warm)
            torch.cuda.synchronize()
            com.copy_(saved_com)
            print('transition VJP, autograd rollout, and compiled mutation passed',flush=True)
        # Position perturbation of the pusher causes an awake/asleep collision.
        q[:,0] = .805
        v[:,0] = .5
    else:
        q[:,0] = .805
        v[:,0] = .5
    # Save exact input to permit reference wake comparisons across builds.
    if a.reference:
        data = torch.load(a.reference, weights_only=True)
        q.copy_(data['q']); v.copy_(data['v']); warm.copy_(data['warm'])
    wake = step(q,v,warm,substeps=1,tape=True)
    gv = torch.zeros_like(v); gv[:,va[0]:va[1]+6] = 1
    grad = ffi.backward(wake[-1],fr,com,torch.zeros_like(q),gv,ctrl=u,substeps=1,clamp_kv=0,normal=3)
    if not a.baseline:
        mask = tape.decode(wake[-1].cpu().numpy(),m,48,448,sleeping='persistent',terrain='analytic' if a.terrain else False)['awake_mask']
        assert all((mask & (1 << t)).all() for t in trees[:2]), mask
        print('wake masks', mask[:4].tolist(), flush=True)
    result = dict(q=q, v=v, warm=warm, oq=wake[0], ov=wake[1], gq=grad[0], gv=grad[1], gu=grad[2])
    if a.wide:
        sur = ffi.backward(wake[-1],fr,com,torch.zeros_like(q),gv,ctrl=u,substeps=1,
                           clamp_kv=0,normal=3,cone_mu=.5,impulse_clip=10)
        result.update(sq=sur[0],sv=sur[1],su=sur[2])
    if a.reference:
        for key in ('oq' ,'ov','gq','gv','gu') + (('sq','sv','su') if a.wide else ()):
            # Compare the pusher and awakened stack; intentionally sleeping
            # disconnected trees have different derivatives.
            x,y=result[key],data[key]
            if key in ('oq','ov'):
                sl = slice(qa[0],qa[1]+7) if key=='oq' else slice(va[0],va[1]+6)
                x,y=x[:,sl],y[:,sl]
            torch.testing.assert_close(x,y,atol=3e-5,rtol=3e-5)
        print('wake forward/VJP parity passed', flush=True)
    if a.save:
        torch.save(result,a.save)
    # Remove the lower support after the contact wake; the top must fall.
    falling_q, falling_v, falling_warm = [x.clone() for x in wake[:3]]
    z_before = falling_q[:,qa[1]+2].clone()
    falling_q[:,qa[0]] += 1
    for _ in range(30):
        falling_q,falling_v,falling_warm=step(falling_q,falling_v,falling_warm,substeps=4)[:3]
    assert (falling_q[:,qa[1]+2] < z_before-.05).all()
    print('unsupported top falls', flush=True)
    if a.benchmark:
        # Return pusher to its original position and settle again.
        q[:,0]=0; v.zero_(); warm.zero_()
        for _ in range(400): q,v,warm=step(q,v,warm,substeps=4)[:3]
        for _ in range(10): step(q,v,warm,substeps=4)
        starts=[torch.cuda.Event(enable_timing=True) for _ in range(10)]
        ends=[torch.cuda.Event(enable_timing=True) for _ in range(10)]
        for start,end in zip(starts,ends):
            start.record(); step(q,v,warm,substeps=4); end.record()
        torch.cuda.synchronize()
        start_wall = time.perf_counter()
        for _ in range(10): step(q,v,warm,substeps=4)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter()-start_wall)*100
        print(json.dumps(dict(wall_ms=wall_ms, worlds=B,substeps=4,iterations=10,ms=float(np.median([s.elapsed_time(e) for s,e in zip(starts,ends)])))),flush=True)

if __name__ == '__main__':
    main()
