"""Execute the frozen detector decision; simulator labels and motion are evaluation-only."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from clutter_motion import run_grasp
from clutter_scene import Camera, create
from clutter_trials import Sol, png, pose, store
from clutter_web import Capture, write_page


class Incidental:
    """Peak COM shift, tilt relative to gravity (not yaw), and all-piece lift while touching a finger."""
    def __init__(self,layout):
        m=layout.sim.model; self.d=layout.sim.data
        self.names=[name for name in layout.groups if name!=layout.target]; groups=[layout.groups[n] for n in self.names]
        self.lookup=np.full(m.ngeom,-1); self.up=[]
        pieces=[]; weights=[]
        self.fingers=set()
        for i in range(m.ngeom):
            if m.body(m.geom_bodyid[i]).name in ('gripper_link1','gripper_link2'): self.fingers.add(i)
        for i,gs in enumerate(groups):
            self.lookup[gs]=i; bs=np.unique(m.geom_bodyid[gs]); pieces.append(bs); masses=m.body_mass[bs]; weights.extend(masses/masses.sum()); self.up.append(bs[np.argmax(masses)])
        self.bodies=np.concatenate(pieces); self.weights=np.array(weights)[:,None]; self.starts=np.cumsum([0]+[len(b) for b in pieces[:-1]])
        self.orig=self.centers(); self.verts=self.verticals(); self.peak=np.zeros(len(groups)); self.tilt=np.zeros(len(groups)); self.carried=np.zeros(len(groups),bool)
        self.table=m.geom('table').id; self.floor=m.geom('floor').id
        labels=self.lookup.copy()
        labels[layout.groups[layout.target]]=len(groups)
        a,b=labels[self.d.contact.geom].T
        foreign=(a>=0)&(b>=0)&(a!=b)
        self.initial_overlap_mm=float(1000*np.max(-self.d.contact.dist[foreign],initial=0.))

    def centers(self): return np.add.reduceat(self.d.xipos[self.bodies]*self.weights,self.starts,axis=0)
    def verticals(self): return self.d.xmat[self.up,6:9].copy()

    def observe(self,phase):
        cur=self.centers(); self.peak=np.maximum(self.peak,np.linalg.norm(cur-self.orig,axis=1)); cosine=(self.verticals()*self.verts).sum(axis=1)
        self.tilt=np.maximum(self.tilt,np.arccos(np.clip(cosine,-1,1)))
        if phase not in ('lift','hold','handover','deliver'): return
        pairs=self.d.contact.geom; touched=set(); supported=set()
        for side in (0,1):
            ids=self.lookup[pairs[:,side]]; other=pairs[:,1-side]; relevant=ids>=0
            finger=np.isin(other,list(self.fingers)); support=(other==self.table)|(other==self.floor)
            touched.update(ids[relevant&finger]); supported.update(ids[relevant&support])
        for i in touched-supported:
            if cur[i,2]>self.orig[i,2]+.001: self.carried[i]=True

    def affected(self):
        return {name:dict(peak_mm=float(1000*self.peak[i]),tilt_deg=float(math.degrees(self.tilt[i])),carried=bool(self.carried[i])) for i,name in enumerate(self.names) if self.peak[i]>.010 or self.tilt[i]>math.pi/3 or self.carried[i]}


def new_pen_pose(method,rgb,depth,out,folder):
    path=folder/'pen-hover.png'; image=png(rgb); path.write_bytes(image)
    if method=='sol': record=Sol(out).ask('pen',image)
    else:
        output=folder/'pen-hover-yolo.jsonl'; weights=os.environ['CLUTTER_WEIGHTS']; cmd=[os.environ['CLUTTER_YOLO_PYTHON'],'-B',str(Path(__file__).with_name('clutter_vision.py')),'--weights',weights,'--output',str(output),str(path)]; subprocess.run(cmd,check=True); record=json.loads(output.read_text())
    obs,reason=pose(method,'pen',rgb,depth,record); store(folder/'pen-hover.json',dict(record=record,obs=obs,reason=reason)); return obs


def execute(out,*,method=None):
    rows=json.loads((out/'comparison.json').read_text()); methods=('yolo','sol')
    def rank(k):
        hits=[r[k] for r in rows if r[k]['correct']]; return len(hits),-np.median([x['error_mm'] for x in hits]) if hits else -np.inf
    method=method or max(methods,key=rank); slots={}; results=[]
    for r in rows:
        level,target,seed=r['level'],r['target'],r['seed']; folder=out/str(seed); p=r[method]['pose']
        if (folder/'result.json').exists():
            result=json.loads((folder/'result.json').read_text())
            if result['method']!=method: raise ValueError('frozen method changed')
            results.append(result)
            if (folder/'clip.json').exists(): slots.setdefault((level,result['success']),[]).append(folder/'clip.json')
            continue
        layout=create(level,target,seed); sim=layout.sim; cam=Camera(sim)
        try:
            image=(folder/'camera.png').read_bytes(); rgb,depth=cam.capture()
            if png(rgb)!=image or not np.array_equal(depth,np.load(folder/'depth.npy')): raise RuntimeError(f'seed {seed} did not reproduce the decision frame')
            cap=Capture(sim.model,sim.data); cap.observe('initial'); neighbors=Incidental(layout)
            def observe(phase): neighbors.observe(phase); cap.observe(phase)
            def reacquire(): return new_pen_pose(method,*cam.capture(),out,folder)
            if neighbors.initial_overlap_mm>=1.:
                result=dict(success=False,reason=f'Objects penetrate {neighbors.initial_overlap_mm:.2f} mm after settling; no motion',failure_code='scene_overlap',measurements={})
            elif p is None:
                result=dict(success=False,reason=r[method]['reason'],failure_code='no_detection',measurements={})
            else: result=run_grasp(sim,target,p,reacquire,observe)
            # Identity is scored after motion; a misidentified object never counts as a successful handoff.
            result['success']=bool(result['success'] and r[method]['correct']); vis=json.loads((folder/'scene.json').read_text())['truth']['visible_px']
            if result['success']: failure=None
            elif result['failure_code']=='scene_overlap': failure='初始场景互穿，未执行'
            elif not vis: failure='被挡看不到'
            elif not r[method]['correct']: failure='识别错或漏检'
            elif result.get('failure_code')=='collision': failure='执行碰撞'
            elif result.get('failure_code') in ('reach','workspace','ik'): failure='超工作区或无连续逆解'
            elif result.get('failure_code')=='vision': failure='悬停复定位失败'
            elif r[method]['error_mm']>10: failure='定位偏（>10 mm）'
            elif result.get('failure_code') in ('lift','hold','handover','slip','grasp'): failure='未夹稳或滑落'
            else: failure='其他：'+str(result.get('failure_code'))
            result.update(level=level,target=target,seed=seed,method=method,affected=neighbors.affected(),failure=failure,initial_overlap_mm=neighbors.initial_overlap_mm)
            # First observed success/failure plus a distinct second seed for all-fail levels.
            slot=(level,result['success']); existing=slots.setdefault(slot,[])
            if len(existing)<2 or (p is not None and not any(json.loads(a.read_text())['detections'] for a in existing)):
                box=[] if p is None else [dict(bbox=p['bbox'],label=target,selected=True)]
                if box and 'confidence' in p: box[0]['score']=p['confidence']
                clip=cap.finish(result,image,box); archive=folder/'clip.json'; store(archive,clip); existing.append(archive)
            store(folder/'result.json',result); results.append(result)
            print('pick',seed,result['success'],failure,flush=True)
        finally: cam.close(); sim.close()
    store(out/'results.json',results)
    for level in dict.fromkeys(r['level'] for r in rows):
        succ=slots.get((level,True),[]); fail=slots.get((level,False),[])
        def visible_box(path): return bool(json.loads(path.read_text())['detections'])
        succ.sort(key=visible_box,reverse=True); fail.sort(key=visible_box,reverse=True)
        chosen=[succ[0],fail[0]] if succ and fail else (succ or fail)[:2]
        write_page([json.loads(p.read_text()) for p in chosen],out/(level+'.html'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('out',type=Path); execute(ap.parse_args().out)
