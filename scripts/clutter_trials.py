"""Render the fixed cohort, benchmark detectors on identical frames, then execute one blind pick."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import time
from pathlib import Path
from urllib import request

import cv2
import mujoco as mj
import numpy as np
from clutter_scene import CALIB, LEVELS, TOOLS, Camera, create


def trials():
    for level_index,level in enumerate(LEVELS):
        for tool_index,target in enumerate(TOOLS):
            for rep in range(5):
                seed=148000+level_index*1000+tool_index*10+rep
                yield level,target,seed


def store(path, value):
    with path.open('x',encoding='utf8') as f: json.dump(value,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def png(rgb):
    ok,buf=cv2.imencode('.png',rgb[:,:,::-1]); assert ok
    return buf.tobytes()


def ground_truth(layout, cam):
    labels=cam.labels(); ids=layout.groups[layout.target]
    d=layout.sim.data; g=layout.grips[0]; geom=d.geom(g.geom); R=geom.xmat.reshape(3,3)
    point=geom.xpos+R@g.offset; angle=math.atan2(R[1,0],R[0,0])+g.yaw_offset
    # For the circular tape all azimuths of the rim are equivalent; for the spool
    # all diameters are equivalent. Keep the reference center and physical radius.
    center=d.body('payload_red_tape').xpos if layout.target=='red_tape' else point
    mask=np.isin(labels,ids)
    return dict(point=point.tolist(),closing_yaw=angle,center=center.tolist(),visible_px=int(mask.sum())),mask


def save_frame(folder,level,target,seed,layout,cam):
    rgb,depth=cam.capture(); gt,mask=ground_truth(layout,cam); image=png(rgb)
    (folder/'camera.png').write_bytes(image); np.save(folder/'depth.npy',depth)
    np.savez_compressed(folder/'score-only.npz',mask=mask)
    store(folder/'scene.json',dict(level=level,target=target,seed=seed,objects=list(layout.groups),sha256=hashlib.sha256(image).hexdigest(),truth=gt))


def render(out, cohort):
    for level,target,seed in cohort:
        folder=out/str(seed); folder.mkdir()
        layout=create(level,target,seed); cam=Camera(layout.sim)
        try:
            save_frame(folder,level,target,seed,layout,cam)
        finally: cam.close(); layout.sim.close()
        print('render',seed,flush=True)


class Sol:
    def __init__(self,out): self.out=out

    def ask(self,target,image):
        from clutter_vision import vlm_prompt
        ledger=self.out/'sol-calls.jsonl'; count=len(ledger.read_text().splitlines()) if ledger.exists() else 0
        if count>=195: raise RuntimeError('approaching 200-call budget; stop')
        url=os.environ['DDC_VLM_BASE_URL'].rstrip('/')+'/chat/completions'
        if not url.startswith('https://sub.99.suyiiyii.top/'): raise ValueError('unexpected API origin')
        headers={'Authorization':'Bearer '+os.environ['DDC_VLM_API_KEY'],'Content-Type':'application/json'}
        image_url='data:image/png;base64,'+base64.b64encode(image).decode()
        payload={'model':'gpt-6.2-sol','messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':image_url}},{'type':'text','text':vlm_prompt(target)}]}]}
        req=request.Request(url,data=json.dumps(payload).encode(),headers=headers)
        with ledger.open('a') as f: print(json.dumps(dict(at=time.time(),target=target,sha256=hashlib.sha256(image).hexdigest())),file=f)
        start=time.perf_counter()
        with request.urlopen(req,timeout=120) as response: result=json.load(response)
        return dict(reply=result['choices'][0]['message']['content'],latency_ms=1000*(time.perf_counter()-start))


def sol_batch(out,cohort):
    model=Sol(out)
    for _,target,seed in cohort:
        folder=out/str(seed); path=folder/'sol.json'
        if not path.exists(): store(path,model.ask(target,(folder/'camera.png').read_bytes()))
        print('sol',seed,flush=True)


def pose(method,target,rgb,depth,record):
    from clutter_vision import vlm_pose,yolo_pose
    try:
        if method=='sol': return vlm_pose(target,rgb,depth,CALIB,record['reply'],record['latency_ms']),None
        return yolo_pose(target,rgb,depth,CALIB,record),None
    except ValueError as ex: return None,str(ex)


def score(target,p,truth,mask):
    if p is None: return dict(correct=False,error_mm=None,angle_deg=None)
    u,v=map(int,p['pixel']); correct=bool(0<=u<mask.shape[1] and 0<=v<mask.shape[0] and mask[v,u]); xy=np.array(p['xyz'][:2]); ref=np.array(truth['point'][:2]); center=np.array(truth['center'][:2]); angle=p['axis']; delta=xy-ref
    if target=='dupont_wire':
        points=np.asarray(truth['terminals'])
        index=np.argmin(np.linalg.norm(points[:,:2]-xy,axis=1))
        error=np.linalg.norm(xy-points[index,:2]); true_angle=points[index,2]
    elif target=='red_tape':
        radial=xy-center; error=abs(np.linalg.norm(radial)-np.linalg.norm(ref-center)); true_angle=math.atan2(radial[1],radial[0])
    else:
        error=np.linalg.norm(delta); true_angle=truth['closing_yaw']-math.pi/2
    da=math.degrees(abs((angle-true_angle+math.pi/2)%math.pi-math.pi/2)) if target!='solder_spool' else None
    return dict(correct=correct,error_mm=1000*error,angle_deg=da)


def benchmark(out,cohort,*,save=True):
    yolo={Path(row['image']).parent.name:row for row in map(json.loads,(out/'yolo.jsonl').read_text().splitlines())}
    results=[]
    for level,target,seed in cohort:
        f=out/str(seed); rgb=cv2.imread(str(f/'camera.png'))[:,:,::-1]; depth=np.load(f/'depth.npy'); meta=json.loads((f/'scene.json').read_text()); mask=np.load(f/'score-only.npz')['mask']; row=dict(level=level,target=target,seed=seed)
        if target=='dupont_wire':
            # Both identical black plugs are legitimate SU-121 grips. Rebuild this
            # seeded scorer separately; its alternate terminal never enters pose().
            layout=create(level,target,seed)
            try:
                terminals=[]
                for grip in layout.grips:
                    geom=layout.sim.data.geom(grip.geom); R=geom.xmat.reshape(3,3)
                    point=geom.xpos+R@grip.offset
                    terminals.append([*point[:2],math.atan2(R[1,0],R[0,0])+grip.yaw_offset-math.pi/2])
                meta['truth']['terminals']=terminals
            finally: layout.sim.close()
        for method,record in [('yolo',yolo[str(seed)]),('sol',json.loads((f/'sol.json').read_text()))]:
            start=time.perf_counter(); p,why=pose(method,target,rgb,depth,record)
            ms=record['latency_ms']+1000*(time.perf_counter()-start)
            row[method]=dict(pose=p,reason=why,latency_ms=ms,**score(target,p,meta['truth'],mask))
        results.append(row)
    if save: store(out/'comparison.json',results)
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('stage',choices=['render','sol','compare']); ap.add_argument('out',type=Path); ap.add_argument('--first',type=int); ap.add_argument('--start',type=int,default=0); args=ap.parse_args()
    cohort=list(trials())[args.start:][:args.first]; {'render':render,'sol':sol_batch,'compare':benchmark}[args.stage](args.out,cohort)
