"""Fill only invalid *starting layouts*, not failed detections or failed grasps.

Preserve original trials and the global request ledger. Replacement candidates
are screened for inter-object penetration before any detector sees the image.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from clutter_execute import Incidental, execute
from clutter_report import generate
from clutter_scene import Camera, create
from clutter_trials import benchmark, save_frame, sol_batch, store


def prepare(root,out):
    raw=json.loads((root/'results.json').read_text()); out.mkdir()
    (out/'sol-calls.jsonl').symlink_to('../sol-calls.jsonl')
    replacements={}; screened=[]
    for row in raw:
        seed=row['seed']; level,target=row['level'],row['target']
        if row['initial_overlap_mm']<1:
            (out/str(seed)).symlink_to('../'+str(seed),target_is_directory=True)
            continue
        for attempt in range(1,101):
            fresh=seed+attempt*10000; layout=create(level,target,fresh)
            try:
                depth=Incidental(layout).initial_overlap_mm
                screened.append(dict(original=seed,candidate=fresh,initial_overlap_mm=depth))
                if depth>=1: continue
                folder=out/str(fresh); folder.mkdir(); camera=Camera(layout.sim)
                try: save_frame(folder,level,target,fresh,layout,camera)
                finally: camera.close()
                replacements[str(seed)]=[level,target,fresh]; break
            finally: layout.sim.close()
        else: raise RuntimeError(f'No valid starting layout for slot {seed}')
    store(out/'sampling.json',dict(replacements=replacements,screened=screened,selection_source='../comparison.json',method=raw[0]['method']))
    print(f'{len(replacements)} initial layouts rejected; {len(screened)} replacement candidates screened',flush=True)


def complete(root,out):
    sample=json.loads((out/'sampling.json').read_text()); added=list(sample['replacements'].values())
    if added:
        if not (out/'yolo.jsonl').exists():
            # The local model is always isolated from the network. Do not give its subprocess the VLM key.
            env={k:v for k,v in os.environ.items() if k not in ('DDC_VLM_BASE_URL','DDC_VLM_API_KEY')}
            cmd=['unshare','-n','--',env['CLUTTER_YOLO_PYTHON'],'-B',str(Path(__file__).with_name('clutter_vision.py')),'--weights',env['CLUTTER_WEIGHTS'],'--output',str(out/'yolo.jsonl'),*[str(out/str(seed)/'camera.png') for _,_,seed in added]]
            subprocess.run(cmd,check=True,env=env)
        sol_batch(out,added)
    if not (out/'comparison.json').exists():
        extra={r['seed']:r for r in benchmark(out,added,save=False)} if added else {}
        rows=json.loads((root/'comparison.json').read_text())
        for i,row in enumerate(rows):
            if str(row['seed']) in sample['replacements']: rows[i]=extra[sample['replacements'][str(row['seed'])][2]]
        store(out/'comparison.json',rows)
    execute(out,method=sample['method']); generate(out,out/'report.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('root',type=Path); args=parser.parse_args()
    out=args.root/'qualified'
    if not (out/'sampling.json').exists(): prepare(args.root,out)
    complete(args.root,out)
