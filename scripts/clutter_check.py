"""Minimal end-to-end camera/label isolation check, including the native contact defaults."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from clutter_scene import CALIB, LEVELS, Camera, create
from clutter_vision import vlm_pose


def check(root):
    counts=[]
    for level,seed in zip(LEVELS,(148000,149000,150000)):
        layout=create(level,'pen',seed); cam=Camera(layout.sim); model=layout.sim.model
        try:
            rgb,depth=cam.capture(); mask=np.isin(cam.labels(),layout.groups['pen']); from_disk=np.load(root/str(seed)/'score-only.npz')['mask']
            assert np.array_equal(mask,from_disk) and np.array_equal(depth,np.load(root/str(seed)/'depth.npy'))
            # Compare all free-object contacts to SU-121's table defaults, not to modified per-item values.
            for i in np.concatenate(list(layout.groups.values())):
                assert model.geom_condim[i]==4 and model.geom_contype[i]==model.geom_conaffinity[i]==1
                np.testing.assert_allclose(model.geom_friction[i],[1.2,.01,.001]); np.testing.assert_allclose(model.geom_solref[i],[.02,1.]); np.testing.assert_allclose(model.geom_solimp[i],[.9,.95,.001,.5,2.])
            counts.append((level,seed,len(layout.groups),int(mask.sum())))
            # Exercise one *recorded* VLM reply against actual RGB-D (no model call/no oracle seed).
            if level=='sparse':
                record=json.loads((root/str(seed)/'sol.json').read_text()); pose=vlm_pose('pen',rgb,depth,CALIB,record['reply']); u,v=pose['pixel']; assert mask[v,u]
                point=pose['xyz']; z=depth[v,u]; np.testing.assert_allclose(point[:2],[CALIB['eye'][0]+(u-CALIB['cx'])*z/CALIB['fx'],CALIB['eye'][1]-(v-CALIB['cy'])*z/CALIB['fy']],atol=.001)
        finally: cam.close(); layout.sim.close()
    print('reproduced RGB-D depth/labels and native contact defaults:',counts)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__); args.add_argument('artifacts',type=Path); check(args.parse_args().artifacts)
