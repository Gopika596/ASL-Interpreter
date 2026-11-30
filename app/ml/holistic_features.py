"""Shared train/server pipeline: 2-second raw window -> 30 x 146 features.

Local hand z is wrist-relative; it is never treated as torso-relative depth.
Absolute wrist x/y and their velocity retain location/motion information.
"""
import numpy as np
VERSION='holistic146-v2'

def sequence_features(frames):
    if not 2<=len(frames)<=300: raise ValueError('Need 2..300 timestamped frames')
    if any(not isinstance(f,dict) for f in frames):raise ValueError('Frames must be objects')
    ts=np.array([f['ts'] for f in frames],dtype=float)
    if not np.isfinite(ts).all() or np.any(np.diff(ts)<=0):raise ValueError('Timestamps must increase')
    grid=np.linspace(ts[-1]-2000,ts[-1],30)
    rows=[];previous=None;previous_masks=[False,False]
    for t in grid:
        i=int(np.argmin(abs(ts-t)));f=frames[i]
        if abs(ts[i]-t)>125:
            rows.append(np.zeros(146));previous=None;continue
        aspect=float(f.get('aspect',1.0))
        if not np.isfinite(aspect) or not .2<=aspect<=5:raise ValueError('Invalid video aspect')
        unit=np.array([aspect,1,aspect])
        pose=np.asarray(f.get('pose',[]),dtype=float)
        if pose.shape==(3,3):pose=pose*unit
        valid_pose=pose.shape==(3,3) and np.isfinite(pose).all()
        if valid_pose:
            origin=(pose[1]+pose[2])/2;scale=np.linalg.norm(pose[1,:2]-pose[2,:2])
            valid_pose=scale>.02
        if not valid_pose:origin=np.array([.5,.5,0]);scale=1.
        locals=[];wrists=[];masks=[]
        for side in ('left','right'):
            p=np.asarray(f.get(side,[]),dtype=float)
            if p.shape==(21,3):p=p*unit
            present=p.shape==(21,3) and np.isfinite(p).all() and np.any(p)
            palm=np.linalg.norm(p[9]-p[0]) if present else 0
            present=present and palm>1e-6
            locals.extend(((p-p[0])/palm).ravel() if present else np.zeros(63))
            wrists.extend((p[0,:2]-origin[:2])/scale if present and valid_pose else [0,0])
            masks.append(float(present))
        body=((pose-origin)/scale).ravel() if valid_pose else np.zeros(9)
        # Position/velocity is absent when torso tracking is missing.
        w=np.array(wrists);velocity=(w-previous)*14.5 if previous is not None else np.zeros(4)
        for k,present in enumerate(masks):
            if not present or not previous_masks[k]:velocity[k*2:k*2+2]=0
        previous=w if valid_pose else None
        previous_masks=masks
        rows.append(np.r_[locals,w,body,masks,float(valid_pose),velocity])
    x=np.asarray(rows,dtype=np.float32)
    # Identical fixed-grid smoothing for offline and live requests, no extra browser EMA.
    for i in range(1,30):
        for a,b,m in [(0,63,139),(63,126,140)]:
            if x[i,m] and x[i-1,m]:x[i,a:b]=.45*x[i,a:b]+.55*x[i-1,a:b]
    if x.shape!=(30,146) or not np.isfinite(x).all():raise ValueError('Invalid holistic features')
    return np.clip(x,-20,20)
