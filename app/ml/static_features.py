"""Versioned static geometry shared with frontend/js/static_classifier.js."""
import numpy as np

VERSION = 'worldhand81-v2'
FINGERS = [(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)]

def features(points, handedness):
    p=np.asarray(points,dtype=np.float64)
    if p.shape!=(21,3) or not np.isfinite(p).all(): raise ValueError('Invalid landmarks')
    scale=np.linalg.norm(p[9]-p[0])
    if scale<1e-6: raise ValueError('Degenerate hand')
    p=(p-p[0])/scale
    if handedness=='Left': p[:,0]*=-1
    out=list(p.ravel())
    for finger in FINGERS:
        for a,b,c in (finger[:3],finger[1:]):
            u,v=p[b]-p[a],p[c]-p[b]
            out.append(float(np.clip(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-9),-1,1)))
    tips=[4,8,12,16,20]
    out.extend(float(np.linalg.norm(p[a]-p[b])) for i,a in enumerate(tips) for b in tips[i+1:])
    return np.asarray(out,dtype=np.float32)
