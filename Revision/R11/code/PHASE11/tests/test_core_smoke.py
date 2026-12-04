"""Offline mathematics and safety checks; not a test of actual clinical EEG execution."""
import sys,tempfile,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from importlib import import_module
from r09_core import parse_channels

b=import_module('01_extended_baselines')
cal=import_module('03_calibration_and_fusion')
X=np.random.default_rng(1).normal(size=(8,19,128)).astype('float32')
a,r=b.features(X)
assert a.ndim==1 and r.ndim==1 and len(r)==19*20//2
assert np.isfinite(a).all() and np.isfinite(r).all()
assert cal.ece(np.array([0,1]),np.array([.2,.8]))>=0
assert parse_channels('T3,Cz,T4')==['T7','Cz','T8']
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'x.npz';p.parent.mkdir(exist_ok=True)
 np.savez(p,spectral=a,riemann=r)
 assert np.load(p)['spectral'].shape==a.shape
print('PASS: feature extraction, channel aliasing and calibration smoke')
