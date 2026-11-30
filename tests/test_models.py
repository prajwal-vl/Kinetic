import numpy as np
import torch
from kinetic import angle, MODELS, WINDOW, FEATURES, assess

def test_angle():
    assert np.isclose(angle(np.array([1,0]),np.array([0,0]),np.array([0,1])),90)

def test_shapes():
    x=torch.rand(2,WINDOW,FEATURES)
    for task,n in [("exercise",3),("posture",2),("phase",4)]:
        assert MODELS[task]()(x).shape==(2,n)
    assert MODELS["anomaly"]()(x).shape==x.shape

def test_feedback():
    assert assess(np.zeros((WINDOW,FEATURES)),{})=={}
