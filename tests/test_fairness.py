
from fitsm.fairness import disparate_impact
import numpy as np

def test_disparate_impact():
    y_true = np.array([0,1,0,1])
    y_pred = np.array([0.2,0.8,0.6,0.9])
    s = np.array([0,1,0,1])
    di = disparate_impact(y_true, y_pred, s)
    assert di > 0
