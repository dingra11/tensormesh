import numpy as np
import pytest
from engine import train

def test_convergence_and_consistency():
    r=train(3,12)
    assert len(r['history'])==12
    assert r['history'][-1]['loss'] < r['history'][0]['loss']*.1
    assert np.allclose(r['weights'],np.arange(1,9)/8,atol=.15)
def test_single():
    assert len(train(1,3)['history'])==3
def test_failure():
    with pytest.raises(RuntimeError,match='injected'): train(2,5,fail_rank=1)
def test_validation():
    with pytest.raises(ValueError): train(0,1)
