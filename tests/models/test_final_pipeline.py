import numpy as np, torch, pytest
from src.final.data import capped, FEATURES
from src.final.models import *

@pytest.fixture(scope="module")
def mon(): return capped("monitor", 100)

@pytest.mark.parametrize("kind", ["quantile", "log"])
def test_roundtrip(mon, kind):
    x, _ = mon; r = Representation(kind).fit(x); d = typed(r.decode(r.encode(x)).numpy())
    err = np.abs(np.arcsinh(d) - np.arcsinh(x.astype(float))); assert np.median(err) < 1e-3 and np.quantile(err, .95) < .1

def test_penalties_vanish_on_real_and_detect_errors(mon):
    a = torch.tensor(np.arcsinh(mon[0].astype(np.float64))); p = penalties(a); assert all(v < 5e-3 for v in p.values()), p
    b = a.flip(1); q = penalties(b); assert q["min_moy_max"] > .05 and q["totaux"] > .05
    v = torch.sinh(a); v[:, INTEGER] += .5; q = penalties(torch.asinh(v)); assert q["entiers"] > .1 and q["drapeaux"] > .1

@pytest.mark.parametrize("G,C", [(MLPGenerator, MLPCritic), (CNNGenerator, CNNCritic)])
def test_shapes_and_gradients(mon, G, C):
    g, c = G(), C(); y = torch.arange(12); r = Representation().fit(mon[0]); f = g(torch.randn(12, g.z), y); assert f.shape == (12, 61)
    (c(f, y).mean() + sum(penalties(r.decode_asinh(f)).values())).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
