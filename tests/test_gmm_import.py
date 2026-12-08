import sys
from types import SimpleNamespace

import numpy as np
import pytest

from flekspy.amrex.particle_data import AMReXParticle


class _FakeParticle(AMReXParticle):
    """Minimal AMReXParticle that skips file parsing."""

    def __init__(self):
        self._idata = np.empty((3, 0), dtype=np.int32)
        self._rdata = np.array([[1.0], [2.0], [3.0]])
        self.header = SimpleNamespace(real_component_names=["x"])

def test_amrexparticle_import_without_sklearn():
    """Importing flekspy must work in a fresh process without scikit-learn."""
    import subprocess

    script = (
        "import sys\n"
        "sys.modules['sklearn'] = None\n"
        "sys.modules['sklearn.mixture'] = None\n"
        "from flekspy.amrex.particle_data import AMReXParticle\n"
        "import flekspy.util.gmm\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr    

def test_fit_gmm_without_sklearn_raises_helpful_error(monkeypatch):
    # A None entry in sys.modules makes `import sklearn...` raise ImportError
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.mixture", None)

    particle = _FakeParticle()
    with pytest.raises(ImportError, match=r"flekspy\[ml\]"):
        particle.fit_gmm(n_components=1, variables=["x"])