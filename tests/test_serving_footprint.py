"""The serving path must stay free of PyTorch.

Inference is a dot product against saved NumPy arrays: nothing in the API needs a
training framework. ``build_model`` imports LightGCN lazily to keep it that way, but
nothing enforces it, and moving that import to the top of ``models/__init__.py`` would
silently add about 2 GB to the deployed image and push it out of the free tier.

Part D owns the deployment, so Part D owns the guard.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap


def test_the_api_imports_without_torch():
    """Import the API with torch blocked at the loader, as a cold Lambda would."""
    code = textwrap.dedent("""
        import sys

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError(f"the serving path must not import {name}")
                return None

        sys.meta_path.insert(0, Blocker())
        from archetyperec.serving.api import create_app   # noqa: F401
        from archetyperec.serving.artifacts import ServingModel   # noqa: F401
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, (
        "importing the serving API pulled in torch:\n" + result.stderr)


def test_building_a_lightgcn_still_works():
    """The laziness must not have been achieved by breaking the model registry."""
    from archetyperec.config import ModelConfig
    from archetyperec.models import build_model

    assert build_model(ModelConfig(name="lightgcn")) is not None
