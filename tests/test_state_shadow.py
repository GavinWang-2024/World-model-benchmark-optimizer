import ast
from pathlib import Path


def test_shadow_script_is_well_formed_and_uses_the_pre_set_window():
    src = Path(__file__).resolve().parents[1].joinpath("scripts", "state_shadow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SIGNALS" for t in n.targets) for n in ast.walk(tree))
    assert 'default=5' in src and '"shadow_state"' in src and '"shadow_frame"' in src
