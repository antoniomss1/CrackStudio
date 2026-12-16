"""Teste de fumaça da interface com o AppTest do Streamlit."""
import pathlib

from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_app_starts():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "CrackLab"


def test_pages_without_image():
    for page in ("processamento.py", "comparacao.py", "experimentos.py", "sobre.py"):
        at = AppTest.from_file(str(ROOT / "interface" / page), default_timeout=30).run()
        assert not at.exception, page


def _stages_script():
    import sys
    sys.path.insert(0, ".")
    from cracklab import registry
    from interface import widgets
    from tests.test_equivalence import synthetic
    img = synthetic(0)
    for name in ("pcrm", "pcrm_adapted"):
        widgets.show_stages(registry.run_preset(img, name), img)


def test_pcrm_stages_render():
    at = AppTest.from_function(_stages_script, default_timeout=30).run()
    assert not at.exception
    assert len(at.dataframe) == 2
