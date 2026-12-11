from pathlib import Path

from parte2.src.data import strip_star_title


def test_strip_star_title_removes_auto_prefix():
    assert strip_star_title("Five Stars. Great cable!") == "Great cable!"
    assert strip_star_title("One Star. Battery died") == "Battery died"
    assert strip_star_title("Works great") == "Works great"


def test_streamlit_compat_wrapper_targets_app():
    wrapper = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    content = wrapper.read_text(encoding="utf-8")
    assert "runpy.run_path" in content
    assert "app" in content
