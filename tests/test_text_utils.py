import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.text_utils import analysis_text, clean_markup, detect_language, normalize_text, parse_blocks


def test_html_is_reduced_to_text_with_headings():
    raw = "<h2>Cost</h2><p>Quadratic&nbsp;compute. <a href='https://x.io/a'>link</a> https://spam.example/x \U0001F680</p><script>evil()</script>"
    t = normalize_text(clean_markup(raw))
    assert "evil" not in t and "https://" not in t and "<" not in t
    assert t.startswith("## Cost")
    assert "Quadratic compute." in t


def test_blocks_carry_heading_path_and_headings_are_not_body():
    blocks = parse_blocks("# A\n\nintro text\n\n## B\n\nbody text")
    assert [b.section for b in blocks] == ["A", "A > B"]
    assert all("#" not in b.text for b in blocks)


def test_language_detection():
    assert detect_language("We study the problem of learning representations of text and images that are used in the model.")[0] == "en"
    assert detect_language("El aprendizaje automático es una rama de la inteligencia artificial que permite a las computadoras aprender patrones")[0] == "other"
    assert detect_language("机器学习是人工智能的一个分支它使计算机能够从数据中学习模式而无需明确编程")[0] == "other"


def test_analysis_text_ignores_cosmetics():
    assert analysis_text("Hello,  WORLD!!") == analysis_text("hello world")


def test_query_looks_foreign():
    from sti.text_utils import query_looks_foreign

    assert query_looks_foreign("aprendizaje automático para imágenes médicas")
    assert query_looks_foreign("como hacer una paella tradicional")
    assert query_looks_foreign("機械学習の論文")
    assert not query_looks_foreign("machine learning for medical images")
    assert not query_looks_foreign("RLHF")
    assert not query_looks_foreign("transformers")
