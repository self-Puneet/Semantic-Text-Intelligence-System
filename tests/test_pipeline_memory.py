"""End-to-end pipeline logic with an in-memory System (no Postgres, no model)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import HashEmbedder  # noqa: E402
from sti.config import SystemConfig  # noqa: E402
from sti.models import IngestError  # noqa: E402
from sti.pipeline import System  # noqa: E402

QUANTUM = ("Quantum error correction protects fragile qubits from decoherence. Surface codes arrange physical qubits on a "
           "lattice and measure stabilizers repeatedly to detect errors without disturbing the encoded information. "
           "Threshold theorems show that arbitrarily long computations become possible when physical error rates are low enough.")
ROBOT = ("Legged robots learn locomotion policies in simulation and transfer them to hardware. Reinforcement learning with "
         "domain randomisation helps bridge the gap between simulated physics and real terrain, letting quadrupeds walk on "
         "slippery and uneven ground without manual tuning of the controller.")
COOK = ("To bake sourdough bread, feed the starter, mix flour with water and salt, fold the dough several times, and let it "
        "rise slowly overnight before baking in a very hot dutch oven until the crust turns deep golden brown.")


@pytest.fixture()
def sys_mem():
    cfg = SystemConfig()
    cfg.index.use_reranker = False
    s = System(cfg, embedder=HashEmbedder(), store=None)
    for i, (t, title) in enumerate([(QUANTUM, "Surface codes"), (ROBOT, "Legged locomotion"), (COOK, "Sourdough")]):
        s.ingest_document("t", t, title=title, external_id=f"e{i}")
    return s


def test_search_finds_the_right_document(sys_mem):
    r = sys_mem.search("t", "stabilizer measurements for qubits error correction", top_k=3)
    assert r[0]["title"] == "Surface codes"
    r = sys_mem.search("t", "quadruped walking terrain reinforcement learning", top_k=3)
    assert r[0]["title"] == "Legged locomotion"


def test_exact_duplicate_is_linked_not_indexed(sys_mem):
    before = len(sys_mem.get_tenant("t").chunks)
    res = sys_mem.ingest_document("t", QUANTUM, title="copy")
    assert res.document.duplicate_of is not None
    assert len(sys_mem.get_tenant("t").chunks) == before
    titles = [r["title"] for r in sys_mem.search("t", "surface codes qubits", top_k=5)]
    assert "copy" not in titles


def test_near_duplicate_with_cosmetic_edits_is_detected(sys_mem):
    edited = QUANTUM.upper().replace(".", "!") + " (reposted)"
    res = sys_mem.ingest_document("t", edited, title="repost")
    assert res.document.duplicate_of is not None


@pytest.mark.parametrize("text,code", [("", "empty"), ("   \n ", "empty"), ("hi there", "too_short"),
                                       ("El aprendizaje automático es una rama de la inteligencia artificial que permite a las computadoras aprender patrones a partir de datos sin ser programadas.", "unsupported_language")])
def test_bad_input_is_rejected_with_a_code(sys_mem, text, code):
    with pytest.raises(IngestError) as e:
        sys_mem.ingest_document("t", text)
    assert e.value.code == code


def test_html_input_is_cleaned(sys_mem):
    res = sys_mem.ingest_document("t", "<div><h2>Gardening</h2><p>Tomato plants need <b>full sun</b>, regular watering and support "
                                       "stakes as they grow tall. Visit https://example.org now!</p></div>", title="Tomatoes")
    assert "<" not in res.document.text and "https" not in res.document.text


def test_delete_removes_from_results(sys_mem):
    t = sys_mem.get_tenant("t")
    doc_id = t.external_ids["e0"]
    assert sys_mem.delete_document("t", doc_id)["deleted"]
    assert all(r["document_id"] != doc_id for r in sys_mem.search("t", "surface codes qubits", top_k=5))


def test_update_by_external_id_replaces_in_place(sys_mem):
    t = sys_mem.get_tenant("t")
    old = t.external_ids["e2"]
    res = sys_mem.ingest_document("t", ROBOT + " Updated results show faster learning.", title="Sourdough v2", external_id="e2")
    assert res.replaced and t.external_ids["e2"] == old
    assert t.documents[old].title == "Sourdough v2"


def test_hidden_documents_never_return_to_the_feed(sys_mem):
    t = sys_mem.get_tenant("t")
    d0, d1 = t.external_ids["e0"], t.external_ids["e1"]
    sys_mem.record_event("t", "u1", "save", d0)
    sys_mem.record_event("t", "u1", "hide", d1)
    feed = sys_mem.feed("t", "u1", top_k=5)["results"]
    ids = {r["document_id"] for r in feed}
    assert d1 not in ids and d0 not in ids       # hidden + already-saved are excluded


def test_cold_start_feed_still_returns_items(sys_mem):
    out = sys_mem.feed("t", "brand-new-user", top_k=3)
    assert out["results"]


def test_outlier_documents_are_never_recommended(sys_mem):
    t = sys_mem.get_tenant("t")
    cook = t.documents[t.external_ids["e2"]]
    cook.is_outlier = True
    cold = {r["document_id"] for r in sys_mem.feed("t", "brand-new-user", top_k=5)["results"]}
    assert cook.id not in cold
    sys_mem.record_event("t", "u2", "save", t.external_ids["e0"])
    warm = {r["document_id"] for r in sys_mem.feed("t", "u2", top_k=5)["results"]}
    assert cook.id not in warm
    # ...but it stays searchable on its own subject
    assert sys_mem.search("t", "sourdough starter flour dough", top_k=1)[0]["document_id"] == cook.id
