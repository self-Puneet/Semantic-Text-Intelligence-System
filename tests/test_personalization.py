"""Tab 5 tests: multi-interest tracking, session vector, topic affinity,
cold start blending, per-tenant isolation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import PersonalizationConfig
from sti.embeddings import DeterministicFakeEmbedder
from sti.personalization import TenantUserStore, UserProfile


@pytest.fixture
def embedder():
    return DeterministicFakeEmbedder(dimension=32)


@pytest.fixture
def cfg():
    return PersonalizationConfig(max_interests=4, new_interest_threshold=0.3)


def test_single_positive_event_creates_interest(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    emb = embedder.embed_passages(["an article about hiking trails in the mountains"])[0]
    profile.apply_event("save", emb, {"topic-outdoors": 1.0}, now=1000.0, cfg=cfg)
    assert len(profile.interests) == 1
    assert profile.interests[0].mass == pytest.approx(3.0)


def test_dissimilar_events_create_separate_interests(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    hiking = embedder.embed_passages(["hiking trail backpacking mountains wilderness"])[0]
    finance = embedder.embed_passages(["stock market quarterly earnings report investment"])[0]
    profile.apply_event("save", hiking, {}, now=1000.0, cfg=cfg)
    profile.apply_event("save", finance, {}, now=1001.0, cfg=cfg)
    assert len(profile.interests) == 2


def test_similar_events_merge_into_same_interest(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    a = embedder.embed_passages(["hiking trail backpacking mountains wilderness"])[0]
    b = embedder.embed_passages(["hiking trail backpacking mountains wilderness terrain"])[0]
    profile.apply_event("save", a, {}, now=1000.0, cfg=cfg)
    profile.apply_event("save", b, {}, now=1001.0, cfg=cfg)
    assert len(profile.interests) == 1
    assert profile.interests[0].mass > 3.0


def test_negative_event_reduces_mass_without_erasing_strong_interest(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    cooking = embedder.embed_passages(["recipe for roasting vegetables with olive oil"])[0]
    for i in range(5):
        profile.apply_event("save", cooking, {}, now=1000.0 + i, cfg=cfg)
    mass_before = profile.interests[0].mass
    profile.apply_event("hide", cooking, {}, now=1010.0, cfg=cfg)
    assert profile.interests  # not erased
    assert profile.interests[0].mass < mass_before


def test_interest_decays_over_time(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    emb = embedder.embed_passages(["an article about hiking trails"])[0]
    profile.apply_event("save", emb, {}, now=0.0, cfg=cfg)
    mass_fresh = profile.interests[0].mass
    # Force a decay check far in the future (90 days ~ 3 half-lives)
    profile._decay_interests(now=90 * 86400, cfg=cfg)
    assert profile.interests == [] or profile.interests[0].mass < mass_fresh / 4


def test_out_of_order_events_do_not_overflow_decay(embedder, cfg):
    """Regression test: applying an event with an EARLIER timestamp than
    the profile's last update (events arriving/replayed out of order) used
    to overflow 2**x in decay() because delta_seconds went very negative.
    Found via the two-tenant demo builder generating independently random
    (non-chronological) event timestamps for the same user."""
    profile = UserProfile(user_id="u1", tenant_id="t1")
    emb = embedder.embed_passages(["an article about hiking trails"])[0]
    profile.apply_event("save", emb, {}, now=5_000_000.0, cfg=cfg)  # "recent" event first
    profile.apply_event("click", emb, {}, now=0.0, cfg=cfg)  # then a much earlier one arrives
    assert profile.interests  # must not raise OverflowError


def test_session_vector_reacts_within_session(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    emb = embedder.embed_passages(["breaking news about a solar storm"])[0]
    profile.apply_event("click", emb, {}, now=1000.0, cfg=cfg)
    assert profile.session_vector is not None
    assert abs(np.linalg.norm(profile.session_vector) - 1.0) < 1e-5


def test_topic_affinity_accumulates_and_decays(cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    emb = np.ones(8) / np.sqrt(8)
    profile.apply_event("save", emb, {"topic-x": 1.0}, now=0.0, cfg=cfg)
    assert profile.topic_affinity["topic-x"] > 0
    first = profile.topic_affinity["topic-x"]
    profile.apply_event("save", emb, {"topic-x": 1.0}, now=30 * 86400, cfg=cfg)  # one half-life later
    # decayed first contribution (~half) plus a fresh one
    assert profile.topic_affinity["topic-x"] < first * 2


def test_followed_topic_has_floor():
    profile = UserProfile(user_id="u1", tenant_id="t1")
    cfg = PersonalizationConfig()
    emb = np.ones(8) / np.sqrt(8)
    profile.apply_event("save", emb, {"topic-a": 1.0}, now=0.0, cfg=cfg)
    profile.follow_topic("topic-b")
    profile.apply_event("save", emb, {"topic-a": 0.1}, now=1.0, cfg=cfg)
    assert profile.topic_affinity.get("topic-b", 0) >= profile.topic_affinity.get("topic-a", 0)


def test_score_rewards_matching_interest(embedder, cfg):
    profile = UserProfile(user_id="u1", tenant_id="t1")
    hiking = embedder.embed_passages(["hiking trail backpacking mountains wilderness"])[0]
    profile.apply_event("save", hiking, {"topic-outdoors": 1.0}, now=1000.0, cfg=cfg)
    unrelated = embedder.embed_passages(["quarterly tax filing deadlines for small businesses"])[0]
    score_match = profile.score(hiking, {"topic-outdoors": 1.0}, cfg)
    score_other = profile.score(unrelated, {}, cfg)
    assert score_match > score_other


def test_cold_start_blend_favors_fallback_for_new_user():
    profile = UserProfile(user_id="new", tenant_id="t1")
    cfg = PersonalizationConfig(cold_start_n0=5.0)
    blended = profile.cold_start_blend(personal_score=1.0, fallback_score=0.0, cfg=cfg)
    assert blended == pytest.approx(0.0)  # n=0, no personal signal yet


def test_cold_start_blend_favors_personal_for_established_user():
    profile = UserProfile(user_id="est", tenant_id="t1")
    profile.total_positive_mass = 100.0
    cfg = PersonalizationConfig(cold_start_n0=5.0)
    blended = profile.cold_start_blend(personal_score=1.0, fallback_score=0.0, cfg=cfg)
    assert blended > 0.9


def test_tenant_user_store_isolated_per_tenant():
    store_a = TenantUserStore(tenant_id="tenant-a")
    store_b = TenantUserStore(tenant_id="tenant-b")
    profile_a = store_a.get_or_create("same-user-id")
    profile_b = store_b.get_or_create("same-user-id")
    assert profile_a is not profile_b
    assert profile_a.tenant_id == "tenant-a"
    assert profile_b.tenant_id == "tenant-b"


def test_delete_user_removes_profile():
    store = TenantUserStore(tenant_id="tenant-a")
    store.get_or_create("u1")
    assert "u1" in store.profiles
    store.delete_user("u1")
    assert "u1" not in store.profiles


def test_max_interests_cap_forces_merge_into_existing(embedder):
    cfg = PersonalizationConfig(max_interests=2, new_interest_threshold=0.99)
    profile = UserProfile(user_id="u1", tenant_id="t1")
    topics = [
        "hiking trail backpacking mountains",
        "stock market investment report",
        "recipe for roasting vegetables",
    ]
    for i, t in enumerate(topics):
        emb = embedder.embed_passages([t])[0]
        profile.apply_event("save", emb, {}, now=1000.0 + i, cfg=cfg)
    assert len(profile.interests) <= cfg.max_interests
