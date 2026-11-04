"""Tab 5: user model. Long-term multi-interest vectors, session vector,
topic affinity, all updated instantly with time decay; per-tenant (profiles
never shared across tenants, tab 5 "Privacy").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .config import PersonalizationConfig

EVENT_WEIGHTS = {
    "save": 3.0,
    "like": 3.0,
    "share": 3.0,
    "long_dwell": 2.0,
    "click": 1.0,
    "view": 1.0,
    "search_query": 0.5,
    "quick_bounce": -0.5,
    "hide": -2.0,
    "not_interested": -2.0,
}


def decay(delta_seconds: float, half_life_seconds: float) -> float:
    if half_life_seconds <= 0:
        return 1.0
    # A negative delta means this update is earlier than the last one this
    # signal saw (events applied out of chronological order, or two events
    # at ~the same instant racing). Decay shouldn't run backwards -- that
    # would blow 2**x up without bound for a sufficiently stale negative
    # delta (observed: OverflowError from a ~45-day-negative delta against
    # the 30-minute session half-life). Treat "not yet due to decay" as no
    # decay rather than growth.
    delta_seconds = max(0.0, delta_seconds)
    return 2.0 ** (-delta_seconds / half_life_seconds)


@dataclass
class Interest:
    vector: np.ndarray
    mass: float = 0.0
    last_update: float = 0.0  # epoch seconds


@dataclass
class UserProfile:
    user_id: str
    tenant_id: str
    interests: list[Interest] = field(default_factory=list)
    session_vector: np.ndarray | None = None
    session_last_update: float = 0.0
    topic_affinity: dict[str, float] = field(default_factory=dict)
    topic_affinity_last_update: dict[str, float] = field(default_factory=dict)
    followed_topics: set[str] = field(default_factory=set)
    total_positive_mass: float = 0.0

    def _decay_interests(self, now: float, cfg: PersonalizationConfig) -> None:
        half_life = cfg.interest_half_life_days * 86400
        for interest in self.interests:
            dt = now - interest.last_update
            if dt <= 0:
                continue
            factor = decay(dt, half_life)
            interest.vector = interest.vector * factor
            interest.mass *= factor
            interest.last_update = now
        self.interests = [i for i in self.interests if i.mass > 1e-3]

    def apply_event(
        self,
        event_type: str,
        item_embedding: np.ndarray,
        item_topic_weights: dict[str, float],
        now: float,
        cfg: PersonalizationConfig,
    ) -> None:
        a = EVENT_WEIGHTS.get(event_type, 0.0)
        if a == 0.0:
            return

        self._decay_interests(now, cfg)

        if a > 0:
            self.total_positive_mass += a

        if not self.interests:
            if a > 0:
                self.interests.append(Interest(vector=item_embedding.copy(), mass=a, last_update=now))
        else:
            sims = [float(np.dot(i.vector, item_embedding)) for i in self.interests]
            best_idx = int(np.argmax(sims))
            best_sim = sims[best_idx]

            if a > 0 and (best_sim >= cfg.new_interest_threshold or len(self.interests) >= cfg.max_interests):
                target = self.interests[best_idx]
                updated = target.vector + a * item_embedding
                norm = np.linalg.norm(updated)
                target.vector = updated / norm if norm > 0 else updated
                target.mass += a
                target.last_update = now
            elif a > 0:
                self.interests.append(Interest(vector=item_embedding.copy(), mass=a, last_update=now))
            elif a < 0 and best_sim >= cfg.new_interest_threshold:
                target = self.interests[best_idx]
                updated = target.vector + a * item_embedding  # a is negative
                norm = np.linalg.norm(updated)
                if norm > 0:
                    target.vector = updated / norm
                target.mass = max(0.0, target.mass + a)

        # session vector: short half-life, reacts within a session
        half_life_sec = cfg.session_half_life_minutes * 60
        if self.session_vector is None:
            self.session_vector = item_embedding.copy() if a != 0 else None
        else:
            dt = now - self.session_last_update
            factor = decay(dt, half_life_sec)
            updated = factor * self.session_vector + a * item_embedding
            norm = np.linalg.norm(updated)
            self.session_vector = updated / norm if norm > 0 else updated
        self.session_last_update = now

        # topic affinity
        half_life_long = cfg.interest_half_life_days * 86400
        touched = set(item_topic_weights) | set(self.topic_affinity)
        for topic_id in touched:
            last = self.topic_affinity_last_update.get(topic_id, now)
            dt = now - last
            factor = decay(dt, half_life_long)
            current = self.topic_affinity.get(topic_id, 0.0) * factor
            current = max(0.0, current + a * item_topic_weights.get(topic_id, 0.0))
            self.topic_affinity[topic_id] = current
            self.topic_affinity_last_update[topic_id] = now

        for topic_id in self.followed_topics:
            if self.topic_affinity:
                floor = max(self.topic_affinity.values())
                self.topic_affinity[topic_id] = max(self.topic_affinity.get(topic_id, 0.0), floor)

    def follow_topic(self, topic_id: str) -> None:
        self.followed_topics.add(topic_id)

    def score(
        self, item_embedding: np.ndarray, item_topic_weights: dict[str, float], cfg: PersonalizationConfig
    ) -> float:
        interest_term = 0.0
        if self.interests:
            max_mass = max(i.mass for i in self.interests) or 1.0
            interest_term = max(
                float(np.dot(i.vector, item_embedding)) * (i.mass / max_mass) for i in self.interests
            )

        affinity_term = 0.0
        if self.topic_affinity:
            max_affinity = max(self.topic_affinity.values()) or 1.0
            affinity_term = sum(
                self.topic_affinity.get(k, 0.0) * w for k, w in item_topic_weights.items()
            ) / max_affinity

        session_term = 0.0
        if self.session_vector is not None:
            session_term = float(np.dot(self.session_vector, item_embedding))

        return cfg.alpha_interest * interest_term + cfg.beta_affinity * affinity_term + cfg.gamma_session * session_term

    def cold_start_blend(self, personal_score: float, fallback_score: float, cfg: PersonalizationConfig) -> float:
        n = self.total_positive_mass
        n0 = cfg.cold_start_n0
        w = n / (n + n0) if (n + n0) > 0 else 0.0
        return w * personal_score + (1 - w) * fallback_score


@dataclass
class TenantUserStore:
    tenant_id: str
    profiles: dict[str, UserProfile] = field(default_factory=dict)

    def get_or_create(self, user_id: str) -> UserProfile:
        if user_id not in self.profiles:
            self.profiles[user_id] = UserProfile(user_id=user_id, tenant_id=self.tenant_id)
        return self.profiles[user_id]

    def delete_user(self, user_id: str) -> None:
        self.profiles.pop(user_id, None)


def now_epoch() -> float:
    return datetime.now(timezone.utc).timestamp()
