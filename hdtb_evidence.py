"""Frozen, causal high-order double-triangle evidence for CA-RGS.

The module deliberately does not implement a second anomaly detector.  It mines
bounded local motifs from the train graph and exposes three evidence signals
that CA-RGS may select on validation: relation incompatibility, temporal
surprise, and missing-fact support.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from tqdm import tqdm


FAMILIES = ("strict", "weak", "single_x", "single_y", "bind")


@dataclass(frozen=True)
class HDTBConfig:
    window: int = 180
    max_pair_events: int = 16
    max_incident_events: int = 64
    max_mediators: int = 24
    max_wings_per_mediator: int = 1
    min_support: int = 5
    min_confidence: float = 0.05
    gap_buckets: int = 8
    max_patterns: int = 250000


class _CausalIndex:
    """Time-sorted train-only histories with strict ``time < query_time`` access."""

    def __init__(self):
        self.pair = defaultdict(list)
        self.incident = defaultdict(list)
        self._pair_times = {}
        self._incident_times = {}
        self._frozen = False

    def append(self, edge):
        s, r, o, t = (int(value) for value in edge)
        self.pair[(s, o)].append((t, r))
        self.pair[(o, s)].append((t, r))
        self.incident[s].append((t, r, o))
        self.incident[o].append((t, r, s))

    def freeze(self):
        self.pair = {key: tuple(value) for key, value in self.pair.items()}
        self.incident = {key: tuple(value) for key, value in self.incident.items()}
        self._pair_times = {key: tuple(item[0] for item in value) for key, value in self.pair.items()}
        self._incident_times = {key: tuple(item[0] for item in value) for key, value in self.incident.items()}
        self._frozen = True

    @staticmethod
    def _recent(values, times, target_time, window, limit):
        if not values:
            return ()
        # bisect_left excludes same-timestamp facts, including the query fact.
        end = bisect_left(times, int(target_time))
        start = bisect_left(times, int(target_time) - int(window), 0, end)
        start = max(start, end - int(limit))
        return values[start:end]

    def pair_before(self, s, o, target_time, config):
        key = (int(s), int(o))
        values = self.pair.get(key, ())
        times = self._pair_times.get(key)
        if times is None:
            times = tuple(item[0] for item in values)
        return self._recent(values, times, target_time, config.window, config.max_pair_events)

    def incident_before(self, entity, target_time, config):
        key = int(entity)
        values = self.incident.get(key, ())
        times = self._incident_times.get(key)
        if times is None:
            times = tuple(item[0] for item in values)
        return self._recent(values, times, target_time, config.window, config.max_incident_events)


def _gap_bucket(gap, bucket_count):
    if gap <= 0:
        return 0
    return min(int(bucket_count) - 1, int(gap).bit_length() - 1)


def _patterns(index, edge, config):
    """Return bounded five-family relation-only patterns for one query fact."""
    s, _, o, target_time = (int(value) for value in edge)
    left = defaultdict(list)
    right = defaultdict(list)
    for event_time, relation, neighbor in index.incident_before(s, target_time, config):
        if neighbor not in (s, o):
            left[int(neighbor)].append((int(event_time), int(relation)))
    for event_time, relation, neighbor in index.incident_before(o, target_time, config):
        if neighbor not in (s, o):
            right[int(neighbor)].append((int(event_time), int(relation)))

    bindings = index.pair_before(s, o, target_time, config)
    result = []
    # Newest shared mediators are most relevant and the ordering is deterministic.
    common = sorted(
        set(left).intersection(right),
        key=lambda mediator: max(left[mediator][-1][0], right[mediator][-1][0]),
        reverse=True,
    )[: config.max_mediators]
    for mediator in common:
        left_wings = left[mediator][-config.max_wings_per_mediator :]
        right_wings = right[mediator][-config.max_wings_per_mediator :]
        for left_time, left_relation in left_wings:
            for right_time, right_relation in right_wings:
                wing_gap = target_time - max(left_time, right_time)
                result.append((("weak", left_relation, right_relation), wing_gap))
                for binding_time, binding_relation in bindings[-config.max_wings_per_mediator :]:
                    gap = target_time - max(binding_time, left_time, right_time)
                    result.append((("strict", binding_relation, left_relation, right_relation), gap))
                    result.append((("single_x", binding_relation, left_relation), gap))
                    result.append((("single_y", binding_relation, right_relation), gap))
    for binding_time, binding_relation in bindings[-config.max_pair_events :]:
        result.append((("bind", binding_relation), target_time - binding_time))
    # A fact contributes at most one support unit to a rule pattern.  This
    # prevents a high-degree mediator from inflating counts through many
    # groundings and substantially bounds the online mining cost.
    closest_gap = {}
    for pattern, gap in result:
        closest_gap[pattern] = min(gap, closest_gap.get(pattern, gap))
    return tuple(closest_gap.items())


@dataclass
class HDTBEvidenceModel:
    config: HDTBConfig
    index: _CausalIndex
    pattern_support: dict
    target_counts: dict
    gap_counts: dict
    relation_count: int
    metadata: dict

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return sha256_file(path)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as handle:
            model = pickle.load(handle)
        if not isinstance(model, cls):
            raise TypeError("HDTB artifact does not contain an HDTBEvidenceModel")
        return model


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HDTBEvidenceBuilder:
    """One-pass train miner. Statistics are updated before each fact is indexed."""

    def __init__(self, graph, config):
        self.graph = graph
        self.config = config

    def build(self, show_progress=False):
        facts = sorted(
            ((int(s), int(r), int(o), int(t)) for s, r, o, t in self.graph.fact_list),
            key=lambda edge: (edge[3], edge[0], edge[1], edge[2]),
        )
        index = _CausalIndex()
        pattern_support = Counter()
        target_counts = defaultdict(Counter)
        gap_counts = defaultdict(Counter)
        dropped_new_patterns = 0
        iterator = tqdm(
            facts,
            desc="hdtb-train-mine",
            unit="fact",
            mininterval=1.0,
            disable=not show_progress,
        )
        for edge in iterator:
            for pattern, gap in _patterns(index, edge, self.config):
                # Keep aggregate rule statistics bounded.  Individual grounding
                # hits are never retained; once capacity is reached, only already
                # admitted patterns continue to accumulate support.
                if pattern not in pattern_support and len(pattern_support) >= self.config.max_patterns:
                    dropped_new_patterns += 1
                    continue
                pattern_support[pattern] += 1
                target_counts[pattern][edge[1]] += 1
                gap_counts[pattern][_gap_bucket(gap, self.config.gap_buckets)] += 1
            index.append(edge)
        index.freeze()
        accepted = {
            pattern
            for pattern, support in pattern_support.items()
            if support >= self.config.min_support
            and max(target_counts[pattern].values()) / float(support) >= self.config.min_confidence
        }
        support = {pattern: int(pattern_support[pattern]) for pattern in accepted}
        targets = {pattern: dict(target_counts[pattern]) for pattern in accepted}
        gaps = {pattern: dict(gap_counts[pattern]) for pattern in accepted}
        family_counts = Counter(pattern[0] for pattern in accepted)
        metadata = {
            "config": asdict(self.config),
            "train_fact_count": len(facts),
            "candidate_pattern_count": len(pattern_support),
            "dropped_new_pattern_updates": int(dropped_new_patterns),
            "accepted_pattern_count": len(accepted),
            "accepted_by_family": {family: int(family_counts[family]) for family in FAMILIES},
            "history_policy": "train_only; strict_before_target; same_timestamp_excluded",
            "pattern_schema": "(family, relation_id[, relation_id[, relation_id]])",
        }
        return HDTBEvidenceModel(
            config=self.config,
            index=index,
            pattern_support=support,
            target_counts=targets,
            gap_counts=gaps,
            relation_count=max(1, len(getattr(self.graph, "relation_list", ()))),
            metadata=metadata,
        )


class HDTBEvidenceExtractor:
    """Read-only extractor over a frozen train artifact."""

    def __init__(self, model):
        self.model = model

    def extract(self, edge, kind=None):
        relation_scores = []
        gap_scores = []
        by_family = defaultdict(lambda: {"relation": [], "gap": []})
        for pattern, gap in _patterns(self.model.index, edge, self.model.config):
            support = self.model.pattern_support.get(pattern, 0)
            if not support:
                continue
            target_count = self.model.target_counts[pattern].get(int(edge[1]), 0)
            # Laplace smoothing gives a stable score for unseen relations.
            relation_probability = (target_count + 1.0) / (support + self.model.relation_count)
            relation_scores.append(relation_probability)
            bucket = _gap_bucket(gap, self.model.config.gap_buckets)
            gap_probability = (
                (self.model.gap_counts[pattern].get(bucket, 0) + 1.0)
                / (support + self.model.config.gap_buckets)
            )
            gap_scores.append(gap_probability)
            by_family[pattern[0]]["relation"].append(relation_probability)
            by_family[pattern[0]]["gap"].append(gap_probability)
        if not relation_scores:
            return _zero_features()
        relation_probability = sum(relation_scores) / len(relation_scores)
        gap_probability = sum(gap_scores) / len(gap_scores)
        result = {
            "hdtb_conceptual_evidence": float(1.0 - relation_probability),
            "hdtb_temporal_evidence": float(1.0 - gap_probability),
            "hdtb_missing_evidence": float(relation_probability),
            "hdtb_coverage": float(min(1.0, len(relation_scores) / 4.0)),
            # Means can dilute a highly diagnostic strict motif.  These are
            # complementary multi-scale summaries, selected on valid only.
            "hdtb_conceptual_max_evidence": float(1.0 - min(relation_scores)),
            "hdtb_temporal_max_evidence": float(1.0 - min(gap_scores)),
            "hdtb_conceptual_family_coverage": float(len(by_family) / len(FAMILIES)),
            "hdtb_temporal_family_coverage": float(len(by_family) / len(FAMILIES)),
        }
        for family in FAMILIES:
            values = by_family[family]
            if values["relation"]:
                relation_mean = sum(values["relation"]) / len(values["relation"])
                gap_mean = sum(values["gap"]) / len(values["gap"])
                result[f"hdtb_{family}_conceptual_evidence"] = float(1.0 - relation_mean)
                result[f"hdtb_{family}_temporal_evidence"] = float(1.0 - gap_mean)
                result[f"hdtb_{family}_coverage"] = float(min(1.0, len(values["relation"]) / 2.0))
            else:
                result[f"hdtb_{family}_conceptual_evidence"] = 0.0
                result[f"hdtb_{family}_temporal_evidence"] = 0.0
                result[f"hdtb_{family}_coverage"] = 0.0
        return result


def _zero_features():
    result = {
        "hdtb_conceptual_evidence": 0.0,
        "hdtb_temporal_evidence": 0.0,
        "hdtb_missing_evidence": 0.0,
        "hdtb_coverage": 0.0,
        "hdtb_conceptual_max_evidence": 0.0,
        "hdtb_temporal_max_evidence": 0.0,
        "hdtb_conceptual_family_coverage": 0.0,
        "hdtb_temporal_family_coverage": 0.0,
    }
    for family in FAMILIES:
        result[f"hdtb_{family}_conceptual_evidence"] = 0.0
        result[f"hdtb_{family}_temporal_evidence"] = 0.0
        result[f"hdtb_{family}_coverage"] = 0.0
    return result


def write_metadata(path, model, artifact_sha256):
    payload = dict(model.metadata)
    payload["artifact_path"] = str(path)
    payload["artifact_sha256"] = artifact_sha256
    metadata_path = Path(str(path) + ".meta.json")
    metadata_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return metadata_path
