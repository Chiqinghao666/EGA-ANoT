from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple


Fact = Tuple[int, int, int, int]


@dataclass
class QuarantineRecord:
    fact: Fact
    static_score: float
    temporal_score: float
    drift_context: float
    risk: float
    insert_time: int
    expire_time: int
    status: str
    reason: str
    label: Optional[int] = None


class QuarantineBuffer:
    """Stores uncertain facts for later review or external evidence verification."""

    def __init__(self, ttl: int = 200):
        self.ttl = ttl
        self.records: List[QuarantineRecord] = []

    def add(
        self,
        fact: Fact,
        static_score: float,
        temporal_score: float,
        drift_context: float,
        risk: float,
        reason: str,
        label: Optional[int] = None,
    ) -> QuarantineRecord:
        insert_time = int(fact[3])
        record = QuarantineRecord(
            fact=tuple(map(int, fact)),
            static_score=float(static_score),
            temporal_score=float(temporal_score),
            drift_context=float(drift_context),
            risk=float(risk),
            insert_time=insert_time,
            expire_time=insert_time + int(self.ttl),
            status="pending",
            reason=reason,
            label=label,
        )
        self.records.append(record)
        return record

    def pending(self) -> List[QuarantineRecord]:
        return [record for record in self.records if record.status == "pending"]

    def expired(self, current_time: int) -> List[QuarantineRecord]:
        return [record for record in self.pending() if record.expire_time <= int(current_time)]

    def summary(self) -> Dict[str, float]:
        total = len(self.records)
        pending = len(self.pending())
        anomaly = sum(1 for record in self.records if record.label == 1)
        normal = sum(1 for record in self.records if record.label == 0)
        return {
            "quarantine_total": float(total),
            "quarantine_pending": float(pending),
            "quarantine_labeled_anomaly": float(anomaly),
            "quarantine_labeled_normal": float(normal),
        }

    def to_dicts(self) -> List[Dict[str, object]]:
        return [asdict(record) for record in self.records]
