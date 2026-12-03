"""Tamper-evident audit log for automated inferences and reviewer decisions.

Every record is hashed whole and carries the hash of the record before it, so editing, reordering,
inserting, or deleting a record breaks verification.

What this does and does not guarantee:
- Accidental or partial changes to the log are detected by verify_chain().
- Someone who can rewrite the whole log and its head file can build a new, consistent chain. Record
  head_hash somewhere they cannot write, and pass it to verify_chain(anchor_hash=...) to detect that.
- True write-once storage comes from where the file is kept (for example immutable blob storage).
"""

from dataclasses import asdict, fields
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from ..config import SystemConfig
from ..models.entities import ProviderApplication
from ..models.results import AdvisoryScore, AuditRecord, Layer1Decision

GENESIS_HASH = "0" * 64

# Simulation labels and values Layer 1 writes back; not inputs to a decision
_NON_INPUT_FIELDS = ("is_synthetic", "ground_truth_label", "aca_risk_tier")


class AuditLogError(RuntimeError):
    """The audit file is damaged, or another process has changed it."""


def _canonical_json(value: Any) -> str:
    def encode(obj: Any) -> Any:
        if isinstance(obj, (set, frozenset)):
            return sorted(obj)
        return str(obj)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=encode)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def engine_source_sha256() -> str:
    """Hash the package source. Many scoring weights live in code, not in SystemConfig."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


class WormAuditLogger:
    """Append-only, hash-chained decision log. In memory by default; pass log_path to keep it on disk."""

    def __init__(
        self,
        model_version: str = "v2.0.0",
        config: Optional[SystemConfig] = None,
        log_path: Optional[str] = None
    ):
        self.model_version = model_version
        self.config = config or SystemConfig()
        self.config_weights_sha256 = self._compute_config_weights_sha256()
        self._lock = threading.RLock()
        self._records: List[AuditRecord] = []
        self._previous_hash: str = GENESIS_HASH
        self._record_count: int = 0

        path = log_path or self.config.audit_log_path
        self._log_path: Optional[Path] = Path(path) if path else None
        self._log_size: int = 0
        if self._log_path:
            self._load()

    # ------------------------------------------------------------------ fingerprints

    def _compute_config_weights_sha256(self) -> str:
        """Hash every threshold and weight that can change a score: all settings plus the engine source."""
        settings = asdict(self.config)
        settings.pop("audit_log_path", None)         # Where data is stored does not affect a decision
        settings["graph"].pop("sqlite_db_path", None)
        return _sha256(_canonical_json({
            "model_version": self.model_version,
            "settings": settings,
            "engine_source_sha256": engine_source_sha256(),
        }))

    @staticmethod
    def evidence_signatures(evidence: List[Any]) -> List[str]:
        """Evidence as CODE:SEVERITY, without the personal identifiers held in fact keys."""
        return sorted(
            f"{getattr(e, 'code', str(e))}:{getattr(getattr(e, 'severity', ''), 'value', '')}" for e in evidence
        )

    def compute_feature_vector_sha256(self, app: ProviderApplication, evidence: List[Any]) -> str:
        """Hash every application field used as an input, plus the surfaced evidence."""
        inputs = asdict(app)
        for name in _NON_INPUT_FIELDS:
            inputs.pop(name, None)
        for person in inputs["disclosed_persons"]:
            person.pop("is_straw_nominee_flag", None)
        inputs["disclosed_persons"].sort(key=_canonical_json)  # Disclosure order carries no meaning
        return _sha256(_canonical_json({
            "application": inputs,
            "evidence": sorted(
                f"{sig}:{getattr(e, 'fact_key', '')}"
                for e in evidence for sig in self.evidence_signatures([e])
            ),
        }))

    @staticmethod
    def _record_hash(record: AuditRecord) -> str:
        """Hash of the whole record, used both when writing and when verifying."""
        payload = asdict(record)
        payload.pop("audit_hash")
        return _sha256(_canonical_json(payload))

    # ------------------------------------------------------------------ writing

    def _append(self, **values: Any) -> AuditRecord:
        """Seal one record onto the chain. Caller holds the lock."""
        values.update(
            record_id=f"AUDIT-{self._record_count + 1:06d}",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            previous_hash=self._previous_hash,
        )
        audit_hash = self._record_hash(AuditRecord(**values))
        record = AuditRecord(**values, audit_hash=audit_hash)
        if self._log_path:
            self._persist(record)  # On disk first: a decision is never returned without its record
        self._records.append(record)
        self._previous_hash = audit_hash
        self._record_count += 1
        return record

    def log_decision_event(
        self,
        app: ProviderApplication,
        layer1_decision: Layer1Decision,
        advisory_score: AdvisoryScore,
        snapshot_id: str = "SNAP-2026-02-01",
        parent_record_id: Optional[str] = None
    ) -> AuditRecord:
        """Create and store the audit record for an automated decision event."""
        feat_sha = self.compute_feature_vector_sha256(app, advisory_score.evidence_items)
        with self._lock:
            return self._append(
                application_id=app.application_id,
                feature_vector_sha256=feat_sha,
                model_version=self.model_version,
                snapshot_id=snapshot_id,
                layer1_status=layer1_decision.status.value,
                advisory_priority_score=advisory_score.priority_score,
                verified_fact_codes=[e.code for e in layer1_decision.verified_facts],
                evidence_signatures=self.evidence_signatures(advisory_score.evidence_items),
                feature_contributions=dict(advisory_score.feature_contributions),
                event_type="SYSTEM_INFERENCE",
                parent_record_id=parent_record_id,
                config_weights_sha256=self.config_weights_sha256,
            )

    def record_reviewer_override(
        self,
        record_id: str,
        reviewer_id: str,
        action: str,
        notes: Optional[str] = ""
    ) -> AuditRecord:
        """Record a reviewer decision as a NEW chained event; the original record is not changed."""
        with self._lock:
            target = next((r for r in self._records if r.record_id == record_id), None)
            if target is None:
                raise KeyError(f"Audit record {record_id} not found")
            return self._append(
                application_id=target.application_id,
                feature_vector_sha256=target.feature_vector_sha256,
                model_version=target.model_version,
                snapshot_id=target.snapshot_id,
                layer1_status=target.layer1_status,
                advisory_priority_score=target.advisory_priority_score,
                verified_fact_codes=list(target.verified_fact_codes),
                evidence_signatures=list(target.evidence_signatures),
                feature_contributions=dict(target.feature_contributions),
                event_type="REVIEWER_DECISION",
                parent_record_id=target.record_id,
                parent_audit_hash=target.audit_hash,
                config_weights_sha256=target.config_weights_sha256,
                reviewer_id=reviewer_id,
                reviewer_action=action,
                reviewer_notes=notes or "",
            )

    # ------------------------------------------------------------------ verifying

    @property
    def head_hash(self) -> str:
        """Hash of the newest record. Store it outside this system to detect a rewritten log."""
        return self._previous_hash

    def verify_chain(self, anchor_hash: Optional[str] = None) -> bool:
        """Check every record, their order, and that none is missing from the end.

        With anchor_hash (a head_hash noted earlier), also require that record to still be in the chain.
        """
        with self._lock:
            if not self._chain_is_valid(self._records):
                return False
            if len(self._records) != self._record_count:
                return False
            last_hash = self._records[-1].audit_hash if self._records else GENESIS_HASH
            if last_hash != self._previous_hash:
                return False
            return anchor_hash in (None, GENESIS_HASH) or any(r.audit_hash == anchor_hash for r in self._records)

    def _chain_is_valid(self, records: List[AuditRecord]) -> bool:
        expected_prev = GENESIS_HASH
        seen_hashes: Dict[str, str] = {}
        for i, rec in enumerate(records, start=1):
            if rec.record_id != f"AUDIT-{i:06d}" or rec.previous_hash != expected_prev:
                return False
            if rec.event_type == "REVIEWER_DECISION" and (
                not rec.parent_audit_hash or seen_hashes.get(rec.parent_record_id or "") != rec.parent_audit_hash
            ):
                return False
            if self._record_hash(rec) != rec.audit_hash:
                return False
            expected_prev = rec.audit_hash
            seen_hashes[rec.record_id] = rec.audit_hash
        return True

    def get_all_records(self) -> List[AuditRecord]:
        with self._lock:
            return list(self._records)

    # ------------------------------------------------------------------ optional file storage

    @property
    def _head_path(self) -> Path:
        return self._log_path.with_name(self._log_path.name + ".head")

    def _persist(self, record: AuditRecord) -> None:
        """Append one JSON line, then move the head file forward."""
        actual_size = self._log_path.stat().st_size if self._log_path.exists() else 0
        if actual_size != self._log_size:
            raise AuditLogError(f"{self._log_path} was changed by something else; refusing to append")

        line = (_canonical_json(asdict(record)) + "\n").encode("utf-8")
        fd = os.open(str(self._log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._log_size += len(line)

        tmp = self._head_path.with_name(self._head_path.name + ".tmp")
        tmp.write_text(_canonical_json({"count": self._record_count + 1, "head_hash": record.audit_hash}), "utf-8")
        os.replace(str(tmp), str(self._head_path))

    def _load(self) -> None:
        """Read an existing log and refuse to continue from one that does not verify."""
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._log_path.exists():
            if self._head_path.exists():
                raise AuditLogError(f"{self._log_path} is missing but its head file exists")
            return

        data = self._log_path.read_bytes()
        known = {f.name for f in fields(AuditRecord)}
        records: List[AuditRecord] = []
        try:
            for line in data.decode("utf-8").splitlines():
                values = json.loads(line)
                if set(values) != known:
                    raise ValueError("unexpected record fields")
                records.append(AuditRecord(**values))
            head = json.loads(self._head_path.read_text("utf-8")) if self._head_path.exists() else None
        except (ValueError, TypeError) as e:
            raise AuditLogError(f"{self._log_path} cannot be read: {e}") from e

        # The head may be one record behind if the process stopped between the two writes, never ahead
        head_count = head["count"] if head else 0
        head_ok = (
            len(records) - 1 <= head_count <= len(records)
            and (head_count == 0 or records[head_count - 1].audit_hash == head["head_hash"])
        )
        if (data and not data.endswith(b"\n")) or not head_ok or not self._chain_is_valid(records):
            raise AuditLogError(f"{self._log_path} failed verification; it has been altered or truncated")

        self._records = records
        self._record_count = len(records)
        self._previous_hash = records[-1].audit_hash if records else GENESIS_HASH
        self._log_size = len(data)
