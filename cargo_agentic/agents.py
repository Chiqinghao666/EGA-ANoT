import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List

from cargo_agentic.io_utils import append_jsonl, stable_hash


@dataclass
class AgentTrace:
    trace_id: str
    run_id: str
    agent_name: str
    input_hash: str
    output_hash: str
    tool_calls: List[Dict[str, Any]]
    validation_status: str
    runtime_seconds: float
    failure_reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseCargoAgent:
    input_schema = "object"
    output_schema = "object"
    tool_manifest: List[str] = []

    def __init__(self, agent_name: str, output_dir, run_id: str = None):
        self.agent_name = agent_name
        self.output_dir = Path(output_dir)
        self.run_id = run_id or str(uuid.uuid4())
        self.tool_calls: List[Dict[str, Any]] = []

    def run(self, input_artifact):
        started = time.time()
        failure_reason = ""
        validation_status = "passed"
        output = None
        try:
            output = self._run(input_artifact)
            self.validate(output)
        except Exception as exc:
            validation_status = "failed"
            failure_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            runtime = time.time() - started
            self.write_trace(input_artifact, output, validation_status, runtime, failure_reason)
        return output

    def _run(self, input_artifact):
        raise NotImplementedError

    def validate(self, output_artifact) -> None:
        if output_artifact is None:
            raise ValueError(f"{self.agent_name} produced no output")

    def record_tool_call(self, tool_name: str, **kwargs) -> None:
        self.tool_calls.append({"tool": tool_name, **kwargs})

    def write_trace(
        self,
        input_artifact,
        output_artifact,
        validation_status: str,
        runtime_seconds: float,
        failure_reason: str = "",
    ) -> Path:
        trace = AgentTrace(
            trace_id=str(uuid.uuid4()),
            run_id=self.run_id,
            agent_name=self.agent_name,
            input_hash=stable_hash(input_artifact),
            output_hash=stable_hash(output_artifact) if output_artifact is not None else "",
            tool_calls=list(self.tool_calls),
            validation_status=validation_status,
            runtime_seconds=float(runtime_seconds),
            failure_reason=failure_reason,
            metadata={
                "input_schema": self.input_schema,
                "output_schema": self.output_schema,
                "tool_manifest": self.tool_manifest,
            },
        )
        path = self.output_dir / "traces" / f"{self.run_id}.jsonl"
        append_jsonl(path, [asdict(trace)])
        return path


def require_nonempty(items: Iterable, name: str) -> None:
    if not list(items):
        raise ValueError(f"{name} cannot be empty")
