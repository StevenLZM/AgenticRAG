"""Version negotiation for formal evaluation, before a potentially paid submission."""
from dataclasses import dataclass

from agentic_rag.orchestration.streaming import PublicSupervisorAnswer
from agentic_rag.query.public_answer import PublicAnswer
from agentic_rag.runtime.models import RuntimeConfigSnapshot


class TraceProtocolError(ValueError):
    """An incompatible deployment or inconsistent observation must stop the batch."""


class TraceCollectionError(Exception):
    """Transient failure while reading a known terminal Run."""


class MissingRunState(ValueError):
    """No private execution state exists, e.g. cancellation before dispatch."""


class ProjectionPending(Exception):
    """The public API has already observed a terminal Supervisor projection."""


@dataclass(frozen=True)
class RuntimeProtocol:
    execution_version: str
    answer_protocol_version: str
    trace_source: str
    scoring_policy_version: str = "formal-task-v2.1"

    @property
    def wire_version(self):
        # Legacy QueryGraph has no answer_protocol_version on the wire.
        return None if self.answer_protocol_version == "answer-v1" else self.answer_protocol_version


QUERY = RuntimeProtocol("query-v2", "answer-v1", "query_checkpoint")
SUPERVISOR = RuntimeProtocol("supervisor-v1", "answer-v2", "supervisor_sql")
SUPERVISOR_V2 = RuntimeProtocol("supervisor-v2", "answer-v3", "supervisor_sql")
SUPERVISOR_V3 = RuntimeProtocol("supervisor-v3", "answer-v3", "supervisor_sql")
SUPERVISOR_PROTOCOLS = (SUPERVISOR, SUPERVISOR_V2, SUPERVISOR_V3)


def protocol_for(snapshot: RuntimeConfigSnapshot) -> RuntimeProtocol:
    versions = (snapshot.graph_version, snapshot.orchestration_version, snapshot.answer_protocol_version)
    if versions == ("query-v2", None, None):
        return QUERY
    for protocol in SUPERVISOR_PROTOCOLS:
        if versions == (protocol.execution_version, protocol.execution_version, protocol.wire_version):
            return protocol
    raise TraceProtocolError("unsupported execution or answer protocol")


def require_checkpoint_runtime(summary):
    """The old corpus runner reads query checkpoints and cannot consume SQL answers."""
    if (summary.get("orchestration_version") or summary.get("answer_protocol_version")
            or str(summary.get("graph_version", "")).startswith("supervisor-")):
        raise TraceProtocolError(
            "Legacy checkpoint evaluation cannot read Supervisor answers. "
            "Use evals.command --dataset ... --corpus-snapshot ... for formal evaluation."
        )


def verify_deployment(summary, base, *, submitting):
    protocol = protocol_for(base)
    if (summary.get("runtime_config_snapshot_id") != base.snapshot_id
            or any(summary.get(name) != getattr(base, name) for name in
                   ("graph_version", "orchestration_version", "answer_protocol_version", "index_generation"))):
        raise TraceProtocolError("API/local runtime configuration or protocol drift")
    if submitting and summary.get("evaluation_requests_enabled") is not True:
        raise TraceProtocolError("formal API evaluation requests disabled; enable AGENTIC_RAG_ALLOW_EVALUATION_REQUESTS")
    required = {"mysql", "elasticsearch"}
    if submitting:
        required.add("redis")
        if protocol == QUERY:
            required.add("checkpoints")
    dependencies = summary.get("dependencies") or {}
    unavailable = sorted(name for name in required if dependencies.get(name) != "available")
    if unavailable:
        raise TraceProtocolError("formal dependencies unavailable: " + ", ".join(unavailable))
    return protocol


def verify_final_response(value, trace, protocol):
    if (trace["execution_version"] != protocol.execution_version
            or trace["answer_protocol_version"] != protocol.answer_protocol_version
            or value.get("answer_protocol_version") != protocol.wire_version
            or value["status"] != trace["run_status"]
            or value["run_id"] != trace["run_id"]
            or value["runtime_config_snapshot_id"] != trace["runtime_config_snapshot_id"]):
        raise TraceProtocolError("HTTP/trace identity, status or protocol mismatch")
    model = PublicSupervisorAnswer if protocol in SUPERVISOR_PROTOCOLS else PublicAnswer
    raw = value["answer"]
    answer = model.model_validate(raw).model_dump(mode="json") if raw is not None else None
    if answer is not None and protocol in SUPERVISOR_PROTOCOLS and answer["protocol_version"] != protocol.wire_version:
        raise TraceProtocolError("HTTP answer protocol mismatch")
    if answer != trace["public_answer"]:
        raise TraceProtocolError("HTTP/trace final answer mismatch")
