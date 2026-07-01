"""5-Agent Case Decision Workflow.

Four specialist agents (Intake/Triage, Diagnostic/RCA, Escalation-Risk,
Resolution/Action) run in parallel against the same case record. A Decision
Synthesizer agent then reconciles their outputs into a single audit-ready
decision, explicitly surfacing any disagreement between specialists rather
than averaging or silently picking a winner.

------------------------------------------------------------------------
UNCONFIRMED / PLACEHOLDER SECTIONS -- READ BEFORE RELYING ON THIS FILE
------------------------------------------------------------------------
This repository contained no prior skeleton, case data schema, incident
taxonomy, or routing/priority documentation. Per explicit instruction, the
following were built as clearly-flagged provisional placeholders rather than
being left unimplemented, and must be replaced once the real source
material is available:

  1. `CaseInput` (case data schema) -- generic support-case fields chosen to
     let each specialist reason about triage/RCA/risk/resolution. NOT
     sourced from a real case export, DB schema, or API sample.
  2. The incident taxonomy embedded in SYSTEM_PROMPTS["intake_triage"] --
     generic category set, not the real taxonomy. Includes two explicitly
     flagged gap nodes per the task brief: "Proactive Case" (not yet a
     formal taxonomy node) and "MCL Upgrade Advisory" (unresolved
     category), each marked GAP NODE in the prompt text.
  3. `Decision` / `Priority` enums (escalate|hold|close|reassign, P1-P4) --
     kept as literally given in the task brief, not sourced from a real
     routing/priority policy document.

Everything else (orchestration, structured JSON I/O, conflict surfacing,
CLI trigger) is fully operational.
------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import anthropic
from pydantic import BaseModel, Field

# ALWAYS use claude-opus-4-8 unless told otherwise -- this workflow reasons
# over ambiguous, potentially conflicting evidence and needs the ceiling.
MODEL = "claude-opus-4-8"


# ---------------------------------------------------------------------------
# Case data schema  -- UNCONFIRMED, see module docstring item 1.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CaseInput:
    """A single client support case record.

    Every field beyond the identifying/required ones is Optional so a
    specialist can explicitly report it as missing rather than inferring a
    value that was never in the record.
    """

    case_id: str
    client_name: str
    subject: str
    description: str
    created_at: str  # ISO 8601 timestamp

    account_tier: Optional[str] = None
    product_area: Optional[str] = None
    severity_reported: Optional[str] = None
    sla_target_hours: Optional[float] = None
    time_open_hours: Optional[float] = None
    prior_case_count_90d: Optional[int] = None
    error_codes: Optional[list[str]] = None
    logs_attached: Optional[bool] = None
    steps_already_taken: Optional[list[str]] = None
    raw_notes: Optional[str] = None

    def to_prompt_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2, default=str)


# ---------------------------------------------------------------------------
# Specialist output schemas
# ---------------------------------------------------------------------------
# Each schema carries `confidence` (the synthesizer's primary lever for
# weighing disagreement) and `missing_data` (explicit gaps the agent refused
# to fill in by inference), per the no-inference guardrail.


class IntakeTriageOutput(BaseModel):
    incident_category: str = Field(
        description="One of the taxonomy category IDs from the system prompt."
    )
    category_is_gap_node: bool = Field(
        description="True if incident_category is a taxonomy gap node "
        "(proactive_case or mcl_upgrade_advisory)."
    )
    initial_severity: str = Field(
        description="critical | high | medium | low | unknown"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    missing_data: list[str] = Field(
        default_factory=list,
        description="Case fields this agent needed but did not have.",
    )


class DiagnosticRCAOutput(BaseModel):
    likely_root_cause: str
    root_cause_confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(
        description="Specific case fields/values cited as evidence."
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    missing_data: list[str] = Field(default_factory=list)


class EscalationRiskOutput(BaseModel):
    sla_breach_risk: str = Field(description="none | at_risk | breached | unknown")
    escalation_recommended: bool
    risk_factors: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    missing_data: list[str] = Field(default_factory=list)


class ResolutionActionOutput(BaseModel):
    recommended_action: str
    escalation_recommended: bool
    effort_estimate: str = Field(
        description="minimal | moderate | significant | unknown"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    missing_data: list[str] = Field(default_factory=list)


SPECIALIST_OUTPUT_MODELS: dict[str, type[BaseModel]] = {
    "intake_triage": IntakeTriageOutput,
    "diagnostic_rca": DiagnosticRCAOutput,
    "escalation_risk": EscalationRiskOutput,
    "resolution_action": ResolutionActionOutput,
}


# ---------------------------------------------------------------------------
# Decision categories -- UNCONFIRMED, see module docstring item 3.
# ---------------------------------------------------------------------------


class Decision(str, Enum):
    ESCALATE = "escalate"
    HOLD = "hold"
    CLOSE = "close"
    REASSIGN = "reassign"


class Priority(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class ConflictRecord(BaseModel):
    topic: str = Field(description="What the specialists disagreed about.")
    specialists_involved: list[str] = Field(
        description="Specialist names in conflict, e.g. "
        "['escalation_risk', 'resolution_action']."
    )
    positions: dict[str, str] = Field(
        description="specialist name -> that specialist's position, in their own terms."
    )
    resolution: str = Field(
        description="Which position the synthesizer sided with, or how it "
        "was reconciled -- never left implicit."
    )
    resolution_rationale: str = Field(
        description="Why, referencing each specialist's stated confidence "
        "and evidence -- not a coin flip or an average."
    )


class SynthesizedDecision(BaseModel):
    decision: Decision
    priority: Priority
    decision_rationale: str
    conflicts_identified: list[ConflictRecord] = Field(
        default_factory=list,
        description="Empty only if the specialists genuinely did not disagree "
        "on anything material.",
    )
    specialist_summary: dict[str, str] = Field(
        description="One-line summary of each specialist's position, keyed "
        "by specialist name, for quick audit scanning."
    )
    unresolved_data_gaps: list[str] = Field(
        default_factory=list,
        description="Union of every specialist's missing_data list.",
    )
    confidence: float = Field(ge=0.0, le=1.0)


class CaseDecisionRecord(BaseModel):
    """The full audit record returned by handle_case()."""

    case_id: str
    generated_at: str
    model: str
    intake_triage: IntakeTriageOutput
    diagnostic_rca: DiagnosticRCAOutput
    escalation_risk: EscalationRiskOutput
    resolution_action: ResolutionActionOutput
    decision: SynthesizedDecision


# ---------------------------------------------------------------------------
# System prompts -- taxonomy is UNCONFIRMED, see module docstring item 2.
# ---------------------------------------------------------------------------

_SHARED_RULES = """
Rules that apply to every field you produce:
- Base every conclusion ONLY on fields present in the case record you are given below.
  Do not invent, assume, or infer facts that are not stated.
- If information you would need for a confident answer is absent from the case record,
  say so explicitly in `missing_data` (name the specific field(s) you needed) rather
  than guessing or filling the gap.
- `confidence` is your own calibrated confidence in your primary conclusion, not a
  restatement of severity or urgency.
- Return only the structured fields requested. Do not add commentary outside the schema.
""".strip()

SYSTEM_PROMPTS: dict[str, str] = {
    "intake_triage": f"""
You are the Intake/Triage specialist in a multi-agent case decision workflow for
client support cases. Your job is to classify the case and give an initial severity
read. You do not diagnose root cause and you do not decide on escalation -- other
specialists own those.

## Incident taxonomy
Classify `incident_category` as exactly one of:
- technical_defect: the product/system behaves incorrectly relative to documented behavior.
- configuration_setup: stems from client-side configuration or setup, not a defect.
- performance_degradation: reported slowness, latency, or throughput issue.
- data_discrepancy: reported mismatch or quality issue in client-facing data.
- access_permissions: access, authentication, or authorization issue.
- billing_account: billing, invoicing, or account-administration issue.
- feature_request_howto: not an issue -- a request for a new capability or a how-to question.
- proactive_case: the case was NOT opened in response to a client-reported problem (e.g.
  surfaced by monitoring, a CSM, or an internal review). GAP NODE -- this classification
  is not yet formally defined in the taxonomy. If a case looks like this, still assign
  it, but set `category_is_gap_node=true` and explain in `reasoning` why this is a
  taxonomy gap that a human should resolve.
- mcl_upgrade_advisory: the case concerns an MCL upgrade advisory. GAP NODE -- this
  category is unresolved and pending formal definition. If a case looks like this, still
  assign it, but set `category_is_gap_node=true` and explain why in `reasoning`.
- other_uncategorized: does not fit any category above.

`initial_severity` must be one of: critical, high, medium, low, unknown. Use "unknown"
if the record does not give you enough signal (e.g. no `severity_reported` and nothing
else indicating urgency) -- do not infer severity from tone or wording alone.

{_SHARED_RULES}
""".strip(),
    "diagnostic_rca": f"""
You are the Diagnostic/Root-Cause-Analysis specialist in a multi-agent case decision
workflow for client support cases. Your job is to propose the most likely root cause
of the reported problem, grounded strictly in the case record (description,
`error_codes`, `logs_attached`, `steps_already_taken`).

Every item in `evidence` must cite a specific field or value from the case record
(e.g. "error_codes contains TIMEOUT_504", "steps_already_taken includes a restart that
did not resolve it"). If `logs_attached` is false or absent, say so explicitly rather
than reasoning as if logs were available -- a root-cause claim without log evidence
should carry lower `root_cause_confidence` and note the gap in `missing_data`.

{_SHARED_RULES}
""".strip(),
    "escalation_risk": f"""
You are the Escalation-Risk specialist in a multi-agent case decision workflow for
client support cases. Your job is to assess SLA and escalation risk, independent of
what a fix might look like -- that is the Resolution/Action specialist's job, and you
should reach your own conclusion without deferring to it.

Consider `time_open_hours` against `sla_target_hours`, `account_tier`, and
`prior_case_count_90d` (a high prior-case count on an enterprise account raises risk
even for an otherwise minor issue). `sla_breach_risk` must be one of: none, at_risk,
breached, unknown. Use "unknown" if `time_open_hours` or `sla_target_hours` is absent
-- do not estimate a target you were not given.

`escalation_recommended` should be true whenever SLA exposure, account tier, or repeat
history make this case one a human owner should be actively watching, even if the
underlying technical fix is simple.

{_SHARED_RULES}
""".strip(),
    "resolution_action": f"""
You are the Resolution/Action specialist in a multi-agent case decision workflow for
client support cases. Your job is to recommend a concrete next action and estimate the
effort involved, reasoning independently from the raw case record (you are not shown
the other specialists' conclusions).

`effort_estimate` must be one of: minimal, moderate, significant, unknown. Use
"unknown" if `steps_already_taken` and `product_area` give you nothing to estimate
from. `escalation_recommended` reflects whether *you*, based purely on the technical
fix required, think this needs escalation -- it is fine and expected for this to
differ from what other specialists conclude; do not try to guess or match their view.

{_SHARED_RULES}
""".strip(),
}

SYNTHESIZER_SYSTEM_PROMPT = f"""
You are the Decision Synthesizer in a multi-agent case decision workflow for client
support cases. You receive the case record and the independent structured outputs of
four specialists: Intake/Triage, Diagnostic/RCA, Escalation-Risk, and
Resolution/Action. Each specialist reasoned only from the raw case record and did not
see the others' conclusions, so their views can genuinely conflict.

Your job is NOT to average their confidences or silently pick whichever specialist
sounds most certain. Your job is to:

1. Identify every material disagreement between specialists -- differing severity or
   risk assessments, differing escalation recommendations, a root cause that implies a
   different urgency than the risk assessment, etc. For each one, add an entry to
   `conflicts_identified` naming the specialists involved, each one's position in
   their own terms, how you resolved it, and WHY -- referencing the specialists'
   stated `confidence` values and the evidence/reasoning they gave, not just "specialist
   X seemed more confident." If two specialists' `escalation_recommended` fields
   disagree, that is always a conflict to record, even if you judge one side to
   obviously be correct.
2. Decide the final `decision`: escalate, hold, close, or reassign.
   - escalate: forward to a senior/specialized owner because of risk, complexity, or
     SLA exposure that requires it.
   - hold: keep with the current owner pending more information or an external
     dependency; no immediate action needed.
   - close: the case can be resolved or closed as-is (fix identified and minimal, a
     question answered, or determined not actionable).
   - reassign: the case belongs with a different team/owner (e.g. wrong queue), without
     the urgency that would warrant escalate.
3. Decide the final `priority`: P1 (critical, immediate attention), P2 (high, same-day),
   P3 (medium, standard SLA), P4 (low, best-effort).
4. Write `decision_rationale` as a self-contained explanation a human auditor could
   read without also reading the raw specialist JSON -- state which specialist
   conclusions you weighted most heavily and why.
5. Fill `specialist_summary` with one line per specialist (keys:
   intake_triage, diagnostic_rca, escalation_risk, resolution_action) capturing their
   conclusion for quick scanning.
6. Fill `unresolved_data_gaps` with the union of every specialist's `missing_data`.
7. Set your own `confidence` for the overall decision, and reduce it when specialists
   disagreed and the resolution required judgment rather than clear-cut reasoning, or
   when `unresolved_data_gaps` is non-empty.

Never state a conclusion that isn't traceable to something a specialist said or a
field in the case record. If the specialists genuinely agree on everything material,
`conflicts_identified` may be empty -- but do not leave it empty just because
reconciling disagreement is more work; check every field pair (especially
`escalation_recommended` across specialists, and severity/risk read across specialists)
before concluding there is no conflict.
""".strip()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


async def run_specialist(
    client: anthropic.AsyncAnthropic,
    case: CaseInput,
    name: str,
    system_prompt: str,
    output_model: type[BaseModel],
) -> BaseModel:
    response = await client.messages.parse(
        model=MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=system_prompt,
        messages=[{"role": "user", "content": case.to_prompt_json()}],
        output_format=output_model,
    )
    if response.parsed_output is None:
        raise RuntimeError(
            f"{name} agent did not produce parseable structured output "
            f"(stop_reason={response.stop_reason!r})"
        )
    return response.parsed_output


async def synthesize_decision(
    client: anthropic.AsyncAnthropic,
    case: CaseInput,
    intake: IntakeTriageOutput,
    diagnostic: DiagnosticRCAOutput,
    risk: EscalationRiskOutput,
    resolution: ResolutionActionOutput,
) -> SynthesizedDecision:
    specialist_payload = {
        "case": json.loads(case.to_prompt_json()),
        "intake_triage": intake.model_dump(),
        "diagnostic_rca": diagnostic.model_dump(),
        "escalation_risk": risk.model_dump(),
        "resolution_action": resolution.model_dump(),
    }
    response = await client.messages.parse(
        model=MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=SYNTHESIZER_SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": json.dumps(specialist_payload, indent=2)}
        ],
        output_format=SynthesizedDecision,
    )
    if response.parsed_output is None:
        raise RuntimeError(
            "synthesizer did not produce parseable structured output "
            f"(stop_reason={response.stop_reason!r})"
        )
    return response.parsed_output


async def handle_case(
    case: CaseInput,
    client: Optional[anthropic.AsyncAnthropic] = None,
) -> CaseDecisionRecord:
    """Core entry point: run the 5-agent workflow for one case.

    Trigger-agnostic by design -- a CLI (below), a batch job, or a webhook
    handler can all call this without touching anything else in the file.
    """
    owns_client = client is None
    client = client or anthropic.AsyncAnthropic()
    try:
        intake, diagnostic, risk, resolution = await asyncio.gather(
            run_specialist(
                client, case, "intake_triage",
                SYSTEM_PROMPTS["intake_triage"], IntakeTriageOutput,
            ),
            run_specialist(
                client, case, "diagnostic_rca",
                SYSTEM_PROMPTS["diagnostic_rca"], DiagnosticRCAOutput,
            ),
            run_specialist(
                client, case, "escalation_risk",
                SYSTEM_PROMPTS["escalation_risk"], EscalationRiskOutput,
            ),
            run_specialist(
                client, case, "resolution_action",
                SYSTEM_PROMPTS["resolution_action"], ResolutionActionOutput,
            ),
        )
        decision = await synthesize_decision(
            client, case, intake, diagnostic, risk, resolution
        )
    finally:
        if owns_client:
            await client.close()

    return CaseDecisionRecord(
        case_id=case.case_id,
        generated_at=datetime.now(timezone.utc).isoformat(),
        model=MODEL,
        intake_triage=intake,
        diagnostic_rca=diagnostic,
        escalation_risk=risk,
        resolution_action=resolution,
        decision=decision,
    )


# ---------------------------------------------------------------------------
# Trigger: manual / CLI entry point per case
# ---------------------------------------------------------------------------
# handle_case() above takes no dependency on how it's invoked, so a batch job
# (loop over open cases, call handle_case() per case) or a webhook handler
# (call handle_case() on new-case-created events) can be added later without
# changing anything above this line.


def _load_case(path: str) -> CaseInput:
    raw = sys.stdin.read() if path == "-" else open(path, "r", encoding="utf-8").read()
    data = json.loads(raw)
    return CaseInput(**data)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 5-agent case decision workflow for a single case."
    )
    parser.add_argument(
        "case_file",
        nargs="?",
        default="-",
        help="Path to a JSON case file matching the CaseInput schema, "
        "or '-' / omitted to read from stdin.",
    )
    parser.add_argument(
        "-o", "--out",
        default=None,
        help="Write the resulting decision JSON to this path instead of stdout.",
    )
    args = parser.parse_args(argv)

    case = _load_case(args.case_file)
    record = asyncio.run(handle_case(case))
    output = record.model_dump_json(indent=2)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output)
    else:
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
