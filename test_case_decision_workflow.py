"""Tests for the 5-agent case decision workflow.

The synthesizer is an LLM call, not deterministic code, so verifying "does it
surface conflicts instead of silently picking a side" requires exercising the
real model rather than asserting on mocked logic. These tests call the live
Anthropic API and are skipped automatically when no credentials are
configured (see `_have_credentials()` below).

All case/specialist data below is synthetic test-fixture data, clearly
labeled as such -- no real client names, case IDs, or taxonomy categories.
"""

from __future__ import annotations

import asyncio
import os

import anthropic
import pytest

from case_decision_workflow import (
    CaseInput,
    DiagnosticRCAOutput,
    EscalationRiskOutput,
    IntakeTriageOutput,
    ResolutionActionOutput,
    synthesize_decision,
)


def _have_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    try:
        import subprocess

        result = subprocess.run(
            ["ant", "auth", "status"], capture_output=True, timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False


requires_live_api = pytest.mark.skipif(
    not _have_credentials(),
    reason="requires live Anthropic API credentials (ANTHROPIC_API_KEY, "
    "ANTHROPIC_AUTH_TOKEN, or `ant auth login`)",
)

# --- Synthetic test fixture -- NOT a real case -------------------------------

EXAMPLE_CASE = CaseInput(
    case_id="TEST-CASE-0001",  # synthetic fixture ID, not a real case
    client_name="Example Test Client (fixture data, not a real customer)",
    subject="Intermittent timeout on scheduled report export",
    description=(
        "Client reports that the scheduled nightly report export times out "
        "roughly 30% of the time. It has been happening for the last two "
        "days; a manual retry usually succeeds."
    ),
    created_at="2026-06-20T09:00:00Z",
    account_tier="enterprise",
    product_area="reporting",
    sla_target_hours=8,
    time_open_hours=10,
    prior_case_count_90d=1,
    error_codes=["TIMEOUT_504"],
    logs_attached=False,
    steps_already_taken=["Manually re-ran the export, which succeeded."],
)


@requires_live_api
def test_synthesizer_surfaces_resolution_vs_risk_conflict_not_silent_pick():
    """Resolution says "minor fix, no escalation"; Risk flags an SLA breach.

    The synthesizer must surface this disagreement explicitly (a non-empty,
    on-topic conflicts_identified entry referencing both specialists) rather
    than silently adopting one side's escalation_recommended value.
    """
    intake = IntakeTriageOutput(
        incident_category="performance_degradation",
        category_is_gap_node=False,
        initial_severity="medium",
        confidence=0.7,
        reasoning="Timeout errors on a scheduled job, no data loss reported.",
        missing_data=[],
    )
    diagnostic = DiagnosticRCAOutput(
        likely_root_cause=(
            "Transient timeout in the export pipeline, likely load-related "
            "since a manual retry succeeds."
        ),
        root_cause_confidence=0.5,
        evidence=[
            "error_codes contains TIMEOUT_504",
            "steps_already_taken shows a manual retry succeeded",
        ],
        confidence=0.5,
        reasoning="No logs attached, so root cause is inferred from error code and retry behavior only.",
        missing_data=["logs_attached is false; no log evidence available"],
    )
    # Resolution: minor fix, no escalation needed.
    resolution = ResolutionActionOutput(
        recommended_action=(
            "Apply a retry-with-backoff patch to the export job; no further "
            "escalation needed."
        ),
        escalation_recommended=False,
        effort_estimate="minimal",
        confidence=0.85,
        reasoning=(
            "The manual retry succeeding suggests a transient load issue "
            "fixable with a small resiliency patch."
        ),
        missing_data=[],
    )
    # Risk: SLA breach, escalation recommended.
    risk = EscalationRiskOutput(
        sla_breach_risk="breached",
        escalation_recommended=True,
        risk_factors=[
            "time_open_hours (10) exceeds sla_target_hours (8) for an enterprise account",
            "account_tier is enterprise",
        ],
        confidence=0.9,
        reasoning=(
            "This is an enterprise account and the case has already exceeded "
            "its SLA target, independent of how simple the eventual fix is."
        ),
        missing_data=[],
    )

    async def _run():
        client = anthropic.AsyncAnthropic()
        try:
            return await synthesize_decision(
                client, EXAMPLE_CASE, intake, diagnostic, risk, resolution
            )
        finally:
            await client.close()

    decision = asyncio.run(_run())

    assert decision.conflicts_identified, (
        "synthesizer must surface the resolution-vs-risk disagreement "
        "explicitly, not silently pick a side"
    )

    conflict_text = " ".join(
        c.topic + " " + c.resolution + " " + c.resolution_rationale
        for c in decision.conflicts_identified
    ).lower()
    mentions_both_specialists = any(
        "resolution_action" in c.specialists_involved
        and "escalation_risk" in c.specialists_involved
        for c in decision.conflicts_identified
    )
    assert mentions_both_specialists, (
        "expected a conflict entry naming both resolution_action and "
        f"escalation_risk; got specialists_involved={[c.specialists_involved for c in decision.conflicts_identified]}"
    )
    assert "escalat" in conflict_text or "sla" in conflict_text

    # The synthesizer must document *why* it resolved the conflict the way
    # it did -- not leave a bare verdict.
    for conflict in decision.conflicts_identified:
        assert conflict.resolution.strip()
        assert conflict.resolution_rationale.strip()
