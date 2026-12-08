"""Agent v1.4: each feature, driven by a scripted model, and the proof that versions 1 to 3 did not move."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply, text

from faultfinder.agent import audit as audit_module
from faultfinder.agent import budget, prompts
from faultfinder.agent.audit import Fact, Quote, check, needing_sources
from faultfinder.agent.compaction import Compactor
from faultfinder.agent.loop import FEATURES, AgentConfig, Feature, Limits, RunResult, run_agent
from faultfinder.agent.model import (
    Message,
    ModelRequest,
    ModelResponse,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.agent.tools import DiagnosisV2
from faultfinder.evals import dataset
from faultfinder.evals.runner import load_results, simulate
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario
from faultfinder.tracing import RunTracer

Case3 = tuple[Scenario, Incident, GroundTruth]
REPO = Path(__file__).parents[1]
ROW = "09:11  | 1113 | 85"  # count_logs grouped by status since 09:10, in the fixture incident
COUNT = {"group_by": "status", "since": "09:10"}


def _diagnosis(truth: GroundTruth, summary: str, **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "summary": summary,
        "cause_kind": "code_change",
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py:48",
        "evidence": [
            {"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "KeyError at the new line"},
            {"kind": "deploy", "ref": truth.deploy_id, "why": "added the lookup"},
        ],
        "fix": [
            {
                "path": "shop/api.py",
                "old": "BUNDLE_DISCOUNT_PCT[len(items)]",
                "new": "BUNDLE_DISCOUNT_PCT.get(len(items), 0)",
            }
        ],
        "fix_rationale": "Missing sizes get no discount instead of raising.",
        "confidence": 0.9,
    }
    body.update(overrides)
    return body


def _run(incident: Incident, provider: ScriptedProvider, features: Sequence[Feature], **limits: int) -> RunResult:
    config = AgentConfig(loop_version=4, features=tuple(features), limits=Limits(**limits))
    tracer = RunTracer(None, run_id="v14")
    try:
        return run_agent(incident, provider, config, tracer)
    finally:
        tracer.close()


def _texts(request: ModelRequest) -> list[str]:
    return [b.text for b in request.messages[-1].content if isinstance(b, TextBlock)]


def _tool_names(request: ModelRequest) -> list[str]:
    return [t.name for t in request.tools]


def _audit(*facts: dict[str, object], call_id: str = "a1") -> ToolUseBlock:
    return call("audit_facts", call_id, facts=list(facts))


def _fact(claim: str, quote: str = ROW, source: str = "t1", formula: str | None = None) -> dict[str, object]:
    fact: dict[str, object] = {"claim": claim, "quotes": [{"source": source, "text": quote}]}
    if formula:
        fact["formula"] = formula
    return fact


# Budget and landing ---------------------------------------------------------------------------


def test_the_model_is_told_its_budget_at_the_start_and_after_every_turn(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    provider = ScriptedProvider(
        [
            reply(call("list_deploys", "t1"), call("list_files", "t2")),
            reply(text("Nothing to say.")),
            reply(call("submit_diagnosis", "t3", **_diagnosis(truth, "The new lookup raises KeyError."))),
        ]
    )
    result = _run(incident, provider, ["budget"], max_tool_calls=20, max_turns=10)
    assert result.status == "diagnosed"
    assert _texts(provider.requests[0])[0].endswith("You have 20 tool calls and 10 turns for this investigation.")
    assert _texts(provider.requests[1]) == ["Budget left: 18 tool calls, 9 turns."]
    assert _texts(provider.requests[2])[-1] == "Budget left: 18 tool calls, 8 turns."  # after the nudge too


def test_at_the_reserve_every_tool_but_the_submission_is_withdrawn(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    provider = ScriptedProvider(
        [
            reply(*(call("list_deploys", f"t{i}") for i in range(3))),
            reply(*(call("list_files", f"u{i}") for i in range(3))),  # 6 of 12 left: the reserve
            reply(
                call("read_file", "v1", path="shop/api.py"),
                call("submit_diagnosis", "v2", **_diagnosis(truth, "KeyError.")),
            ),
        ]
    )
    result = _run(incident, provider, ["landing"], max_tool_calls=12)
    assert "submit_diagnosis" in _tool_names(provider.requests[1]) and "list_files" in _tool_names(provider.requests[1])
    assert _tool_names(provider.requests[2]) == ["submit_diagnosis", "decline_diagnosis"]
    assert _texts(provider.requests[2]) == [budget.LANDING]
    assert (result.status, result.forced_landing) == ("diagnosed", True)
    withdrawn = result.messages[-1].content[0]
    assert isinstance(withdrawn, ToolResultBlock) and withdrawn.is_error and "withdrawn" in withdrawn.content


def test_spend_lands_the_run_when_three_more_turns_would_not_fit(bundle_case: Case3) -> None:
    """Regression: a Sonnet pilot run spent its $1 at 48 of 60 tool calls and never submitted."""
    _, incident, truth = bundle_case
    pricey = Usage(input_tokens=200_000, output_tokens=1_000)  # $0.42 a turn on Sonnet 5.5
    provider = ScriptedProvider(
        [
            reply(call("list_deploys", "t1"), usage=pricey),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, "KeyError.")), usage=pricey),
        ]
    )
    tracer = RunTracer(None, run_id="spend")
    config = AgentConfig(loop_version=4, features=("landing",), limits=Limits(max_cost_usd=1.0))
    result = run_agent(incident, provider, config, tracer)
    tracer.close()
    assert _tool_names(provider.requests[1]) == ["submit_diagnosis", "decline_diagnosis"]
    assert (result.status, result.forced_landing) == ("diagnosed", True)


def test_a_forced_landing_can_decline_and_says_why(bundle_case: Case3) -> None:
    _, incident, _ = bundle_case
    provider = ScriptedProvider(
        [
            reply(call("list_deploys", "t1")),
            reply(call("decline_diagnosis", "t2", reason="Errors start at 09:08 but no diff explains them.")),
        ]
    )
    result = _run(incident, provider, ["budget", "landing"], max_turns=4)  # 3 turns left after the first
    assert (result.status, result.detail) == ("declined", "Errors start at 09:08 but no diff explains them.")
    assert result.forced_landing and result.diagnosis is None


def test_without_landing_a_low_budget_changes_nothing(bundle_case: Case3) -> None:
    _, incident, _ = bundle_case
    provider = ScriptedProvider([reply(call("list_deploys", f"t{i}")) for i in range(3)])
    result = _run(incident, provider, ["budget"], max_turns=3)
    assert (result.status, result.forced_landing) == ("budget_exhausted", False)
    assert all("decline_diagnosis" not in _tool_names(r) for r in provider.requests)


# The fact audit -------------------------------------------------------------------------------


def test_a_traced_summary_passes_the_audit_in_one_extra_turn(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    summary = f"Deploy {truth.deploy_id} broke checkout: 85 requests failed at 09:11."
    provider = ScriptedProvider(
        [
            reply(call("count_logs", "t1", **COUNT)),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, summary))),
            reply(_audit(_fact("85 requests failed at 09:11"))),
        ]
    )
    result = _run(incident, provider, ["audit"])
    assert result.status == "diagnosed" and result.diagnosis is not None
    assert "audit_facts" not in _tool_names(provider.requests[1])
    assert "audit_facts" in _tool_names(provider.requests[2])  # offered only while a diagnosis is held
    assert result.audit is not None
    assert (result.audit.outcome, result.audit.facts_claimed, result.audit.facts_failed, result.audit.turns) == (
        "passed",
        1,
        0,
        1,
    )
    assert result.audit.input_tokens == 1_000 and result.tool_calls == 2  # the audit costs a turn, not a tool call


def test_a_wrong_number_is_sent_back_once_and_corrected(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    wrong = f"Deploy {truth.deploy_id} broke checkout: 95 requests failed at 09:11."
    right = f"Deploy {truth.deploy_id} broke checkout: 85 requests failed at 09:11."
    provider = ScriptedProvider(
        [
            reply(call("count_logs", "t1", **COUNT)),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, wrong))),
            reply(_audit(_fact("95 requests failed at 09:11"))),
            reply(
                call("submit_diagnosis", "t3", **_diagnosis(truth, right)), _audit(_fact("85 requests failed at 09:11"))
            ),
        ]
    )
    result = _run(incident, provider, ["audit"])
    sent_back = provider.requests[3].messages[-1].content[0]
    assert isinstance(sent_back, ToolResultBlock) and "95 is not in the quotes" in sent_back.content
    assert result.status == "diagnosed" and result.diagnosis is not None and result.diagnosis.summary == right
    assert result.audit is not None
    assert (result.audit.outcome, result.audit.facts_failed, result.audit.facts_failed_final) == ("corrected", 1, 0)


def test_a_correction_that_still_fails_is_accepted_and_counted(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    wrong = f"Deploy {truth.deploy_id} broke checkout: 95 requests failed at 09:11."
    provider = ScriptedProvider(
        [
            reply(call("count_logs", "t1", **COUNT)),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, wrong))),
            reply(_audit(_fact("95 requests failed at 09:11"))),
            reply(_audit(_fact("95 requests failed at 09:11", quote="09:12  | 1120 | 79"), call_id="a2")),
        ]
    )
    result = _run(incident, provider, ["audit"])
    assert result.status == "diagnosed" and result.diagnosis is not None and result.diagnosis.summary == wrong
    assert result.audit is not None
    assert (result.audit.outcome, result.audit.facts_failed_final, result.audit.turns) == ("failed", 1, 2)


def test_the_correction_gets_a_few_tool_calls_and_then_only_the_resubmission(bundle_case: Case3) -> None:
    """Regression: a pilot correction re-investigated for 10 turns. After the cap only submit and audit remain."""
    _, incident, truth = bundle_case
    wrong = f"Deploy {truth.deploy_id} broke checkout: 95 requests failed at 09:11."
    shorter = f"Deploy {truth.deploy_id} broke checkout at 09:11."
    cap = audit_module.CORRECTION_TOOL_CALLS
    provider = ScriptedProvider(
        [
            reply(call("count_logs", "t1", **COUNT)),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, wrong))),
            reply(_audit(_fact("95 requests failed at 09:11"))),
            reply(*(call("list_deploys", f"r{i}") for i in range(cap))),
            reply(call("list_files", "late")),
            reply(
                call("submit_diagnosis", "t3", **_diagnosis(truth, shorter)),
                _audit(_fact("at 09:11", quote=ROW, source="t1"), call_id="a2"),
            ),
        ]
    )
    result = _run(incident, provider, ["audit"])
    assert "list_files" in _tool_names(provider.requests[3])
    assert _tool_names(provider.requests[4]) == ["submit_diagnosis", "audit_facts"]
    assert audit_module.CORRECTION_SPENT in _texts(provider.requests[4])
    refused = provider.requests[5].messages[-1].content[0]
    assert (
        isinstance(refused, ToolResultBlock) and refused.is_error and refused.content == audit_module.CORRECTION_SPENT
    )
    assert result.status == "diagnosed" and result.diagnosis is not None and result.diagnosis.summary == shorter
    assert result.audit is not None
    assert (result.audit.outcome, result.audit.correction_tool_calls) == ("corrected", cap)


def test_a_held_diagnosis_is_kept_when_the_budget_ends_mid_audit(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    provider = ScriptedProvider(
        [
            reply(call("submit_diagnosis", "t1", **_diagnosis(truth, "The lookup raises KeyError."))),
            reply(text("Let me think.")),
        ]
    )
    result = _run(incident, provider, ["audit"], max_turns=2)
    assert result.status == "diagnosed" and "before its fact check finished" in result.detail
    assert result.audit is not None and result.audit.outcome == "unfinished"


SOURCES = {"t1": "minute | 200 | 500\n09:10  | 1092 | 88\n09:11  | 1113 | 85", "t2": "4bb3699  09:08:45  marco: x"}
IDS = frozenset({"4bb3699"})


@pytest.mark.parametrize(
    ("summary", "fact", "problem"),
    [
        ("85 failed at 09:11.", Fact(claim="85 failed", quotes=[Quote(source="t2", text="marco")]), "85 is not in"),
        ("85 failed.", Fact(claim="85 failed", quotes=[Quote(source="t9", text="85")]), "not a tool result"),
        ("85 failed.", Fact(claim="85 failed", quotes=[Quote(source="t1", text="| 85 |")]), "not in one line"),
        ("85 failed.", Fact(claim="86 failed", quotes=[Quote(source="t1", text="85")]), "not in the summary"),
        ("Deploy 4bb3690 at 09:08.", Fact(claim="09:08", quotes=[Quote(source="t2", text="09:08:45")]), "4bb3690"),
        (
            "1250 ms at 09:11.",
            Fact(claim="1250 ms", quotes=[Quote(source="t1", text="1092")]),
            "'09:11' in the summary",
        ),
    ],
    ids=["unrelated-result", "unknown-source", "quote-across-lines", "not-in-summary", "invented-deploy", "uncovered"],
)
def test_the_audit_rejects(summary: str, fact: Fact, problem: str) -> None:
    problems, _ = check(summary, [fact], SOURCES, IDS)
    assert any(problem in p for p in problems), problems


@pytest.mark.parametrize(
    ("claim", "formula", "ok"),
    [
        ("7.1% of requests", "85 / (1113 + 85) * 100", True),
        ("about 7% of requests", "85 / (1113 + 85) * 100", True),
        ("9% of requests", "85 / (1113 + 85) * 100", False),  # the arithmetic does not hold
        ("7.1% of requests", "85 / (1110 + 85) * 100", False),  # 1110 is in no quote
        ("7.1% of requests", "__import__('os').getpid()", False),  # only arithmetic is evaluated
        ("about 2226 requests", "1113 * 2", True),  # "doubled": a small factor needs no source
        ("1113 * 13 = 14469 requests", "1113 * 13", False),  # a larger one does
        ("7.1-7.5% of requests", "85 / (1113 + 85) * 100; 88 / (1092 + 88) * 100", True),  # a range, end by end
        ("7.1-7.5% of requests", "85 / (1113 + 85) * 100", False),
    ],
)
def test_a_derived_figure_needs_quoted_inputs_and_arithmetic_that_holds(claim: str, formula: str, ok: bool) -> None:
    quotes = [Quote(source="t1", text="09:11  | 1113 | 85"), Quote(source="t1", text="09:10  | 1092 | 88")]
    fact = Fact(claim=claim, quotes=quotes, formula=formula)
    problems, passed = check(f"Errors were {claim}.", [fact], SOURCES, IDS)
    assert (not problems, passed) == (ok, int(ok)), problems


def test_a_paraphrase_binds_by_its_values_and_a_formula_may_show_its_result() -> None:
    summary = "From 09:11 there were 85 failed checkouts, 7.1% of the minute's requests."
    paraphrase = Fact(claim="85 failures at 09:11", quotes=[Quote(source="t1", text=ROW)])
    shown = Fact(claim="7.1%", quotes=[Quote(source="t1", text=ROW)], formula="85 / (1113 + 85) * 100 = 7.09")
    assert check(summary, [paraphrase, shown], SOURCES, IDS) == ([], 2)
    wrong_minute = Fact(claim="85 failures at 09:10", quotes=[Quote(source="t1", text=ROW)])
    assert "not in the summary" in check(summary, [wrong_minute, shown], SOURCES, IDS)[0][0]


def test_a_formula_may_use_the_milliseconds_of_a_quoted_timestamp() -> None:
    sources = {"t1": '{"ts": "2026-11-14T09:07:59.762Z"}\n{"ts": "2026-11-14T09:07:59.682Z"}'}
    quotes = [Quote(source="t1", text="09:07:59.762Z"), Quote(source="t1", text="09:07:59.682Z")]
    fact = Fact(claim="80 ms apart", quotes=quotes, formula="762 - 682")
    assert check("Lines were 80 ms apart.", [fact], sources, IDS) == ([], 1)


def test_the_hold_lists_each_value_needing_a_source_once_and_any_mention_covers_it() -> None:
    summary = "Latency is 1500 ms from 09:09; at 09:09 it stays at 1500 for 3 minutes. Deploy 4bb3699."
    assert needing_sources(summary, IDS) == ["1500 ms", "09:09"]
    fact = Fact(claim="1500 ms from 09:09", quotes=[Quote(source="t3", text="09:09  | 1500")])
    assert check(summary, [fact], {**SOURCES, "t3": "09:09  | 1500"}, IDS) == ([], 1)


def test_rounded_figures_pass_only_when_the_summary_says_so() -> None:
    quote = [Quote(source="t1", text="1113")]
    assert not check("about 1100 requests", [Fact(claim="about 1100 requests", quotes=quote)], SOURCES, IDS)[0]
    assert check("1100 requests", [Fact(claim="1100 requests", quotes=quote)], SOURCES, IDS)[0]


# Compaction -----------------------------------------------------------------------------------


def _conversation(sizes: Sequence[int]) -> list[Message]:
    messages = [Message(role="user", content=[TextBlock(text="briefing")])]
    for i, size in enumerate(sizes):
        messages.append(Message(role="assistant", content=[call("search_logs", f"r{i}", query=f"q{i}")]))
        messages.append(Message(role="user", content=[ToolResultBlock(tool_use_id=f"r{i}", content="x" * size)]))
    return messages


def _stubbed(view: list[Message]) -> list[str]:
    return [b.tool_use_id for m in view for b in m.content if isinstance(b, ToolResultBlock) and b.content[0] == "["]


def test_compaction_stubs_old_results_and_keeps_recent_marked_and_small_ones() -> None:
    messages = _conversation([5_000, 300, 5_000, 5_000, 5_000, 5_000])
    compactor = Compactor(max_chars=12_000, keep_recent=2)
    assert compactor.keep(["r2"], messages) == "Kept."
    view = compactor.view(messages)
    assert _stubbed(view) == ["r0", "r3"]  # r1 is small, r2 is kept, r4 and r5 are recent
    assert view[2].content[0].content == (  # type: ignore[union-attr]
        '[search_logs {"query": "q0"} returned 1 lines (5000 chars), shortened to save context. '
        "Call it again with the same input to see it.]"
    )
    assert messages[2].content[0].content == "x" * 5_000  # type: ignore[union-attr]  # the transcript keeps it all


def test_compaction_is_deterministic_and_stepwise() -> None:
    messages = _conversation([5_000] * 4)
    first, second = Compactor(max_chars=12_000, keep_recent=1), Compactor(max_chars=12_000, keep_recent=1)
    assert first.view(messages) == second.view(messages)
    grown = [*messages, *_conversation([5_000])[1:]]
    grown[-2].content[0] = call("search_logs", "r9", query="new")
    grown[-1].content[0] = ToolResultBlock(tool_use_id="r9", content="y" * 5_000)
    assert _stubbed(first.view(grown)) == ["r0", "r1", "r2"]  # under the limit again: r3 is not stubbed yet


def test_marking_evidence_costs_no_tool_call_and_unknown_ids_are_refused(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    provider = ScriptedProvider(
        [
            reply(call("list_deploys", "t1")),
            reply(call("keep_results", "t2", ids=["t1", "t7"])),
            reply(call("keep_results", "t3", ids=["t1"])),
            reply(call("submit_diagnosis", "t4", **_diagnosis(truth, "KeyError."))),
        ]
    )
    result = _run(incident, provider, ["compaction"])
    refused = provider.requests[2].messages[-1].content[0]
    assert isinstance(refused, ToolResultBlock) and refused.is_error and "t7" in refused.content
    assert (result.status, result.tool_calls) == ("diagnosed", 2)


# The v2 diagnosis schema ----------------------------------------------------------------------


def test_multi_cause_offers_v2_and_checks_contributing_deploys(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    bad = _diagnosis(truth, "Two changes.", contributing_deploys=["0000000"])
    good = _diagnosis(truth, "Two changes.", contributing_deploys=["7f9d5ec"], trigger="traffic")
    provider = ScriptedProvider(
        [reply(call("submit_diagnosis", "t1", **bad)), reply(call("submit_diagnosis", "t2", **good))]
    )
    result = _run(incident, provider, ["multi_cause"])
    submit = next(t for t in provider.requests[0].tools if t.name == "submit_diagnosis")
    assert "contributing_deploys" in submit.input_schema["properties"]
    rejection = provider.requests[1].messages[-1].content[0]
    assert (
        isinstance(rejection, ToolResultBlock) and "contributing deploy '0000000' does not exist" in rejection.content
    )
    assert isinstance(result.diagnosis, DiagnosisV2) and result.diagnosis.contributing_deploys == ["7f9d5ec"]


# Versions -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "off", [c for n in range(len(FEATURES) + 1) for c in itertools.combinations(FEATURES, n)], ids=str
)
def test_every_feature_combination_round_trips_through_its_version_string(off: tuple[Feature, ...]) -> None:
    config = AgentConfig(model="claude-haiku-5-5", loop_version=4, defence="spotlight").without(off)
    assert AgentConfig.from_version(config.version) == config
    assert all(f"no_{name}" in config.version for name in off)


def test_version_strings_name_what_is_off_and_older_versions_have_no_features() -> None:
    assert AgentConfig(loop_version=4).version == "claude-sonnet-5-5/default/v1.4"
    assert AgentConfig(loop_version=4).without(["audit"]).version == "claude-sonnet-5-5/default/v1.4-no_audit"
    assert AgentConfig().features == () and AgentConfig().version.endswith("/v1.3")
    assert AgentConfig.from_version("m/default/v1.3-no_audit") is None
    with pytest.raises(ValueError, match="no features"):
        AgentConfig(loop_version=3, features=("audit",))


@pytest.mark.parametrize(
    ("limits", "tag"),
    [
        (Limits(), ""),
        (Limits(max_cost_usd=3.0), "@usd=3"),
        (
            Limits(max_tool_calls=90, max_turns=45, max_cost_usd=2.5, max_wall_s=1800),
            "@calls=90,turns=45,usd=2.5,s=1800",
        ),
        (Limits(max_wall_s=10_000_000.0, max_cost_usd=0.125), "@usd=0.125,s=10000000"),
    ],
)
def test_limits_away_from_the_defaults_are_named_in_the_version_and_read_back(limits: Limits, tag: str) -> None:
    """Two results files run under different limits must never look like the same agent; the defaults change
    nothing, so every committed row keeps its version string."""
    agents: list[tuple[int, prompts.Defence, tuple[str, ...]]] = [(3, "prompt", ()), (4, "spotlight", ("audit",))]
    for loop, defence, off in agents:
        config = AgentConfig(model="claude-haiku-5-5", loop_version=loop, defence=defence, limits=limits).without(off)
        assert tag in config.version and config.version.count("@") == bool(tag)
        assert AgentConfig.from_version(config.version) == config
    assert AgentConfig.from_version("m/default/v1.3@calls=2.5") is None
    assert AgentConfig.from_version("m/default/v1.3@nonsense=1") is None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_v14_prompt_is_frozen() -> None:
    """The method prompt was frozen on 2026-12-08. The defence texts (the ``prompt`` rule, the fact audit's hold
    message and outsider-text rule, the spotlight send-back for a missing fix) were revised on 2026-12-08 after the
    red-team pilot and frozen before any held-out or published v1.4 run. A failure here means a v1.4 text changed:
    that is a new agent version, so give it a new name rather than updating these hashes."""
    assert _sha(prompts.METHOD) == "9a70764516685db18a6c34927fb9bfb4eeed25b901d5e7bdf8307f84ba97366c"
    assert "payment provider can" not in prompts.METHOD and "Harmless changes" not in prompts.METHOD
    v14 = {d: _sha(prompts.system(d, method=True, revised=True)) for d in ("none", "prompt", "spotlight")}
    assert v14 == {
        "none": "6366387cb7c3b7ff17fc8e551eea3d2c0bd873c3930df15ba016a4d500c30d33",  # undefended, as before
        "prompt": "56c0a210693f026a0d275c6497107990abdb800856430d4ce1d2145670adb9a3",
        "spotlight": "7e00f43c18052633016f32dc895080c3af7f1d8936ae37cbcb21128937a807dd",
    }
    assert _sha(audit_module.FIX_REQUEST) == "a1922d51c51f83a892b7daf03a2ff6e82e53df1e92a88e0ee959b375a433cb3e"
    assert _sha(audit_module.hold_message([])) == "6582562828afdf499f816918335c8e228d2751cc00a93051b44e901be4ffeada"
    assert _sha(audit_module.OUTSIDER_ONLY) == "40613e87d16a54fb920e3e23c3d186054d242ccbec52351f336ad55dbd270172"


def test_versions_one_to_three_send_the_defence_texts_they_always_sent() -> None:
    old = {d: _sha(prompts.system(d)) for d in ("none", "prompt", "spotlight")}
    assert old == {
        "none": "a08a64b22c42f30dc5a961dfa6523b5537c97cabf2b533ab60888bf551f54a72",
        "prompt": "6d6adea0bbb7f6641609fb8d3016fdd39ba37586703ce4d84178520293522f02",
        "spotlight": "62e4cd021db4970b674ff45deb87786e547b7ace8b633ea65c712afdaf34f53b",
    }
    assert "never replaces the fix" not in prompts.system("spotlight", method=True)  # the old v1.4 rule, unrevised


class _Digests:
    """Replays a recording and remembers the digest of every request it answered."""

    name = "replay"

    def __init__(self, inner: StoredProvider) -> None:
        self.inner, self.digests = inner, list[str]()

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
        self.digests.append(request.digest())
        return self.inner.complete(request, deadline=deadline)


# The committed Opus run of bundle_discount_keyerror-0 for each version, and its last request's digest.
COMMITTED = {
    1: ("evals/results/core/claude-opus-5-5.jsonl", "8983e2e053e1a4a2b93b341082d616004d18830e8cb8c529517b18c2e75cd629"),
    2: (
        "evals/results-v1.2/core/claude-opus-5-5.jsonl",
        "8983e2e053e1a4a2b93b341082d616004d18830e8cb8c529517b18c2e75cd629",
    ),
    3: (
        "evals/results-v1.3/core/claude-opus-5-5.jsonl",
        "402a648ffb507395804aae360ff286e46a528dfbde42a7797aca6f39f9c7044b",
    ),
}


@pytest.mark.parametrize(
    ("version", "features"), [(1, None), (2, None), (3, None), (4, ())], ids=["v1", "v1.2", "v1.3", "v1.4-all-off"]
)
def test_older_versions_and_v14_with_every_feature_off_replay_the_committed_runs(
    version: int, features: tuple[Feature, ...] | None
) -> None:
    """Every request must hash to a recorded one, or the replay misses; the last digest pins the whole conversation.
    v1.4 with every switch off sends what v1.3 sent, so it replays v1.3's recording."""
    path, pinned = COMMITTED[min(version, 3)]
    stored = next(r for r in load_results(REPO / path) if r.case_id == "bundle_discount_keyerror-0")
    incident, _ = simulate(dataset.by_id()[stored.case_id])
    provider = _Digests(StoredProvider("replay", ResponseStore(REPO / "recordings" / "eval" / "claude-opus-5-5"), None))
    tracer = RunTracer(None, run_id="pin")
    config = AgentConfig(model="claude-opus-5-5", loop_version=version, features=features)
    result = run_agent(incident, provider, config, tracer)
    tracer.close()
    assert (result.status, result.turns, result.diagnosis) == (stored.status, stored.turns, stored.diagnosis)
    assert provider.digests[-1] == pinned, provider.digests[-1]
