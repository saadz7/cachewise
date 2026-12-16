import json
from types import SimpleNamespace

import pytest

from cachewise import CacheSimulator, Call, Recorder, analyze
from cachewise.blocks import flatten, positions
from cachewise.cli import main
from cachewise.pricing import MODELS, UnknownModel, spec_for
from cachewise.trace import parse_trace

LONG = "Answer from the order system and quote the invoice number. " * 100
AUTO = {"type": "ephemeral"}


def request(messages=None, **extra):
    base = {
        "model": "claude-sonnet-5-5",
        "cache_control": AUTO,
        "system": LONG,
        "messages": messages or [{"role": "user", "content": "hello"}],
    }
    return {**base, **extra}


def turns(n):
    out = []
    for i in range(n):
        out += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return out + [{"role": "user", "content": f"q{n}"}]


def codes(*requests, gap=10):
    return [f.code for f in analyze([Call(r, i * gap) for i, r in enumerate(requests)]).findings]


# --- simulator -------------------------------------------------------------------------


def test_second_turn_reads_what_the_first_wrote():
    cache = CacheSimulator()
    first = cache.send(Call(request(turns(0)), 0))
    second = cache.send(Call(request(turns(1)), 10))
    assert first.read == 0 and first.write_5m == first.total
    assert second.read == first.total
    assert second.read + second.write_5m == second.total


def test_entries_expire_and_hits_refresh_them():
    cache = CacheSimulator()
    cache.send(Call(request(), 0))
    assert cache.send(Call(request(), 290)).read > 0
    assert cache.send(Call(request(), 580)).read > 0  # alive only because of the hit at 290
    assert cache.send(Call(request(), 1000)).read == 0


def test_one_hour_entries_outlive_five_minutes():
    cache = CacheSimulator()
    hour = request(cache_control={"type": "ephemeral", "ttl": "1h"})
    assert cache.send(Call(hour, 0)).write_1h > 0
    assert cache.send(Call(hour, 3000)).read > 0


def test_short_prefixes_are_not_cached():
    cache = CacheSimulator()
    tiny = request(system="be brief")
    for at in (0, 1):
        outcome = cache.send(Call(tiny, at))
        assert outcome.read == outcome.write_5m == 0


def test_mixed_lifetimes_are_billed_in_order():
    blocks = [{"type": "text", "text": LONG, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    outcome = CacheSimulator().send(Call(request(system=blocks), 0))
    assert outcome.write_1h > 0 and outcome.write_5m > 0 and outcome.uncached == 0


@pytest.mark.parametrize(("added", "hit"), [(19, True), (20, False)])
def test_lookback_window_is_twenty_positions(added, hit):
    def blocks(n):
        return [{"role": "user", "content": [{"type": "text", "text": f"part {i}"} for i in range(n)]}]

    cache = CacheSimulator()
    cache.send(Call(request(blocks(1)), 0))
    assert (cache.send(Call(request(blocks(1 + added)), 1)).read > 0) is hit


def test_parallel_tool_results_count_as_one_position():
    results = [{"type": "tool_result", "tool_use_id": str(i), "content": "ok"} for i in range(30)]
    content = [{"type": "text", "text": "start"}, *results]
    blocks = flatten({"model": "x", "messages": [{"role": "user", "content": content}]})
    assert positions(blocks)[-1] == 1


def test_reported_usage_sets_the_total():
    usage = {"input_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 5900}
    assert CacheSimulator().send(Call(request(), 0, usage)).total == 6000


def test_string_and_block_content_are_the_same_prefix():
    cache = CacheSimulator()
    cache.send(Call(request([{"role": "user", "content": "hi"}]), 0))
    same = request([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert cache.send(Call(same, 1)).uncached == 0


# --- diagnosis -------------------------------------------------------------------------


def test_clean_conversation_has_no_findings():
    assert codes(*(request(turns(n)) for n in range(5))) == []


def test_timestamp_in_system_prompt():
    a, b = (request(system=f"Now: 2026-03-02T09:0{i}:00. {LONG}") for i in range(2))
    report = analyze([Call(a, 0), Call(b, 60)])
    (finding,) = report.findings
    assert finding.code == "VOLATILE_CONTENT" and finding.path == "system[0]"
    assert report.cost_after_fixes < report.cost_as_sent


def test_reordered_tools():
    tools = [{"name": n, "description": LONG, "input_schema": {"type": "object"}} for n in "ab"]
    assert codes(request(tools=tools), request(tools=tools[::-1])) == ["TOOLS_REORDERED"]


def test_every_cause_is_reported_at_once():
    tools = [{"name": n, "description": LONG, "input_schema": {"type": "object"}} for n in "ab"]
    a = request(tools=tools, system=f"Now: 2026-03-02T09:00:00. {LONG}")
    b = request(tools=tools[::-1], system=f"Now: 2026-03-02T09:01:00. {LONG}", tool_choice={"type": "any"})
    assert codes(a, b) == ["TOOLS_REORDERED", "VOLATILE_CONTENT", "SETTING_CHANGED"]


def test_key_order():
    a = {"name": "t", "description": LONG, "input_schema": {}}
    b = {"description": LONG, "name": "t", "input_schema": {}}
    assert codes(request(tools=[a]), request(tools=[b])) == ["KEY_ORDER"]


def test_edited_and_trimmed_history():
    edited = turns(2)
    edited[1] = {"role": "assistant", "content": "rewritten"}
    assert codes(request(turns(2)), request(edited)) == ["HISTORY_EDITED"]
    assert codes(request(turns(2)), request(turns(1)[:1])) == ["PREFIX_REMOVED"]


def test_settings_and_model_changes():
    assert codes(request(), request(tool_choice={"type": "any"})) == ["SETTING_CHANGED"]
    assert codes(request(), request(model="claude-opus-5-5")) == ["MODEL_CHANGED"]


def test_tool_choice_keeps_an_explicit_system_breakpoint():
    system = [{"type": "text", "text": LONG, "cache_control": AUTO}]
    cache = CacheSimulator()
    cache.send(Call(request(system=system), 0))
    assert cache.send(Call(request(system=system, tool_choice={"type": "any"}), 1)).read > 0


def test_expiry_and_lookback_are_told_apart():
    assert codes(request(), request(), gap=900) == ["EXPIRED"]
    assert codes(request(turns(0)), request(turns(15))) == ["LOOKBACK"]


def test_single_request_checks():
    plain = request()
    del plain["cache_control"]
    assert codes(plain) == ["NO_BREAKPOINT"]
    assert codes(request(system="be brief")) == ["BELOW_MINIMUM"]
    marked = [{"type": "text", "text": LONG, "cache_control": AUTO} for _ in range(5)]
    assert "TOO_MANY_BREAKPOINTS" in codes(request(system=marked))
    hour_last = request(cache_control={"type": "ephemeral", "ttl": "1h"}, system=marked[:1])
    assert "TTL_ORDER" in codes(hour_last)


def test_sessions_are_compared_separately():
    a, b = request(system="A" + LONG), request(system="B" + LONG)
    calls = [Call(r, i, session=s) for i, (r, s) in enumerate([(a, "a"), (b, "b"), (a, "a"), (b, "b")])]
    assert analyze(calls).findings == []


# --- pricing, traces, recorder, CLI ----------------------------------------------------


def test_cost_matches_the_published_prices():
    million = 1_000_000
    opus = MODELS["claude-opus-5-5"]
    assert opus.cost(read=million, write_5m=0, write_1h=0, uncached=0) == pytest.approx(0.20)
    assert opus.cost(read=0, write_5m=million, write_1h=0, uncached=0) == pytest.approx(5.00)
    assert opus.cost(read=0, write_5m=0, write_1h=million, uncached=0) == pytest.approx(8.00)
    haiku = MODELS["claude-haiku-5-5"]
    assert haiku.cost(read=0, write_5m=0, write_1h=0, uncached=100_000) == pytest.approx(0.01)
    assert haiku.cost(read=0, write_5m=0, write_1h=0, uncached=200_000) == pytest.approx(0.10)


def test_model_lookup():
    assert spec_for("claude-haiku-4-5-20251001") is MODELS["claude-haiku-4-5"]
    with pytest.raises(UnknownModel):
        spec_for("gpt-4")


def test_trace_errors_name_the_line():
    with pytest.raises(ValueError, match="line 2"):
        parse_trace([json.dumps(request()), "{oops"])


def test_recorder_round_trip(tmp_path):
    usage = SimpleNamespace(input_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=1500)
    client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(usage=usage, text="ok")), api_key="k"
    )
    path = tmp_path / "trace.jsonl"
    recorder = Recorder(client, path)
    assert recorder.messages.create(**request()).text == "ok"
    assert recorder.api_key == "k"
    (call,) = parse_trace(path.read_text().splitlines())
    assert call.usage["cache_creation_input_tokens"] == 1500
    assert "api_key" not in path.read_text()


def test_cli(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(request(turns(n))) for n in range(4)))
    assert main([str(path), "--json", "--min-hit-rate", "0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["calls"] == 4
    assert main([str(path), "--min-hit-rate", "0.99"]) == 1
    assert main([str(tmp_path / "missing")]) == 2
