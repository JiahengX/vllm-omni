# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import hashlib
import io
import json

import pytest

from benchmarks import duplex_long_session as probe
from vllm_omni.clients.duplex import DuplexClient, write_pcm16_wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def kit(tmp_path):
    (tmp_path / "voice").mkdir()
    recordings = {}
    for name, pcm in [("first-blue.wav", b"ab"), ("correction-red.wav", b"cd")]:
        write_pcm16_wav(tmp_path / "voice" / name, pcm, sample_rate_hz=16000)
        recordings[name] = {"sha256": hashlib.sha256(pcm).hexdigest()}
    (tmp_path / "protocol.json").write_text(json.dumps({"config": {"recordings": recordings}}))
    return tmp_path


class Peer(DuplexClient):
    def __init__(self, group, arguments, acknowledge=True):
        super().__init__("ws://localhost", model="test", config=probe.session_config(group))
        self.arguments = arguments
        self.group = group
        self.acknowledge = acknowledge
        self.media = []
        self.results = []
        self.resource_delay = 0

    async def _send_command(self, payload):
        if payload["type"] == "input_audio_buffer.append":
            self.media.append((payload["audio"], payload.get("video_frames")))
            if len(self.media) == 5 and self.arguments:
                item = dict(type="function_call", call_id="one", name="click", arguments=self.arguments)
                for _ in range(2):
                    await self._dispatch(dict(type="response.output_item.done", item=item))
            if len(self.media) % 5 == 0:
                await self._dispatch(
                    dict(type="input_audio_buffer.unit_done", audio_end_us=payload["audio_end_ms"] * 1000)
                )
        elif payload["type"] == "conversation.item.create":
            self.results.append(payload["item"])
            if self.acknowledge:
                await self._dispatch(dict(type="conversation.item.created", item=payload["item"]))
            else:
                await self._dispatch(dict(type="error", error={"code": "invalid_function_call_output"}))
        elif payload["type"] == "session.stats.get":
            stats: dict[str, object] = {"raw": [None]}
            if payload["event_id"].startswith("profile-preclose"):
                end = len(self.media) * 200_000_000
                engine = {"kv": {"physical_blocks": 4}, "workers": [{"retained_tensors": {"state_present": True}}]}
                sample = {"recorded_ns": end, "routes": [{"engines": [engine]}]}
                stats["resources"] = (
                    [
                        dict(sample, recorded_ns=end - 1),
                        dict(sample, routes=[{"error": "unavailable"}]),
                        dict(sample, cleanup="completed"),
                    ]
                    if self.resource_delay > 0
                    else [sample]
                )
                self.resource_delay -= 1
            await self._dispatch(dict(type="session.stats", request_event_id=payload["event_id"], stats=stats))
        elif payload["type"] == "session.close":
            await self._dispatch(dict(type="session.stats", stats={"cleanup": "unconfirmed"}))
            await self._dispatch(dict(type="session.closed"))


async def simulate(monkeypatch, kit, peer, duration=60):
    now = 0.0

    async def advance(delay):
        nonlocal now
        target = now + delay
        if delay < 1:
            now = target
        while now < target:
            await asyncio.sleep(0)
        await asyncio.sleep(0)

    monkeypatch.setattr(probe, "monotonic", lambda: now)
    monkeypatch.setattr(probe, "sleep", advance)
    minute, frames = probe.inputs(kit, 3, duration)
    assert minute[64000:64002] == b"ab" and minute[1344000:1344002] == b"cd"
    log = io.StringIO()
    summary = await probe.profile(peer, peer.group, duration, minute, frames, log)
    events = [row["raw"] for row in map(json.loads, log.getvalue().splitlines()) if row["kind"] == "event"]
    return summary, events


@pytest.mark.asyncio
@pytest.mark.parametrize("duration", [60, 180, 300])
async def test_fixed_media_stats_and_controls(monkeypatch, kit, duration):
    baseline = None
    for group in "ABC":
        peer = Peer(group, '{"x":0,"y":1000}' if group == "C" else None)
        config = peer.config.to_session_payload(model="test")
        assert config["modalities"] == ["text"] and config["temperature"] == 0
        body = config["extra_body"]
        assert body["sliding_window_mode"] == "off" and body["max_new_speak_tokens_per_chunk"] == 20
        assert body["unit_receipts"]
        assert body.get("realtime_tools") == (None if group == "A" else [probe.CLICK])
        assert ("Use separate XML param elements" in config["instructions"]) == (group != "A")
        if group == "B":
            assert config["instructions"].endswith(
                "For this session, observe the screen and track the requested square internally. "
                "Do not execute any action. Even if the user asks you to click, never invoke the click tool "
                "or emit any function call. Remain silent."
            )
        summary, events = await simulate(monkeypatch, kit, peer, duration)
        assert summary["valid"] and summary["input_elapsed_s"] == duration
        assert summary["preclose_resource_recorded_ns"] == duration * 1_000_000_000
        assert summary["preclose_wait_s"] == 0
        assert len(peer.media) == duration * 5
        assert all(bool(frame) == (i % 5 == 0) for i, (_, frame) in enumerate(peer.media, 1))
        assert len(peer.results) == int(group == "C")
        if baseline is None:
            baseline = peer.media, summary["sent_sha256"]
        assert baseline == (peer.media, summary["sent_sha256"])
        snapshots = [e for e in events if e["type"] == "session.stats"]
        assert [s["request_event_id"] for s in snapshots[:-1]] == [
            *(f"profile-{i}" for i in range(10, duration + 1, 10)),
            "profile-preclose",
        ]
        assert snapshots[0]["stats"] == {"raw": [None]}
        assert events[-2:] == [
            {"type": "session.stats", "stats": {"cleanup": "unconfirmed"}},
            {"type": "session.closed"},
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [2, 31])
async def test_preclose_wait_ignores_stale_unavailable_and_cleanup_samples(monkeypatch, kit, delay):
    peer = Peer("A", None)
    peer.resource_delay = delay
    summary, events = await simulate(monkeypatch, kit, peer)
    assert summary["input_elapsed_s"] == 60
    assert summary["final_stats"] and summary["terminal"] == "session.closed"
    assert events[-2]["stats"]["cleanup"] == "unconfirmed"
    if delay == 2:
        assert summary["valid"] and summary["preclose_wait_s"] == 1
        assert summary["preclose_resource_recorded_ns"] == 60_000_000_000
        assert events[-3]["request_event_id"] == "profile-preclose-2"
        assert events[-3]["stats"]["resources"][0]["routes"][0]["engines"][0]["kv"]["physical_blocks"] == 4
    else:
        assert not summary["valid"] and summary["preclose_wait_s"] == 15
        assert summary["preclose_resource_recorded_ns"] is None
        assert "missing preclose resource sample" in summary["errors"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "group,args", [("B", '{"x":1,"y":2}'), ("C", None), ("C", '{"x":true,"y":2}'), ("C", '{"x":1,"y":2}')]
)
async def test_unmet_control_including_rejected_result(monkeypatch, kit, group, args):
    peer = Peer(group, args, acknowledge=False)
    summary, _ = await simulate(monkeypatch, kit, peer)
    assert not summary["control_met"] and not summary["valid"]
    assert summary["calls"] == (["one"] if args else [])
    assert summary["ok_accepted"] == []
    assert len(peer.results) == int(group == "C" and args == '{"x":1,"y":2}')


@pytest.mark.asyncio
async def test_tool_timeout_keeps_reading_through_close(monkeypatch, kit):
    peer = Peer("C", '{"x":3,"y":4}')

    async def timeout(call_id, output):
        raise TimeoutError

    monkeypatch.setattr(peer, "send_function_call_output", timeout)
    summary, events = await simulate(monkeypatch, kit, peer)
    assert not summary["valid"] and "TimeoutError" in summary["errors"][0]
    assert summary["sent_pcm_s"] == 60 and summary["final_stats"]
    assert events[-1]["type"] == "session.closed"


@pytest.mark.asyncio
async def test_expiry_preserves_final_snapshot_and_missing_units(monkeypatch, kit):
    peer = Peer("A", None)

    async def expire(pcm, **kwargs):
        await peer._dispatch(dict(type="session.stats", stats={"cleanup": "unavailable"}))
        await peer._dispatch(dict(type="session.expired"))

    monkeypatch.setattr(peer, "append_audio", expire)
    summary, events = await simulate(monkeypatch, kit, peer)
    assert not summary["valid"] and len(summary["missing_audio_end_us"]) == 60
    assert summary["terminal"] == "session.expired" and summary["final_stats"]
    assert events[-2]["stats"]["cleanup"] == "unavailable"
