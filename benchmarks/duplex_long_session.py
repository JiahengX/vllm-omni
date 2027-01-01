# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-clock MiniCPM-o 5.5 Thinker-only probe for #13126.

Use the extracted EddieTzy vlive-inputs-v1 directory. Screen, click schema
and pacing follow #13137. Layouts move every 10 s, with speech at 2 and
42 s of each minute regardless of responses. Compare sent_sha256 across
groups. Raw stats preserve missing values and unconfirmed pool releases.
"""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import random
from asyncio import sleep
from pathlib import Path
from time import monotonic

from PIL import Image, ImageDraw

from vllm_omni.clients.duplex import DuplexClient, SessionConfig, read_pcm16_wav

COLOURS = {"blue": (40, 90, 230), "red": (215, 40, 40), "green": (30, 150, 70), "yellow": (240, 200, 30)}
COORDINATES = "x and y run from 0 to 1000, from the top left corner of the screen."
CLICK = {
    "type": "function",
    "name": "click",
    "description": f"Click the screen at x, y. {COORDINATES}",
    "parameters": {
        "type": "object",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x", "y"],
    },
}


def session_config(group: str) -> SessionConfig:
    instructions = (
        "You see a computer screen and hear the user. Track the centre of the requested square "
        f"whenever it moves or the requested colour changes. {COORDINATES} Stay silent otherwise. "
    )
    body: dict[str, object] = {
        "unit_receipts": True,
        "force_listen_count": 0,
        "silence_continuation": False,
        "max_new_speak_tokens_per_chunk": 20,
        "sliding_window_mode": "off",
    }
    if group != "A":
        body["realtime_tools"] = [CLICK]
        instructions += (
            "Use separate XML param elements for x and y. Do not mix JSON syntax into XML parameter values. "
        )
    instructions += {
        "A": "Never call any tool.",
        "B": (
            "For this session, observe the screen and track the requested square internally. "
            "Do not execute any action. Even if the user asks you to click, never invoke the click tool "
            "or emit any function call. Remain silent."
        ),
        "C": "Use the click tool to click that centre.",
    }[group]
    return SessionConfig(
        modalities=("text",), temperature=0, instructions=instructions, overlap_policy="listen_only", extra_body=body
    )


def inputs(directory: Path, seed: int, duration: int):
    recordings = json.loads((directory / "protocol.json").read_text())["config"]["recordings"]
    first, second = random.Random(f"colours-{seed}").sample(sorted(COLOURS), 2)
    minute = bytearray(60 * 32000)
    for start, name in [(2, f"first-{first}.wav"), (42, f"correction-{second}.wav")]:
        pcm = read_pcm16_wav(directory / "voice" / name)
        if hashlib.sha256(pcm).hexdigest() != recordings[name]["sha256"]:
            raise ValueError(f"PCM checksum mismatch: {name}")
        minute[start * 32000 : start * 32000 + len(pcm)] = pcm

    rng = random.Random(seed)
    grid = [(x, y) for x in range(4) for y in range(3)]
    previous = []
    frames = []
    for _ in range(duration // 10):
        cells = rng.sample(grid, 4)
        while any(a == b for a, b in zip(previous, cells)):
            cells = rng.sample(grid, 4)
        previous = cells
        image = Image.new("RGB", (640, 480), (245, 245, 245))
        draw = ImageDraw.Draw(image)
        for cell, colour in zip(cells, COLOURS.values(), strict=True):
            x, y = (160 * i + 80 + rng.randint(-32, 32) for i in cell)
            draw.rectangle((x - 44, y - 44, x + 44, y + 44), fill=colour)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        frames.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return bytes(minute), frames


def valid_click(item: dict) -> bool:
    try:
        args = json.loads(item["arguments"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        item.get("name") == "click"
        and isinstance(args, dict)
        and all(type(args.get(k)) is int and 0 <= args[k] <= 1000 for k in ("x", "y"))
    )


def resource_time_ns(stats: dict, duration: int) -> int | None:
    """Ledger time since server session open, independent of the client input clock."""
    for sample in reversed(stats.get("resources") or []):
        timestamp = sample.get("recorded_ns")
        if "cleanup" in sample or sample.get("error") or not isinstance(timestamp, int):
            continue
        if timestamp >= duration * 1_000_000_000 and any(
            (engine.get("kv") or {}).get("physical_blocks") is not None
            and any(worker.get("retained_tensors") for worker in engine.get("workers") or [])
            for route in sample.get("routes") or []
            if not route.get("error")
            for engine in route.get("engines") or []
        ):
            return timestamp
    return None


async def profile(client: DuplexClient, group: str, duration: int, minute: bytes, frames: list[str], log):
    sent = hashlib.sha256()
    chunks = 0
    missing = set(range(1_000_000, duration * 1_000_000 + 1, 1_000_000))
    drained = asyncio.Event()
    calls, replied, accepted = set(), set(), set()
    errors = []
    terminal = None
    final_stats = False
    started = monotonic()
    elapsed = 0.0
    resource_ns = wait_s = None

    def record(kind, **data):
        print(json.dumps(dict(at_s=monotonic() - started, kind=kind, **data)), file=log, flush=True)

    def fail(reason):
        errors.append(reason)
        record("failure", reason=reason)

    async def consume():
        nonlocal terminal, final_stats
        async for event in client.events():
            raw = event.raw
            record("event", raw=raw)
            item = raw.get("item") or {}
            if event.type == "input_audio_buffer.unit_done":
                missing.discard(raw.get("audio_end_us"))
            elif event.type == "response.output_item.done" and item.get("type") == "function_call":
                key = item["call_id"]
                if key in calls:
                    continue
                calls.add(key)
                if group == "C" and valid_click(item):
                    try:
                        await asyncio.wait_for(client.send_function_call_output(key, "ok"), 5)
                    except Exception as exc:
                        fail(f"tool result {key}: {exc!r}")
                    else:
                        replied.add(key)
                        record("tool_result", call_id=key, output="ok")
                else:
                    record("unanswered_call", call_id=key)
            elif event.type.startswith("conversation.item.") and item.get("type") == "function_call_output":
                if item.get("call_id") in replied and item.get("output") == "ok":
                    accepted.add(item["call_id"])
            elif event.type == "session.stats" and not raw.get("request_event_id"):
                final_stats = bool(raw.get("stats"))
            elif event.type in ("session.closed", "session.expired"):
                terminal = event.type
                return
            elif event.type == "error":
                fail(str(raw.get("error")))
            elif event.type == "response.done" and raw.get("response", {}).get("status") in ("failed", "incomplete"):
                fail(str(raw["response"].get("status_details")))
            if not missing and (replied == accepted or errors):
                drained.set()

    async def snapshot(label):
        try:
            stats = await client.get_session_stats(event_id=f"profile-{label}", timeout_s=5)
            if not stats:
                fail(f"empty stats {label}")
            return stats
        except Exception as exc:
            fail(f"stats {label}: {exc!r}")
            return {}

    async def periodic():
        for second in range(10, duration + 1, 10):
            await sleep(max(0, started + second - monotonic()))
            await snapshot(second)

    reader = asyncio.create_task(consume())
    polling = asyncio.create_task(periodic())
    try:
        for index in range(duration * 5):
            await sleep(max(0, started + (index + 1) / 5 - monotonic()))
            if reader.done():
                break
            offset = index % 300 * 6400
            pcm = minute[offset : offset + 6400]
            frame = frames[index // 50] if index % 5 == 4 else ""
            await asyncio.wait_for(client.append_audio(pcm, video_frames=[frame] if frame else None), 5)
            elapsed = monotonic() - started
            chunks += 1
            sent.update(pcm)
            sent.update(frame.encode() + b"\0")
            record("append", chunk=chunks)
        if not reader.done():
            await polling
            await asyncio.wait_for(drained.wait(), 10)
    except Exception as exc:
        fail(f"input or drain: {exc!r}")
    finally:
        polling.cancel()
        await asyncio.gather(polling, return_exceptions=True)
        if not reader.done() and not missing and chunks == duration * 5:
            waiting = monotonic()
            attempt = 0
            try:
                async with asyncio.timeout(15):
                    while not reader.done() and monotonic() - waiting < 15:
                        label = f"preclose-{attempt}" if attempt else "preclose"
                        resource_ns = resource_time_ns(await snapshot(label), duration)
                        if resource_ns is not None:
                            record("preclose_resource", request_event_id=f"profile-{label}", recorded_ns=resource_ns)
                            break
                        attempt += 1
                        await sleep(0.5)
            except TimeoutError:
                pass
            except (AttributeError, TypeError) as exc:
                fail(f"invalid resource snapshot: {exc!r}")
            wait_s = monotonic() - waiting
            if resource_ns is None:
                fail("missing preclose resource sample")
        elif not reader.done():
            await snapshot("preclose")
        try:
            await client.close()
            await asyncio.wait_for(reader, 5)
        except Exception as exc:
            fail(f"close or reader: {exc!r}")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    if terminal != "session.closed":
        fail(terminal or "missing terminal event (close timeout or disconnect)")
    if not final_stats:
        fail("missing final session.stats")
    condition = bool(accepted) if group == "C" else not calls
    return dict(
        sent_sha256=sent.hexdigest(),
        input_elapsed_s=elapsed,
        preclose_resource_recorded_ns=resource_ns,
        preclose_wait_s=wait_s,
        sent_pcm_s=chunks / 5,
        missing_audio_end_us=sorted(missing),
        calls=sorted(calls),
        ok_sent=sorted(replied),
        ok_accepted=sorted(accepted),
        control_met=condition,
        terminal=terminal,
        final_stats=final_stats,
        errors=errors,
        valid=condition and not errors and not missing and chunks == duration * 5,
    )


async def main(args):
    minute, frames = inputs(args.input_dir, args.seed, args.duration)
    config = session_config(args.group)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = dict(
        group=args.group, duration=args.duration, seed=args.seed, session=config.to_session_payload(model=args.model)
    )
    with (args.output_dir / "events.jsonl").open("w") as log:
        try:
            async with DuplexClient(args.url, model=args.model, config=config, reconnect=None) as client:
                summary.update(session_id=client.session_id, session_info=client.session_info)
                summary.update(await profile(client, args.group, args.duration, minute, frames, log))
        except Exception as exc:
            summary.update(valid=False, errors=[*summary.get("errors", []), repr(exc)])
    result = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(result)
    print(result)
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, choices=(60, 180, 300), required=True)
    parser.add_argument("--group", choices=("A", "B", "C"), required=True)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    raise SystemExit(asyncio.run(main(parser.parse_args())))
