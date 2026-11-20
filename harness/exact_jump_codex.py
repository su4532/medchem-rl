"""Official AsyncCodex transport for stage-specific exact-jump native tools."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

import hybrid_effort_codex as base
from benchmark import digest, save
from exact_jump_protocol import POLICY_INSTRUCTIONS, canonical, render_input, tools
from openai_codex.api import AsyncThread
from openai_codex.generated.v2_all import ThreadStartResponse

require_isolation = base.require_isolation
cached_result = base.cached_result
generation_batches = base.generation_batches
generated_calls = base.generated_calls
guard_event = base.guard_event


def prepare_runtime(directory):
    base.prepare_runtime(directory)
    (directory / "instructions.txt").write_text(POLICY_INSTRUCTIONS + "\n")


async def start_thread(client, model, runtime, stage):
    offered = [dict(type="function", **tool) for tool in tools(stage)]
    started = await client._client.request("thread/start", dict(model=model,
        approvalPolicy="never", sandbox="read-only", cwd=str(runtime / "empty"),
        ephemeral=False, baseInstructions=POLICY_INSTRUCTIONS, developerInstructions="",
        serviceTier="priority", dynamicTools=[dict(type="namespace", name="medchem",
            description="Measured medicinal chemistry environment.", tools=offered)]),
        response_model=ThreadStartResponse)
    return AsyncThread(client, started.thread.id)


async def call(runtime, directory, public, model, overrides=None, timeout=900, *, effort="high"):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    stage = public["stage"]
    offered = tools(stage)
    request = dict(model=model, effort=effort, stage=stage, input=public,
                   input_text=render_input(public), tools=offered)
    request_path, result_path = directory / "request.json", directory / "response.json"
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError("Saved request differs from current stage")
    if result_path.exists():
        return cached_result(directory)
    if (directory / "started.json").exists():
        raise RuntimeError("Unfinished SDK attempt requires evidence review")
    save(request_path, request)
    save(directory / "tools.json", offered)
    save(directory / "started.json", dict(started_at_unix=time.time()))
    events = []
    began = time.monotonic()
    home = require_isolation()
    async with base.tool_client(base.configuration(runtime, directory, overrides, effort=effort)) as client:
        thread = await start_thread(client, model, runtime, stage)
        metadata = (await thread.read(include_turns=False)).thread
        rollout = Path(metadata.path).resolve()
        if not rollout.is_relative_to(home):
            raise RuntimeError("SDK thread escaped private state directory")
        save(directory / "thread.json", dict(thread_id=thread.id, rollout_path=str(rollout)))
        handle = await thread.turn(render_input(public), effort=effort, summary="none")
        save(directory / "turn.json", dict(thread_id=thread.id, turn_id=handle.id))

        async def consume():
            with (directory / "events.jsonl").open("x") as stream:
                async for event in handle.stream():
                    record = dict(method=event.method,
                                  params=event.payload.model_dump(mode="json", by_alias=True))
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    events.append(record)
                    guard_event(record)

        consumer = asyncio.create_task(consume())
        handoff = False
        try:
            async with asyncio.timeout(timeout):
                while not consumer.done():
                    if not client._client._sync.tool_requests.empty():
                        await thread.read(include_turns=False)
                        if not generation_batches(rollout):
                            await asyncio.sleep(.02)
                            continue
                        invocations = []
                        while not client._client._sync.tool_requests.empty():
                            invocations.append(client._client._sync.tool_requests.get_nowait())
                        save(directory / "tool-requests.json", invocations)
                        handoff = True
                        await handle.interrupt()
                        break
                    await asyncio.sleep(.02)
                await consumer
        except BaseException:
            await handle.interrupt()
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            raise
        await thread.read(include_turns=True)
        shutil.copy2(rollout, directory / "rollout.jsonl")
        provider_errors = [event["params"]["error"] for event in events if event["method"] == "error"]
        if provider_errors:
            raise RuntimeError("SDK provider error: " + json.dumps(provider_errors))
        calls = generated_calls(directory / "rollout.jsonl")
        batches = generation_batches(directory / "rollout.jsonl")
        completions = [event["params"]["turn"] for event in events if event["method"] == "turn/completed"]
        usages = [event["params"]["tokenUsage"] for event in events
                  if event["method"] == "thread/tokenUsage/updated"]
        invocations = json.loads((directory / "tool-requests.json").read_text()) if handoff else []
        if len(batches) != 1 or not usages or len(completions) != 1:
            raise RuntimeError("Incomplete or multiple SDK generations")
        status = completions[0]["status"]
        if handoff:
            if status != "interrupted" or not calls or not invocations:
                raise RuntimeError("Invalid SDK decision handoff")
            for invocation in invocations:
                params = invocation["params"]
                if not any(call["name"] == params["tool"] and
                           json.loads(call["arguments"]) == params["arguments"] for call in calls):
                    raise RuntimeError("Native invocation differs from original generation")
        elif status != "completed":
            raise RuntimeError("SDK failed before a decision was captured")
        result = dict(status="decision_captured" if handoff else "no_tool_call", calls=calls,
            thread_id=thread.id, turn_id=handle.id, sdk_turn_status=status,
            intentional_decision_boundary=handoff, token_usage=usages[-1],
            elapsed_seconds=time.monotonic() - began, application_retries=0,
            rollout_sha256=digest(directory / "rollout.jsonl"),
            events_sha256=digest(directory / "events.jsonl"))
        save(result_path, result)
        return result
