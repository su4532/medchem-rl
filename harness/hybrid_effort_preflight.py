"""Exercise real SDK native tools against a loopback mock; zero inference calls."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from benchmark import digest, save
import hybrid_effort_codex as codex
from hybrid_effort_protocol import (CleanContextEpisode, POLICY_INSTRUCTIONS, canonical,
    decision, public_input, render_input, STATE_MARKER, tools)
from hybrid_effort_benchmark import continuous_episode, source_paths


CONDITIONS = [('gpt-6-astra', 'low'), ('gpt-6-astra', 'medium'), ('gpt-6-astra', 'high'), ('gpt-6-luna', 'high')]


async def audit(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime = out / 'runtime'
    codex.prepare_runtime(runtime)
    bodies = []
    fixture = 'valid'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append(body)
            save(out / 'request-bodies.json', bodies)
            last = body['input'][-1]
            if last.get('type') == 'function_call_output':
                output = last['output']
                if isinstance(output, list):
                    output = ''.join(item['text'] for item in output)
                payload = json.loads(output)
            else:
                payload = json.loads(last['content'][0]['text'].split(STATE_MARKER, 1)[1].removesuffix('\n```'))
            count = payload['assay_cost']['assays_used']
            name = 'stop' if count == 2 else 'assay'
            offered = [t for item in body['input'] if item.get('type') == 'additional_tools'
                       for ns in item['tools'] if ns.get('name') == 'medchem'
                       for t in ns['tools'] if t.get('name') == name]
            if len(offered) != 1:
                self.send_error(500, 'Expected native environment tool')
                return
            arguments = dict(rationale='OFFLINE_BRIEF_RATIONALE')
            if name == 'assay':
                arguments['compound_id'] = payload['available_choices'][0]['id']
            i = len(bodies)
            reason = dict(type='reasoning', id=f'rs_{i}', summary=[], encrypted_content=f'OFFLINE_OPAQUE_{i}')
            call = dict(type='function_call', id=f'fc_{i}', call_id=f'call_{i}',
                        name=offered[0]['name'], namespace='medchem',
                        arguments=json.dumps(arguments), status='completed')
            output = [reason, call]
            if fixture == 'multiple_calls':
                output.append(dict(call, id=f'fc_{i}_extra', call_id=f'call_{i}_extra'))
            elif fixture == 'duplicate_json_key':
                call['arguments'] = call['arguments'][:-1] + ',"rationale":"duplicate"}'
            elif fixture in ('string_id', 'float_id', 'measured_id', 'unknown_id'):
                replacements = dict(string_id=str(arguments['compound_id']),
                    float_id=float(arguments['compound_id']), measured_id=payload['assay_history'][0]['id'],
                    unknown_id=-1)
                call['arguments'] = json.dumps(dict(arguments, compound_id=replacements[fixture]))
            response = dict(id=f'resp_{i}', object='response', status='completed', model=body['model'],
                output=output, usage=dict(input_tokens=100+i, output_tokens=30, total_tokens=130+i,
                input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=10)))
            events = [dict(type='response.created', response=dict(response, status='in_progress', output=[]))]
            for n, item in enumerate(output):
                events += [dict(type='response.output_item.added', output_index=n, item=item),
                           dict(type='response.output_item.done', output_index=n, item=item)]
            events.append(dict(type='response.completed', response=response))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for event in events:
                self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
            self.wfile.flush()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    overrides = {
        'model_provider': 'local_probe', 'forced_login_method': 'chatgpt',
        'model_providers.local_probe.name': 'Offline native tool audit',
        'model_providers.local_probe.base_url': f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api': 'responses',
        'model_providers.local_probe.requires_openai_auth': False,
        'model_providers.local_probe.supports_websockets': False,
        'model_providers.local_probe.request_max_retries': 0,
        'model_providers.local_probe.stream_max_retries': 0,
    }
    rows = json.loads((Path(__file__).resolve().parent / 'decile-start-under100um-20261116/manifest.private.json').read_text())['environments']
    row = rows['bindingdb_patents_0b928afb02e3f901__a7f9f974e714']
    expected, thread_ids, results = [], [], []
    try:
        for model, effort in CONDITIONS:
            ep = CleanContextEpisode(row)
            rationales = []
            for step in range(3):
                obs = ep.observation()
                public = public_input(obs, [], rationales)
                expected.append((public, model, effort))
                result = await codex.call(runtime, out / f'{model}-{effort}-{step}', public, model, overrides, timeout=45, effort=effort)
                thread_ids.append(result['thread_id'])
                parsed = decision(result['calls'], obs)
                ep.step({'action': parsed['action']})
                rationales.append(dict(decision=step+1, action=parsed['action'], rationale=parsed['rationale']))
                results.append(dict(model=model, effort=effort, step=step, native_tool=parsed['tool'],
                    measured_count=len(public['assay_history']),
                    choice_count=len(public['available_choices']),
                    input_tokens=result['token_usage']['last']['inputTokens']))
            assert ep.observation()['termination_reason'] == 'model_stop'
        assert len(bodies) == len(expected) == len(set(thread_ids)), 'Unexpected continuation or reused thread'
        for body, (public, model, effort) in zip(bodies, expected):
            assert body['reasoning']['effort'] == effort and body['model'] == model
            assert public['assay_cost']['cost_per_assay'] == 0.005
            assert public['assay_cost']['total_cost'] == 0.005 * public['assay_cost']['assays_used']
            assert 'scope' not in public['original_prompt']['assay_context']['context']
            assert 'Additional structured assay conditions' not in canonical(public)
            assert all(type(row['id']) is int for row in public['available_choices'] + public['assay_history'])
            assert not body.get('previous_response_id')
            messages = [m for m in body['input'] if m.get('type') == 'message']
            assert messages[-1]['role'] == 'user'
            assert messages[-1]['content'] == [dict(type='input_text', text=render_input(public))]
            assert all(m['role'] == 'developer' and m['content'] == [dict(type='input_text', text=POLICY_INSTRUCTIONS)] for m in messages[:-1])
            assert 1 <= len(messages[:-1]) <= 2
            text = canonical(body)
            assert all(x not in text for x in ['AGENTS.md', 'OFFLINE_OPAQUE', 'prior_decisions', 'measured_chemicals', 'prior_rationales', 'p_activity_lower_strict', 'p_activity_upper_strict'])
            assert text.count('OFFLINE_BRIEF_RATIONALE') == public['assay_cost']['assays_used']
            offered = [t for m in body['input'] if m.get('type') == 'additional_tools' for t in m['tools']]
            assert len(offered) == 1 and offered[0]['name'] == 'medchem', offered
            assert len(offered[0]['tools']) == 2
            for actual, wanted in zip(sorted(offered[0]['tools'], key=lambda t: t['name']), tools()):
                assert actual['name'] == wanted['name']
                assert actual['parameters'] == wanted['inputSchema']
            assert not body.get('text', {}).get('format'), 'Final-answer JSON schema is not native tool calling'
        # Recovery must validate the exact hybrid text against the saved state.
        from hybrid_effort_usage_recovery import receipt_from_evidence
        for index, (model, effort) in enumerate(CONDITIONS):
            recovered = receipt_from_evidence(out / f'{model}-{effort}-0', require_missing_usage=False)
            assert recovered['token_usage']['last']['inputTokens'] == results[index*3]['input_tokens']
        fresh_count = len(bodies)
        continuous_reports = []
        for model, effort in CONDITIONS:
            first = len(bodies)
            directory = out / ('continuous-' + model + '-' + effort)
            directory.mkdir(exist_ok=True)
            result = await continuous_episode(out, directory, row, model, 1, {'references': 'none', 'effort': effort}, overrides)
            assert result['status'] == 'complete' and result['metrics']['query_count'] == 2
            these = bodies[first:]
            assert len(these) == 3, 'Expected two assays and STOP in one conversation'
            reasoning_counts = [sum(i.get('type') == 'reasoning' and bool(i.get('encrypted_content')) for i in b['input']) for b in these]
            assert reasoning_counts == [0,1,2], reasoning_counts
            assert all(b['reasoning']['effort'] == effort for b in these)
            assert all('AGENTS.md' not in canonical(b) for b in these)
            assert all(sum(i.get('role') == 'user' for i in b['input']) == 1 for b in these)
            session = json.loads((directory / 'session/response.json').read_text())
            assert len(session['calls']) == 3 and session['intentional_terminal_boundary']
            # Replaying a finished session makes no additional model requests.
            replay = await continuous_episode(out, directory, row, model, 1, {'references': 'none', 'effort': effort}, overrides)
            assert replay == result and len(bodies) == first + 3
            continuous_reports.append(dict(model=model, effort=effort, prior_reasoning_items=reasoning_counts,
                requests=3, native_tool_results=2, terminal_action='stop'))
        adversarial_reports = []
        for fixture in ('multiple_calls', 'duplicate_json_key', 'string_id', 'float_id', 'measured_id', 'unknown_id'):
            for mode in ('continuous', 'rationale_only'):
                first = len(bodies)
                directory = out / (mode + '-' + fixture)
                if mode == 'continuous':
                    directory.mkdir(exist_ok=True)
                    result = await continuous_episode(out, directory, row, 'gpt-6-astra', 1, {'references':'none'}, overrides)
                    assert result['status'] == 'protocol_failure' and result['metrics']['query_count'] == 0
                    replay = await continuous_episode(out, directory, row, 'gpt-6-astra', 1, {'references':'none'}, overrides)
                    assert replay == result
                else:
                    ep = CleanContextEpisode(row)
                    response = await codex.call(runtime, directory, public_input(ep.observation(), []),
                                                'gpt-6-astra', overrides, timeout=45)
                    try:
                        decision(response['calls'], ep.observation())
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('Malformed generation was accepted')
                assert len(bodies) == first + 1, 'Invalid tool generation triggered another request'
                adversarial_reports.append(dict(mode=mode, case=fixture, requests=1, assays=0))
        save(out / 'audit.json', dict(status='PASS', inference_calls=0, mock_generations=len(bodies),
            conditions=[dict(model=m, effort=e) for m,e in CONDITIONS],
            source_files={str(p):digest(p) for p in source_paths()},
            sdk_executable_sha256=digest(codex.sdk.executable()),
            valid_native_tool_calls=len(results)+3*len(CONDITIONS), fresh_threads=len(thread_ids),
            rationale_only=dict(requests=fresh_count, prior_rationale_counts=[0,1,2]*len(CONDITIONS), prior_reasoning=0),
            continuous=continuous_reports, adversarial=adversarial_reports,
            unexpected_tools=0, extra_continuation_requests=0, reports=results))
        print(json.dumps(dict(status='PASS', output=str(out), mock_generations=len(bodies))))
    finally:
        save(out / 'request-bodies.json', bodies)
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(audit(args.output))
