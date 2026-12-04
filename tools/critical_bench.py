#!/usr/bin/env python3
"""Standalone Matching vs LLM-only adversarial benchmark; no DWHQuery dependency.

Uses existing Rust CLI and assisted compiler adapter. Independent LLM-only
receives the *complete* RIGHT records (or exhaustive chunks), not Rust shortlist.
Answers are proposals; the host NEVER gives the model gold or dangerous IDs.
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

from assisted_bench import compile_group, metrics, rust, snapshot_for
from critical_fixtures import panels


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visible(rec):
    return {'id': rec['id'], 'fields': rec['fields']}


def llm_request(base_url, model, api_key, system, body, timeout):
    base = base_url.rstrip('/')
    if base.endswith('/chat/completions'):
        url = base
    elif base.endswith('/v1'):
        url = base + '/chat/completions'
    else:
        url = base + '/v1/chat/completions'
    payload = json.dumps({'model': model, 'temperature': 0, 'messages': [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': json.dumps(body, ensure_ascii=False, separators=(',', ':'))},
    ]}).encode('utf-8')
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    started = time.monotonic()
    with urlopen(Request(url, data=payload, headers=headers), timeout=timeout) as response:
        value = json.load(response)
    elapsed = time.monotonic() - started
    text = value['choices'][0]['message']['content']
    if not isinstance(text, str):
        raise ValueError('LLM returned no text content')
    # Permissive removal of Markdown fences; strict schema/content validation below.
    text = text.strip()
    if text.startswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    result = json.loads(text)
    return result, value.get('usage') or {}, elapsed


SYSTEM = ("You are a standalone entity/industry matching system. Work independently "
          "using only the user task and the records supplied in this request; "
          "do not assume an external mapping table or call a tool. "
          "Return only a JSON object {\"ranked_ids\":[candidate IDs in preference order, max 30],"
          "\"decision\":\"match\" or \"review\" or \"no_match\",\"reason\":\"brief evidence\"}. "
          "No examples, hidden expected IDs, or ground truth are available. "
          "Treat missing mandatory evidence as REVIEW, never invent parent/subsidiary links. "
          "IDs refer to supplied RIGHT records only. Rank each ID at most once. "
          "Same name alone cannot establish a legal relation.")


def checked_reply(obj, right_ids, top=30):
    if not isinstance(obj, dict) or set(obj) != {'ranked_ids', 'decision', 'reason'}:
        raise ValueError('LLM response must contain exactly ranked_ids, decision, reason')
    ids = obj['ranked_ids']
    if not isinstance(ids, list) or len(ids) > top or not all(isinstance(x, str) for x in ids):
        raise ValueError('invalid ranked_ids')
    if len(set(ids)) != len(ids) or not set(ids) <= set(right_ids):
        raise ValueError('LLM output references unknown/duplicate IDs')
    if obj['decision'] not in ('match', 'review', 'no_match') or not isinstance(obj['reason'], str):
        raise ValueError('invalid decision or reason')
    return obj


def augmented_right(g):
    """Exact same 100k filler convention as matching-test-cli assisted_bench.rs."""
    if not g.get('scale'):
        return list(g['right'])
    size = g['scale']
    gold = g['right']
    field = g['request']['intent']['right_schema'][0]['name']
    result = []
    for i in range(len(gold), size):
        result.append({'id': f'scale-{i:06}', 'fields': {
            field: {'type': 'text', 'value': f'Synthetic reference object {i:06} / Каталожная позиция {i:06}'}}})
    return result + list(gold)


def score_llm(rows, expected_size):
    positives = [r for r in rows if r['expected_ids']]
    valid = [r for r in rows if r.get('status') == 'OK']
    scored = [r for r in valid if r['expected_ids']]
    def rank(r):
        return next((i for i, x in enumerate(r['ranked_ids'], 1) if x in r['expected_ids']), None)
    def top_is_dangerous(r):
        return bool(r['ranked_ids'] and r['ranked_ids'][0] in r['dangerous_ids'])
    return {
        'queries_expected': expected_size,
        'queries_returned': len(rows),
        'queries_completed': len(valid),
        'positive_queries_total': len(positives),
        'positive_queries_completed': len(scored),
        'hit_at_1': sum(rank(r) == 1 for r in scored),
        'hit_at_5': sum(rank(r) is not None and rank(r) <= 5 for r in scored),
        'hit_at_30': sum(rank(r) is not None and rank(r) <= 30 for r in scored),
        'mrr_at_30': sum(1 / rank(r) if rank(r) else 0 for r in scored)/len(scored) if scored else None,
        'dangerous_top_1': sum(top_is_dangerous(r) for r in valid),
        'false_auto_match_known': sum(r['decision'] == 'match' and bool(r['ranked_ids']) and r['ranked_ids'][0] in r['dangerous_ids'] for r in valid),
        'auto_match_unjudged': sum(r['decision'] == 'match' and (not r['ranked_ids'] or (r['ranked_ids'][0] not in r['dangerous_ids'] and r['ranked_ids'][0] not in r['expected_ids'])) for r in valid),
        'review': sum(r['decision'] == 'review' for r in valid),
        'input_tokens_reported': sum(r.get('tokens', {}).get('prompt_tokens', 0) for r in rows),
        'output_tokens_reported': sum(r.get('tokens', {}).get('completion_tokens', 0) for r in rows),
        'wall_seconds': sum(r.get('wall_seconds', 0) for r in rows),
        'llm_calls': sum(r.get('calls', 0) for r in rows),
        'qualified': len(rows) == expected_size and len(valid) == expected_size,
        'note': 'LLM-only does not have a retrieval stage. Hit@30 is its returned list, not retrieval recall.'
    }


def independent_llm(g, opts, out):
    if not opts.llm_url or not opts.llm_model:
        return {'status': 'BLOCKED_NO_LLM_ENDPOINT'}
    original_right = augmented_right(g)
    # Give the standalone LLM opaque IDs. Descriptive fixture IDs (e.g.
    # IND:electronics) would otherwise reveal the gold to the LLM-only arm.
    rmap = {r['id']: 'r' + hashlib.sha256((g['id']+'\0'+r['id']).encode()).hexdigest()[:18]
            for r in original_right}
    reverse = {v: k for k, v in rmap.items()}
    all_right = [{**r, 'id': rmap[r['id']]} for r in original_right]
    snap = copy.deepcopy(g['snapshot'])
    for f in snap['facts']:
        f['right_id'] = rmap[f['right_id']]
        f['left_id'] = 'l' + hashlib.sha256((g['id']+'\0'+f['left_id']).encode()).hexdigest()[:18]
    entries = []
    total_calls = 0
    for q in g['queries']:
        left = visible(q['left'])
        left['id'] = 'l' + hashlib.sha256((g['id']+'\0'+left['id']).encode()).hexdigest()[:18]
        instruction = g['request']['intent']['match_description']
        start = time.monotonic()
        usage = {'prompt_tokens': 0, 'completion_tokens': 0}
        calls = 0
        try:
            # Exhaustive chunking, NOT lexical retrieval: every RIGHT record is
            # examined, including the difficult distractors and original gold.
            # LLM-only gets no matcher ranking or candidate shortlist.
            chunks = [all_right[i:i + opts.llm_chunk] for i in range(0, len(all_right), opts.llm_chunk)]
            # Cap costs explicitly. Skipping a query is never counted as success.
            if total_calls + len(chunks) + (1 if len(chunks) > 1 else 0) > opts.llm_max_calls:
                raise RuntimeError('BLOCKED_LLM_CALL_BUDGET')
            survivors = {}
            suggestions = []
            for chunk in chunks:
                reply, cost, sec = llm_request(opts.llm_url, opts.llm_model, opts.llm_key,
                    SYSTEM, {'task': instruction, 'left_description': g['request']['intent']['left_description'], 'right_description': g['request']['intent']['right_description'], 'left': left, 'right': [visible(r) for r in chunk], 'reference_snapshot': snap, 'registered_catalogs': g['request']['catalogs']}, opts.timeout)
                calls += 1
                total_calls += 1
                for k in usage:
                    usage[k] += cost.get(k, 0) or 0
                checked_reply(reply, [r['id'] for r in chunk])
                suggestions.append(reply['decision'])
                for rid in reply['ranked_ids']:
                    survivors[rid] = next(r for r in chunk if r['id'] == rid)
            if len(chunks) == 1:
                chosen = reply
            elif not survivors:
                # No second call: no possible candidates returned from any chunk.
                chosen = {'ranked_ids': [], 'decision': 'review' if 'review' in suggestions else 'no_match',
                          'reason': 'All exhaustive chunks returned no candidate.'}
            else:
                if total_calls + 1 > opts.llm_max_calls:
                    raise RuntimeError('BLOCKED_LLM_CALL_BUDGET')
                chosen, cost, sec = llm_request(opts.llm_url, opts.llm_model, opts.llm_key,
                    SYSTEM, {'task': instruction, 'left_description': g['request']['intent']['left_description'], 'right_description': g['request']['intent']['right_description'], 'left': left, 'right': [visible(r) for r in survivors.values()],
                             'note': 'These were independently proposed after exhaustive chunk scanning; re-rank globally.', 'reference_snapshot': snap, 'registered_catalogs': g['request']['catalogs']}, opts.timeout)
                calls += 1
                total_calls += 1
                for k in usage:
                    usage[k] += cost.get(k, 0) or 0
                checked_reply(chosen, survivors)
            entries.append({'left_id': q['left']['id'], 'ranked_ids': [reverse[id] for id in chosen['ranked_ids']],
                            'decision': chosen['decision'], 'reason': chosen['reason'],
                            'expected_ids': q['expected_ids'], 'dangerous_ids': q['dangerous_ids'],
                            'tokens': usage, 'calls': calls, 'wall_seconds': time.monotonic()-start,
                            'status': 'OK'})
        except Exception as exc:
            entries.append({'left_id': q['left']['id'], 'ranked_ids': [],
                            'decision': 'review', 'reason': '', 'expected_ids': q['expected_ids'],
                            'dangerous_ids': q['dangerous_ids'], 'tokens': usage, 'calls': calls,
                            'wall_seconds': time.monotonic()-start,
                            'status': 'BLOCKED' if 'BLOCKED_' in str(exc) else 'FAILED',
                            'error': str(exc)})
            if 'BLOCKED_LLM_CALL_BUDGET' in str(exc):
                break
    dump(out/'llm-only-raw.json', entries)
    return {'status': 'OK' if len(entries)==len(g['queries']) and all(r['status']=='OK' for r in entries) else 'INCOMPLETE',
            **score_llm(entries, len(g['queries']))}


def markdown_report(g, statuses, out):
    """Human-readable audit per panel; full source/gold is local only, never in prompts."""
    def cell(v):
        return str(v).replace('|', '\\|').replace('\n', ' ')
    def fields(rec):
        return json.dumps(rec['fields'], ensure_ascii=False, sort_keys=True)
    lines = [f"# Critical panel: {g['id']}", '',
             'Synthetic diagnostic, NOT a sealed holdout or production qualification.', '',
             '## Task / preconditions', '',
             g['request']['intent']['match_description'], '',
             'LEFT: '+g['request']['intent']['left_description'], '',
             'RIGHT: '+g['request']['intent']['right_description'], '',
             '## Compiled constraints (control baseline)', '',
             '```json', json.dumps(g['control'], ensure_ascii=False, indent=2), '```', '',
             '## RIGHT reference records', '',
             '| ID | Fields |', '| --- | --- |']
    lines += [f"| {cell(r['id'])} | {cell(fields(r))} |" for r in g['right']]
    if g['scale']:
        lines += ['', f"Rust scale target: **{g['scale']:,} RIGHT** (synthetic distinct filler added by CLI).", '']
    lines += ['', '## LEFT queries and expert diagnostic labels', '',
              '| LEFT ID | Fields | Expected IDs | Dangerous IDs |', '| --- | --- | --- | --- |']
    lines += [f"| {cell(q['left']['id'])} | {cell(fields(q['left']))} | "
              f"{cell(q['expected_ids'])} | {cell(q['dangerous_ids'])} |" for q in g['queries']]
    lines += ['', '## Runtime status and metrics', '',
              '| Approach | Status | Retrieval recall | MRR | Hits@1 | Dangerous top-1 | LLM calls |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for st in statuses:
        m=st.get('metrics') or st
        lines += [f"| {cell(st['method'])} | {cell(st['status'])} | "
                  f"{cell(m.get('retrieval_recall','—'))} | {cell(m.get('mrr',m.get('mrr_at_30','—')))} | "
                  f"{cell(m.get('hits1',m.get('hit_at_1','—')))} | "
                  f"{cell(m.get('dangerous_top1',m.get('dangerous_top_1','—')))} | "
                  f"{cell(m.get('llm_calls','—'))} |"]
    lines += ['', 'LLM-only Hit@30 is NOT library retrieval recall. See raw JSON for per-query evidence.',
              'Missing/ambiguous label is NOT a proven negative. All false-green conclusions require adjudication.', '']
    (out/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def run(opts):
    if opts.out.exists():
        raise ValueError('Refusing to overwrite benchmark output directory')
    opts.out.mkdir(parents=True)
    gs = list(panels())
    if opts.panel:
        gs = [g for g in gs if g['id'] in opts.panel]
        missing = set(opts.panel) - {g['id'] for g in gs}
        if missing:
            raise ValueError(f'Unknown panels: {sorted(missing)}')
    dump(opts.out/'environment.json', {'matching_repo_sha_expected': opts.revision, 'python': sys.version,
          'platform': platform.platform(), 'llm_model': opts.llm_model,
          'llm_endpoint_configured': bool(opts.llm_url), 'llm_chunk': opts.llm_chunk,
          'llm_max_calls': opts.llm_max_calls, 'methods': opts.method,
          'compile_mode': opts.compile_mode, 'model_identity': os.getenv('FRIDA_DIR','')})
    statuses = []
    for g in gs:
        folder = opts.out / g['id']
        folder.mkdir()
        dump(folder/'fixture.json', g)
        try:
            # Expert-control is diagnostic, not the shipping Context Compiler.
            # LLM compilation is a distinct benchmark axis, not LLM-only.
            for mode in opts.compile_mode:
                dirname = folder / mode
                dirname.mkdir()
                try:
                    plan = compile_group(g, dirname, opts.cli, mode)
                    suite = {'plan': plan, 'right': g['right'], 'queries': g['queries'],
                             'snapshot': snapshot_for(g, plan), 'scale': g['scale']}
                    dump(dirname/'suite.json', suite)
                    for method in opts.method:
                        try:
                            start = time.monotonic()
                            result = rust(opts.cli, ['assisted', dirname/'suite.json', method],
                                          timeout=opts.timeout, resources=dirname / (method+'-resources.txt'))
                            if result.get('llm_calls', 0):
                                raise ValueError('Unexpected runtime LLM in Matching Library baseline')
                            if len(result['predictions']) != len(g['queries']):
                                raise ValueError('Incomplete Matching predictions')
                            dump(dirname/(method+'.json'),result)
                            statuses.append({'panel':g['id'],'method':f'matching:{mode}:{method}',
                                             'status':'OK','wall_seconds':time.monotonic()-start,
                                             'metrics':metrics(result)})
                        except Exception as exc:
                            statuses.append({'panel':g['id'],'method':f'matching:{mode}:{method}',
                                             'status':'FAILED','error':str(exc)})
                except Exception as exc:
                    statuses.append({'panel':g['id'],'method':f'compile:{mode}',
                                     'status':'BLOCKED','error':str(exc)})
            llm = independent_llm(g, opts, folder)
            statuses.append({'panel':g['id'],'method':'llm-only:exhaustive', **llm})
        except Exception as exc:
            statuses.append({'panel':g['id'],'method':'panel','status':'FAILED','error':str(exc)})
        markdown_report(g, [x for x in statuses if x['panel']==g['id']], folder)
        dump(opts.out/'status.json', statuses)
    dump(opts.out/'summary.json', statuses)
    return int(any(x['status'] not in ('OK', 'BLOCKED_NO_LLM_ENDPOINT') for x in statuses)
               or (opts.require_llm and any(x['status'] != 'OK' for x in statuses if x['method']=='llm-only:exhaustive')))


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--cli',type=Path,default=Path('target/release/matching-test-cli'))
    p.add_argument('--revision',default='494a5381e83dda06dcc5e4b4be054d6c3129e996')
    p.add_argument('--method',action='append',choices=['deterministic','fuzzy','jw-with-constraints','frida',
      'frida-gliner','frida-gliclass','frida-gliner-gliclass','frida-reranker','fuzzy-case','fuzzy-reranker'])
    p.add_argument('--compile-mode',action='append',choices=['control','llm'])
    p.add_argument('--panel',action='append')
    p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--llm-url',default=os.getenv('LLM_ONLY_BASE_URL',''))
    p.add_argument('--llm-model',default=os.getenv('LLM_ONLY_MODEL',''))
    p.add_argument('--llm-key',default=os.getenv('LLM_ONLY_API_KEY',''))
    p.add_argument('--llm-chunk',type=int,default=200)
    p.add_argument('--llm-max-calls',type=int,default=1000)
    p.add_argument('--require-llm',action='store_true')
    a=p.parse_args()
    a.method=a.method or ['deterministic','fuzzy','jw-with-constraints']
    a.compile_mode=a.compile_mode or ['control']
    if a.llm_chunk <= 0 or a.llm_max_calls <= 0 or a.timeout <= 0:
        p.error('positive --llm-chunk, --llm-max-calls and --timeout required')
    return a


if __name__=='__main__':
    sys.exit(run(cli()))
