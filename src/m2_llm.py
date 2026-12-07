"""
Model 2, Subtask 2 with an LLM: for every usage, ask Claude whether the target
word is used in the given sense (definition). Zero-shot: nothing is tuned on any
word, so the answers can be scored directly under leave-one-word-out.

Every prompt and answer is cached in results/llm_cache/<model>.jsonl (one line per
usage), so a crashed or stopped run resumes where it stopped and re-runs cost nothing.

    ant auth login            # or set ANTHROPIC_API_KEY
    python -m src.m2_llm                       # all 1,983 dev usages
    python -m src.m2_llm --limit 20            # quick test (20 usages)
    python -m src.m2_llm --data <dir> --language EN   # other languages (test data)

Then: python -m src.m2_subtask2  (scores the cached answers as system s3_llm).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data_loader import load_language  # noqa: E402

MODEL = 'claude-opus-5-5'
PROMPT_VERSION = 'v1'

SYSTEM = (
    "You are an expert in historical lexical semantics. You decide whether a word in a "
    "sentence is used in one specific sense, given that sense's dictionary definition. "
    "Sentences come from historical and modern corpora (1800s to today) and may use old "
    "spelling or contain OCR errors. Sense distinctions can be fine-grained and pragmatic "
    "(for example social class, a title versus an occupation, physical placement versus "
    "disposal), so read the definition closely, including what it excludes. "
    "Answer with exactly one word: YES if the target word in the sentence expresses the "
    "defined sense, NO otherwise."
)

USER = (
    "Word: {word}\n"
    "Definition of the sense: {definition}\n\n"
    "Sentence (the target occurrence is between [[ and ]]):\n{sentence}\n\n"
    "Is [[{target}]] used in the defined sense? Answer YES or NO."
)


def mark(text, s, e):
    return f'{text[:s]}[[{text[s:e]}]]{text[e:]}'


def cache_path(model):
    return REPO / 'results' / 'llm_cache' / f'{model}.jsonl'


def load_cache(path):
    out = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                out[r['key']] = r
    return out


def parse_answer(text):
    t = (text or '').strip().upper()
    if t.startswith('YES') or t.startswith('JA'):
        return 1
    if t.startswith('NO') or t.startswith('NEJ'):
        return 0
    if 'YES' in t and 'NO' not in t:
        return 1
    if 'NO' in t and 'YES' not in t:
        return 0
    return None


def ask(client, model, word, definition, sentence, target, effort):
    import anthropic
    user = USER.format(word=word, definition=definition, sentence=sentence, target=target)
    resp = client.beta.messages.create(
        model=model,
        max_tokens=2000,
        system=SYSTEM,
        output_config={'effort': effort},
        betas=['server-side-fallback-2026-07-01'],
        fallbacks='default',
        messages=[{'role': 'user', 'content': user}],
    )
    text = ''.join(b.text for b in resp.content if b.type == 'text')
    return {'prompt': user, 'answer_text': text, 'stop_reason': resp.stop_reason,
            'served_by': resp.model, 'request_id': resp._request_id,
            'input_tokens': resp.usage.input_tokens, 'output_tokens': resp.usage.output_tokens}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(REPO / 'data'))
    ap.add_argument('--language', default='SV')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--effort', default='low', choices=['low', 'medium', 'high'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args(argv)

    import anthropic
    client = anthropic.Anthropic(max_retries=5)
    df = load_language(a.data, a.language).reset_index(drop=True)
    if a.limit:
        df = df.sample(n=a.limit, random_state=42) if a.limit < len(df) else df
    path = cache_path(a.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(path)
    lock = threading.Lock()
    todo = []
    for r in df.itertuples():
        key = f'{a.language}|{r.word}|{r.sentence_id}|{PROMPT_VERSION}'
        if key not in cache:
            todo.append((key, r))
    print(f'{len(df)} usages, {len(df) - len(todo)} cached, {len(todo)} to ask ({a.model}, effort {a.effort})')

    def work(key, r):
        s, e = int(r.start_fixed), int(r.end_fixed)
        res = ask(client, a.model, r.word, r.definition, mark(r.text, s, e), r.text[s:e], a.effort)
        res.update({'key': key, 'word': r.word, 'sentence_id': str(r.sentence_id),
                    'language': a.language, 'model': a.model, 'effort': a.effort,
                    'prompt_version': PROMPT_VERSION, 'system': SYSTEM,
                    'pred': parse_answer(res['answer_text'])})
        with lock:
            with open(path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(res, ensure_ascii=False) + '\n')
        return res

    done, tin, tout, bad = 0, 0, 0, 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, k, r) for k, r in todo]
        for f in as_completed(futs):
            try:
                res = f.result()
            except anthropic.APIStatusError as err:
                print(f'API error {err.status_code}: {err.message}')
                continue
            except anthropic.APIConnectionError:
                print('Network error; re-run the command to continue from the cache.')
                continue
            done += 1
            tin += res['input_tokens']
            tout += res['output_tokens']
            bad += res['pred'] is None
            if done % 100 == 0:
                print(f'  {done}/{len(todo)}')
    print(f'done {done}, unparsed {bad}, tokens in {tin}, out {tout}; cache: {path}')


if __name__ == '__main__':
    main()
