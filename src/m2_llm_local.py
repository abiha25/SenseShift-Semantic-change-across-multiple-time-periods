"""
Model 2, Subtask 2 with an OPEN-WEIGHT LLM run locally on a GPU (open weights, no cost).
For every usage the model reads the word, the sense definition and the sentence
with the target marked, and we take score = logit("YES") - logit("NO") of its
first answer token. One forward pass per usage, no text generation.

Scores are cached in results/llm_cache/<model name>.jsonl (resumable). Then
`python -m src.m2_subtask2 --systems s4_local` turns them into 0/1 with a
threshold tuned on the 9 non-test words (leave-one-word-out), and also reports
the plain zero-shot rule (score > 0).

    python -m src.m2_llm_local                                   # Qwen2.5-7B-Instruct, GPU >= 16 GB
    python -m src.m2_llm_local --model Qwen/Qwen2.5-3B-Instruct  # GPU with 8 GB
    python -m src.m2_llm_local --limit 20                        # quick test
    python -m src.m2_llm_local --data <dir> --language EN        # test data
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data_loader import load_language  # noqa: E402

DEFAULT_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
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
    return REPO / 'results' / 'llm_cache' / f"{model.replace('/', '__')}.jsonl"


def load_cache(path):
    out = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                out[r['key']] = r
    return out


def token_ids(tok, words):
    ids = set()
    for w in words:
        for v in (w, ' ' + w):
            t = tok(v, add_special_tokens=False).input_ids
            if t:
                ids.add(t[0])
    return sorted(ids)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(REPO / 'data'))
    ap.add_argument('--language', default='SV')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--cpu', action='store_true', help='allow running without a GPU (slow; tests only)')
    a = ap.parse_args(argv)

    import os
    os.environ.setdefault('USE_HUB_KERNELS', 'NO')  # hub kernels need triton (not on Windows)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() and not a.cpu:
        sys.exit('No CUDA GPU found. Install the CUDA build of PyTorch (see MODEL2.md) or pass --cpu.')
    df = load_language(a.data, a.language).reset_index(drop=True)
    if a.limit and a.limit < len(df):
        df = df.sample(n=a.limit, random_state=42)
    path = cache_path(a.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(path)
    rows = [r for r in df.itertuples() if f'{a.language}|{r.word}|{r.sentence_id}|{PROMPT_VERSION}' not in cache]
    print(f'{len(df)} usages, {len(df) - len(rows)} cached, {len(rows)} to score with {a.model}')
    if not rows:
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gpu = torch.cuda.is_available()
    dtype = (torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float16) if gpu else torch.float32
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split('.')[:2])
    kw = 'dtype' if (major, minor) >= (4, 56) else 'torch_dtype'
    model = AutoModelForCausalLM.from_pretrained(a.model, **{kw: dtype},
                                                 device_map='auto' if gpu else None).eval()
    yes = token_ids(tok, ['YES', 'Yes', 'yes'])
    no = token_ids(tok, ['NO', 'No', 'no'])
    print(f'device {model.device}, dtype {dtype}, YES ids {yes}, NO ids {no}')

    def prompt(r):
        s, e = int(r.start_fixed), int(r.end_fixed)
        user = USER.format(word=r.word, definition=r.definition, sentence=mark(r.text, s, e),
                           target=r.text[s:e])
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    t0 = time.time()
    with open(path, 'a', encoding='utf-8') as fh:
        for i in range(0, len(rows), a.batch_size):
            chunk = rows[i:i + a.batch_size]
            enc = tok([prompt(r) for r in chunk], return_tensors='pt', padding=True).to(model.device)
            with torch.no_grad():
                logits = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            s_yes = torch.logsumexp(lp[:, yes], dim=-1)
            s_no = torch.logsumexp(lp[:, no], dim=-1)
            for r, y, n in zip(chunk, s_yes.tolist(), s_no.tolist()):
                fh.write(json.dumps({'key': f'{a.language}|{r.word}|{r.sentence_id}|{PROMPT_VERSION}',
                                     'word': r.word, 'sentence_id': str(r.sentence_id),
                                     'language': a.language, 'model': a.model,
                                     'prompt_version': PROMPT_VERSION,
                                     'logp_yes': y, 'logp_no': n, 'score': y - n,
                                     'pred': int(y > n)}, ensure_ascii=False) + '\n')
            fh.flush()
            done = min(i + a.batch_size, len(rows))
            if done % (a.batch_size * 25) < a.batch_size or done == len(rows):
                print(f'  {done}/{len(rows)}  {time.time() - t0:.0f}s')
    print(f'cache: {path}')


if __name__ == '__main__':
    main()
