"""
Model 2, Step 1: encode all 1,983 Swedish dev usages (and the 10 definitions)
with FROZEN XL-LEXEME, raw spelling, original case. Saves vectors/xllex_raw.npz.

    python -m src.m2_encode                    # CPU is fine (~10-20 min)
    python -m src.m2_encode --out vectors/xllex_raw.npz

Pooling (recorded in the .npz and in EXPERIMENTS.md):
    The official WordTransformer wrapper (pip package of pierluigic/xl-lexeme)
    does not install on Python 3.14 / transformers 5. We load the same weights
    with plain transformers through src/usage_encoder.UsageEncoder:
      * target wrapped in <t> ... </t> (the markers XL-LEXEME was trained with;
        they are already in its vocabulary, so no new embeddings are created),
      * last layer, mean over the sub-words of the target only (markers
        excluded) = the official wrapper's target pooling.
    This is "A1 target-mean pooling" in the plan's wording.
Definitions are encoded as pseudo-usages '<word>: <definition>' with the span
on <word>, exactly as A1/A3 did.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data_loader import load_language  # noqa: E402

MODEL_ID = 'pierluigic/xl-lexeme'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(REPO / 'data'))
    ap.add_argument('--out', default=str(REPO / 'vectors' / 'xllex_raw.npz'))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None, help='quick test on the first N usages')
    a = ap.parse_args(argv)

    from src.usage_encoder import UsageEncoder
    df = load_language(a.data, 'SV').reset_index(drop=True)
    if a.limit:
        df = df.iloc[:a.limit]
    t0 = time.time()
    enc = UsageEncoder(MODEL_ID, layer=-1, markers=True, max_length=256,
                       freeze_embeddings=True, pooling='target_mean')
    tok = enc.tokenizer
    vocab_has_markers = all(m in tok.get_vocab() for m in ('<t>', '</t>'))
    print(f'markers in vocab before load: {vocab_has_markers}; vocab {len(tok)}; '
          f'embedding rows {enc.model.get_input_embeddings().weight.shape[0]}')

    # raw spelling, original case: the gold text with the repaired span
    items = [(t, int(s), int(e)) for t, s, e in zip(df['text'], df['start_fixed'], df['end_fixed'])]
    V = enc.encode(items, a.batch_size)
    words = sorted(df['word'].unique())
    defs = []
    for w in words:
        d = df.loc[df['word'] == w, 'definition'].iloc[0]
        defs.append((f'{w}: {d}', 0, len(w)))
    D = enc.encode(defs, a.batch_size)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, V=V.astype(np.float32), D=D.astype(np.float32), D_words=np.array(words),
                        sentence_id=np.array([str(s) for s in df['sentence_id']], dtype=str),
                        word=np.array([str(w) for w in df['word']], dtype=str),
                        model=MODEL_ID, pooling='target_mean_last_layer_markers_excluded',
                        spelling='raw', case='original')
    print(f'saved {out}: V {V.shape}, D {D.shape}, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
