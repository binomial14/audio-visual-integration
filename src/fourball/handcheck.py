"""Print 20 seeded-random free descriptions (3d_gen) per model with the keyword parse, for hand-checking the parser.

Usage: python -I src/fourball/handcheck.py <run_dir>   (run_dir as for analyze.py: <run_dir>/<model>/rows_*.jsonl)
Original code of this project (2026-11-23 trial fourball_decomp); moved into the repo on 2026-12-22, unchanged.
"""
import glob, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourball.decomp import parse_free  # noqa: E402
run = Path(sys.argv[1])
for model in ('qwen25', 'qwen3'):
    rows = []
    for f in sorted(glob.glob(str(run / model / 'rows_*.jsonl'))):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r['cond'] == '3d_gen':
                rows.append(r)
    rows.sort(key=lambda r: r['key'])
    pick = random.Random(20261123).sample(rows, min(20, len(rows)))
    for i, r in enumerate(pick):
        p = parse_free(r['gen_text'])
        print(f"=== {model} #{i} {r['key']} true o={r['o']} s={r['s']}")
        print(r['gen_text'])
        print(f"--> mentions_order={p['mentions_order']} o_kw={p['o_kw']} partial={p['o_kw_partial']} mentions_bark={p['mentions_bark']} s_kw={p['s_kw']} answer={p['answer']}")
