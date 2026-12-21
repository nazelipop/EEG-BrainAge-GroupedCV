"""Turn a model notebook into a runnable script for the grouped-CV rerun.

Changes made to the code (nothing else):
- drops pip/install cells, the single standalone CV run (the 10-run loop below it
  already covers every fold) and the commented wide-format helper;
- removes TensorFlow imports, which were only used to set the seed, and seeds
  numpy/torch instead (each run still calls set_seed(run) as in the original);
- points GENERAL_PATH / METADATA_PATH at this repository;
- lets N_RUNS / EPOCHS be overridden by environment variables (for a pilot).

Usage: python tools/nb_to_run.py <notebook> <representation_dir> <metadata_csv> <out_script>
"""
import json, re, sys
from pathlib import Path

nb, gen, meta, out = sys.argv[1:5]
cells = [''.join(c['source']) for c in json.load(open(nb, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
keep = []
for src in cells:
    s = src.strip()
    if not s or s.startswith('#!') or 'pip install' in s and all(l.strip().startswith('#') or not l.strip() for l in s.splitlines()):
        continue
    if re.match(r'^results_df,\s*predictions_df\s*=\s*run_cross_validation\(', s):
        continue
    lines = []
    for l in src.splitlines():
        if re.match(r'\s*(import tensorflow|from tensorflow)', l):
            continue
        if 'tf.keras.utils.set_random_seed' in l:
            l = l.replace('tf.keras.utils.set_random_seed(42)', 'torch.manual_seed(42)')
        if re.match(r'\s*print\("Installing', l):
            continue
        if re.match(r'^[A-Za-z_]+\s*$', l) or re.match(r'^[A-Za-z_]+\.(head|isna)\(.*\)(\.sum\(\))?\s*$', l):
            continue  # bare notebook display expressions
        lines.append(l)
    keep.append('\n'.join(lines))
code = '\n\n# ----- cell -----\n'.join(keep)
code = re.sub(r'^(\s*)GENERAL_PATH\s*=.*$', lambda m: f'{m.group(1)}GENERAL_PATH = r"{gen}"', code, flags=re.M)
code = re.sub(r'^(\s*)METADATA_PATH\s*=.*$', lambda m: f'{m.group(1)}METADATA_PATH = r"{meta}"', code, flags=re.M)
code = re.sub(r'^(\s*)#\s*(GENERAL_PATH|METADATA_PATH).*$', '', code, flags=re.M)
# final call: n_runs / epochs from env
code = re.sub(r'(\n[^\n]*=\s*run_\w+_permutations\(\s*\n?\s*dataset\s*=?\s*dataset?,?\s*)n_runs\s*=\s*10,(\s*)epochs\s*=\s*100,',
              r'\1n_runs=int(os.environ.get("N_RUNS", 10)),\2epochs=int(os.environ.get("EPOCHS", 100)),', code)
header = '# Auto-generated from %s by tools/nb_to_run.py\nimport os, matplotlib\nmatplotlib.use("Agg")\n\n' % nb
Path(out).write_text(header + code, encoding='utf-8')
print(out, 'env override applied:', 'os.environ.get("N_RUNS"' in code)
