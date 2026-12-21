"""Turn a Step_1 representation notebook into a script that reads the local data2kaggle copy.

Only paths change; the signal processing is untouched. Optional env ONLY_IDS (comma list)
restricts processing to those recordings (used to validate against the committed Mel images).
"""
import json, re, sys
from pathlib import Path

nb, out = sys.argv[1:3]
ROOT = Path(__file__).resolve().parents[1]
DATA = r"C:\Users\Nazeli\EEG_work\archive\data_eeg_age_v1\data2kaggle"
cells = [''.join(c['source']) for c in json.load(open(nb, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
code = '\n\n# ----- cell -----\n'.join(c for c in cells if not c.strip().startswith('#!') and 'pip install' not in c.split('\n')[0])
rep = {
    r'INPUT_PATH = r".*?"': f'INPUT_PATH = r"{DATA}\\train"',
    r'EVAL_PATH = r".*?"': f'EVAL_PATH = r"{DATA}\\eval"',
    r'common_channels_file = r".*?"': f'common_channels_file = r"{ROOT}\\preprocessing\\channel_analysis\\channel_filtering_results\\common_channels.npy"',
    r'filtered_patients_file = r".*?"': f'filtered_patients_file = r"{ROOT}\\preprocessing\\channel_analysis\\FINAL_FILTERED_CONFIGURATION.csv"',
}
for k, v in rep.items():
    code, n = re.subn(k, lambda m: v, code)
    print(k, n)
# optional subset
code = code.replace('if file.stem in filtered_patients\n', 'if file.stem in filtered_patients and (not os.environ.get("ONLY_IDS") or file.stem in os.environ["ONLY_IDS"].split(","))\n')
# stop after the pipeline calls (later cells are exploratory)
cut = code.find('run_representation_pipeline(EVAL_PATH)')
code = code[:cut + len('run_representation_pipeline(EVAL_PATH)')] + '\n'
Path(out).write_text('import os, matplotlib\nmatplotlib.use("Agg")\n' + code, encoding='utf-8')
print('wrote', out, 'subset hook:', 'ONLY_IDS' in code)
