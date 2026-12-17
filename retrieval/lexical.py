"""Run the original lexical study from the retrieval directory."""
import argparse
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
from pathlib import Path
import subprocess
import sys
import data
import study
import controls
import ablation
import coverage_groups
import report
import tables

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='Include fixed test evaluation')
    args = parser.parse_args()
    splits = ['train','validation'] + (['test'] if args.test else [])
    rows, coverage = data.prepare('cache', splits)
    study.run(rows,coverage,'run')
    controls.run(rows,'run')
    ablation.run(rows,'run')
    for split in splits[1:]:
        report.summarize('run',split,'results')
        ablation.summarize('run',split,'results')
        coverage_groups.summarize('run',split,'results')
    if args.test:
        tables.write('results','results')
        subprocess.run([sys.executable,str(Path(__file__).with_name('manuscript_values.py')),
                        'results','results'],check=True)
