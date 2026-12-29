"""Restartable grid, prioritized by seed and A/B/D01, never writes CNN artifacts."""
import argparse
import subprocess
import sys
from pathlib import Path
from scripts.eval_io import read_json

DATASETS=('circles_v1','circles_v2_position','circles_v3_position_radius','circles_radius_holdout')
GROUPS=('A','B','D01','C','D001','D1','E0','E01')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--datasets',nargs='+',default=DATASETS,choices=DATASETS)
    p.add_argument('--groups',nargs='+',default=GROUPS,choices=GROUPS)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--report-python',help='Optional PDF runtime; refresh evidence after each evaluation')
    a=p.parse_args()
    for seed in a.seeds:
        for subset in (('A','B','D01'),('C','D001','D1','E0','E01')):
            for ds in a.datasets:
                if not read_json(Path('data')/ds/'validation_report.json')['passed']:
                    raise ValueError('Dataset not accepted')
                for group in subset:
                    if group not in a.groups: continue
                    cmd=[sys.executable,'-u','-m','scripts.train_rsl_vit','--data-root',f'data/{ds}',
                         '--output',f'outputs/rsl_vit_v01/{ds}','--groups',group,'--seeds',str(seed),'--resume']
                    if a.smoke: cmd.append('--smoke')
                    subprocess.run(cmd,check=True)
                    if a.evaluate:
                        phase='smoke' if a.smoke else 'formal'
                        subprocess.run([sys.executable,'-u','-m','scripts.evaluate_vit','--run',
                            f'outputs/rsl_vit_v01/{ds}/{phase}/{group}/seed_{seed}'],check=True)
                        if a.report_python:
                            subprocess.run([sys.executable,'-m','scripts.compare_cnn_vit'],check=True)
                            subprocess.run([a.report_python,'-m','scripts.report_vit'],check=True)

if __name__=='__main__': main()
