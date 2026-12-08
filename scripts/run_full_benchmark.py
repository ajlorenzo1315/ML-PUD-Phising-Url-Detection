"""Run a selected campaign without shell expansion or hidden background jobs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--campaign',choices=['smoke','models','splits','cleaning','features','optimization','learning','sampling','full','nlp','deep'],default='smoke'); p.add_argument('--dataset',nargs='+',default=['synthetic']); p.add_argument('--max-runs',type=int,default=0); p.add_argument('--dry-run',action='store_true'); p.add_argument('--output',default='results/benchmark'); a=p.parse_args()
    cfg=json.loads((ROOT/'configs/experimental_campaigns.json').read_text())[a.campaign]
    command=[sys.executable,str(ROOT/'scripts/benchmark_ml.py'),'--dataset',*a.dataset,'--output',a.output,'--max-runs',str(a.max_runs),*cfg]
    if a.dry_run: command.append('--dry-run')
    print(command,flush=True); subprocess.run(command,cwd=ROOT,check=True)
if __name__=='__main__': main()
