"""Download the explicitly verified UCI dataset archive; other sources are manual."""
import argparse
import io
import json
import zipfile
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',default='all'); a=p.parse_args()
    cfg=json.loads((ROOT/'configs/datasets.json').read_text())
    for name,spec in cfg.items():
        if a.dataset not in ('all',name): continue
        print(name,spec['reference'])
        if name!='phiusiil': print('Manual: download URL/label table from the source and configure datasets.json'); continue
        response=requests.get('https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip',timeout=(15,180)); response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            entries=[x for x in archive.namelist() if Path(x).name=='PhiUSIIL_Phishing_URL_Dataset.csv']
            if len(entries)!=1: raise ValueError('Unexpected archive layout')
            target=ROOT/spec['files'][0]['path']; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(archive.read(entries[0])); print(target)
if __name__=='__main__': main()
