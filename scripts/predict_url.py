"""Offline demo: only load trusted locally produced joblib files."""
import argparse
from pathlib import Path
import joblib
from phishing.ml.evaluation import scores

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',type=Path,required=True); p.add_argument('url',nargs='+'); a=p.parse_args(); bundle=joblib.load(a.model); values,kind=scores(bundle['estimator'],a.url)
    for url,value in zip(a.url,values): print({'url':url,'prediction':'phishing' if value>=bundle['threshold'] else 'legitimate','score':float(value),'score_kind':kind,'threshold':bundle['threshold']})
if __name__=='__main__': main()
