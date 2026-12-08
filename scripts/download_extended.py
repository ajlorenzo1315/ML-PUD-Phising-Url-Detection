"""Download trusted public checkpoints and Ollama tags; save exact revisions."""
import argparse
import json
from pathlib import Path
from phishing.ml.extended import HF_MODELS, OLLAMA_MODELS, EXTENDED_MODELS, ollama_request


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', default=list(EXTENDED_MODELS), choices=list(EXTENDED_MODELS))
    p.add_argument('--output', type=Path, default=Path('models/checkpoints/extended.json'))
    p.add_argument('--offline', action='store_true')
    a=p.parse_args()
    from huggingface_hub import snapshot_download
    paths={}; cached={}; tags=set()
    for mid in a.models:
        if mid in HF_MODELS:
            repo,_=HF_MODELS[mid]
            if repo not in cached:
                print('[HF]',repo,flush=True)
                cached[repo]=snapshot_download(repo,local_files_only=a.offline,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','*.spm'])
            paths[mid]=cached[repo]
        else: tags.add(OLLAMA_MODELS[mid][0])
    for tag in sorted(tags):
        print('[OLLAMA]',tag,flush=True)
        available={m['name'] for m in ollama_request('/api/tags')['models']}
        if tag not in available:
            if a.offline: raise RuntimeError(f'Missing offline model {tag}')
            # CLI streams download progress; local server only.
            import subprocess, os
            subprocess.run(['ollama','pull',tag],check=True,env={**os.environ,'OLLAMA_HOST':'127.0.0.1:11434'})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(paths,indent=2))

if __name__=='__main__': main()
