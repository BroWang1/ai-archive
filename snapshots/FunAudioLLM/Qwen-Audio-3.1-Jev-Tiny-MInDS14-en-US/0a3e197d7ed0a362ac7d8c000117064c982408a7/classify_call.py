"""Classify one audio recording into the 14 MInDS-14 banking intents."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

BASE_MODEL = 'FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny'
BASE_REVISION = '63057b786f90c0faf5a98ffaa285e05c9bb76a5d'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('--base',type=Path,help='Use a local copy of the pinned original Tiny model')
    parser.add_argument('--gpus',type=int,choices=[0,1],default=0,help='0 for CPU, 1 for one GPU')
    parser.add_argument('--original',action='store_true',help='Use the original Tiny head for comparison')
    args=parser.parse_args()
    asset_dir=Path(__file__).absolute().parent
    request=json.loads((asset_dir/'request.json').read_text())
    request['audio']=[str(args.audio.resolve(strict=True))]
    base=args.base or snapshot_download(BASE_MODEL, revision=BASE_REVISION)
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'request.json'
        path.write_text(json.dumps(request))
        cmd=[sys.executable,'-m','qwen_audio_jev','--backend','hf','--checkpoint',str(base),
             '--gpus',str(args.gpus),'--input',str(path)]
        if not args.original:
            descriptor = asset_dir/'decision-head.json'
            # SDK 0.4.1 locates the weights next to the descriptor's real path.
            if descriptor.is_symlink():
                for name in ('decision-head.json', 'choice.safetensors'):
                    shutil.copyfile(asset_dir/name, Path(temp)/name)
                descriptor = Path(temp)/'decision-head.json'
            cmd+=['--decision-head',str(descriptor)]
        subprocess.run(cmd,check=True)
if __name__=='__main__':
    main()
