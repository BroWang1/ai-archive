from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, time
from urllib.request import Request, urlopen

REVISION = '40ce77cb32a384e4d50a568e1ec39ac804019d33'
SHARDS = {
    'en-US': '37004471dc896ce20771b3fdda0ee8fb33ec7a030fb4e2fd047c561ec0a1ee30',
    'en-GB': '52c988dc66991be64109bb7043fd3acb8c00a7cfc1006670ee0b3906868a9b00',
    'en-AU': '74476455327528992aa23a321ca3f1de3037c863a7d76b56e2a05df19cba4bab',
}
def fetch(locale):
    expected = SHARDS[locale]
    target = Path(locale + '.parquet')
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return locale
    host = os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
    url = f'{host}/datasets/PolyAI/minds14/resolve/{REVISION}/{locale}/train-00000-of-00001.parquet'
    tmp = target.with_suffix('.part')
    for attempt in range(3):
        try:
            import shutil
            request = Request(url + f'?download=true&run={attempt}',headers={'User-Agent':'Jev-reproduction/1.0'})
            with urlopen(request,timeout=90) as stream, tmp.open('wb') as out:
                shutil.copyfileobj(stream,out)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError('The shard digest does not match the source revision')
            tmp.replace(target)
            return locale
        except Exception:
            if attempt==2: raise
            time.sleep(2+attempt)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        for item in pool.map(fetch, SHARDS): print(item,flush=True)
