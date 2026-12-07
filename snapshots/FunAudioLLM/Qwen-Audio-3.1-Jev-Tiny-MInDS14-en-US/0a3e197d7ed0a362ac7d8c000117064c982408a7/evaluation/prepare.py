"""Make fixed partitions of the three English MINDS-14 configurations."""
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from fetch import REVISION, SHARDS

ROOT = Path(__file__).absolute().parent
QUESTION = 'Which banking intent does the caller express in audio_0?'
SALT = 'minds14-qwen-audio-jev-v1'
LOCALES = ['en-US', 'en-GB', 'en-AU']

def rank(record_id):
    return hashlib.sha256((SALT + '\0' + record_id).encode()).digest()

def save(name, obj):
    (ROOT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')

def main():
    tables = {}
    index = []
    seen_ids, seen_pcm = set(), set()
    schema_names = None
    assigned = {s: defaultdict(list) for s in ('train','validation','test')}
    for locale in LOCALES:
        source = ROOT/(locale+'.parquet')
        if hashlib.sha256(source.read_bytes()).hexdigest() != SHARDS[locale]:
            raise ValueError(f'Unexpected input for {locale}')
        table = pq.read_table(source, columns=['path','audio','intent_class'])
        tables[locale] = table
        schema = json.loads(table.schema.metadata[b'huggingface'])['info']['features']
        names = schema['intent_class']['names']
        if schema_names is None:
            schema_names = names
        assert names == schema_names and len(names) == 14
        groups = defaultdict(list)
        for i, row in enumerate(table.to_pylist()):
            clip = row['path']
            assert clip.startswith(locale+'~') and clip not in seen_ids
            seen_ids.add(clip)
            with sf.SoundFile(io.BytesIO(row['audio']['bytes'])) as audio:
                rate, channels, frames = audio.samplerate, audio.channels, len(audio)
                decoded = audio.read(dtype='int16',always_2d=True).astype('<i2').tobytes()
            pcm = hashlib.sha256(decoded).hexdigest()
            assert (rate, channels, pcm) not in seen_pcm, f'Duplicate waveform at {clip}'
            seen_pcm.add((rate, channels, pcm))
            target = names[row['intent_class']]
            groups[target].append((clip,i,pcm,frames,rate))
        for label, members in groups.items():
            members.sort(key=lambda member: rank(member[0]))
            n = max(1,round(len(members)*0.15))
            for j,(clip,i,pcm,frames,rate) in enumerate(members):
                split = 'test'
                if locale == 'en-US':
                    if j < n:
                        split = 'validation'
                    elif j >= 2*n:
                        split = 'train'
                assigned[split][locale].append(i)
                index.append(dict(id=clip,locale=locale,target=label,split=split,
                                  pcm_s16le_sha256=pcm,frames=frames,sample_rate=rate))
    assert len(index)==1809 and len(seen_ids)==len(seen_pcm)==len(index)
    # Mix intents in each manifest; the class prompt and answer order remain fixed.
    for split,by_locale in assigned.items():
        chunks=[tables[locale].take(by_locale[locale]) for locale in LOCALES if by_locale[locale]]
        rows=pa.concat_tables(chunks)
        order=sorted(range(len(rows)), key=lambda i:rank(rows['path'][i].as_py()))
        pq.write_table(rows.take(order),ROOT/(split+'.parquet'))
    with (ROOT/'split-index.csv').open('w', newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(index[0]));out.writeheader()
        out.writerows(sorted(index,key=lambda row:(row['split'],row['locale'],row['id'])))
    save('request.json',dict(task='choice',question_id='banking_intent',question=QUESTION,criteria=dict.fromkeys(schema_names)))
    counts={split:{locale:len(rows) for locale,rows in value.items() if rows} for split,value in assigned.items()}
    save('input-proof.json',{'source_revision':REVISION, 'shards':SHARDS, 'counts':counts,'unique_ids':len(seen_ids),'unique_decoded_waveforms':len(seen_pcm),'split_index_sha256':hashlib.sha256((ROOT/'split-index.csv').read_bytes()).hexdigest()})
    print(counts,flush=True)
if __name__=='__main__':
    main()
