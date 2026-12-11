"""Checkpoint-local Transformers entry point using the release AutoProcessor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor
from transformers.utils.versions import require_version


class Embedder:
    def __init__(self, model_dir=None, device=None, max_frames=None, max_tokens=None):
        require_version('transformers==5.11.0')
        self.root=Path(model_dir or Path(__file__).parent).resolve()
        config = json.loads((self.root / 'config.json').read_text())
        is_moe = config['text_config']['model_type'] == 'qwen3_5_moe_text'
        sharded = device == 'auto' or (device is None and is_moe)
        placement = {'device_map': 'auto'} if sharded else {}
        self.model,info=AutoModel.from_pretrained(self.root,trust_remote_code=True,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True,**placement)
        if any(info.get(key) for key in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
            raise RuntimeError('Incomplete HF load: '+str(info))
        if not sharded:
            self.model.to(device or 'cuda')
        self.device = self.model.get_input_embeddings().weight.device
        self.model.eval()
        options={}
        if max_frames is not None:options['num_frames']=int(max_frames)
        if max_tokens is not None:options['max_token_length']=int(max_tokens)
        self.processor=AutoProcessor.from_pretrained(self.root,trust_remote_code=True,local_files_only=True,**options)

    def prepare(self,sample,media_root=None,return_trace=False):
        return self.processor.prepare(sample,media_root,return_trace=return_trace)

    @torch.inference_mode()
    def encode_prepared(self,inputs,dimension=None):
        moved={key:value.to(self.device) for key,value in inputs.items()}
        return self.model(**moved,dimension=dimension).embeddings.float().cpu().numpy()

    def encode(self,samples,media_root=None,dimension=None):
        return np.concatenate([self.encode_prepared(self.prepare(sample,media_root),dimension) for sample in samples])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=Path(__file__).parent)
    parser.add_argument('--samples',type=Path,required=True)
    parser.add_argument('--device',help='Defaults to cuda for Dense and auto for MoE')
    parser.add_argument('--dimension',type=int)
    parser.add_argument('--max-tokens',type=int)
    parser.add_argument('--max-frames',type=int)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    samples=json.loads(args.samples.read_text())
    embedder=Embedder(args.model_dir,args.device,args.max_frames,args.max_tokens)
    values=embedder.encode(samples,args.samples.resolve().parent,args.dimension)
    assert np.isfinite(values).all()
    if args.output:
        if args.output.is_symlink() or args.output.exists():
            raise ValueError('Use a new embedding output path')
        print('EMBEDDING_OUTPUT_PATH_MANIFEST',str(args.output),'bytes_before=0',
              'tensor_bytes',values.nbytes,flush=True)
        np.save(args.output,values)
    print(json.dumps(dict(ids=[sample['id'] for sample in samples],shape=list(values.shape),
        norms=np.linalg.norm(values,axis=1).tolist())))


if __name__=='__main__':
    main()
