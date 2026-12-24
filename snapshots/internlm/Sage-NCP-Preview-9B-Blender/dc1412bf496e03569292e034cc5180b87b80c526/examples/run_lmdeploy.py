"""Load Sage-NCP-Preview-9B-Blender with InternLM/lmdeploy at ac53d180."""
import argparse
import ast
import json
import sys
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DESCRIPTION = (
    'A wooden dining chair with a slightly curved backrest, five narrow vertical '
    'slats, a rounded rectangular seat, and four tapered legs.'
)


def check_download(source):
    """Catch an incomplete model clone before starting the engine."""
    index = source / 'model.safetensors.index.json'
    shards = set(json.loads(index.read_bytes())['weight_map'].values())
    for name in sorted(shards | {'tokenizer.json'}):
        path = source / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Missing or empty {path}. Download the complete model snapshot.')
        with path.open('rb') as f:
            if f.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError(f'{path} is a Git LFS pointer. Run git lfs pull in the model directory.')


def check_weights(path, config):
    """Check the index and shard headers against LMDeploy without allocating GPU memory."""
    import torch
    from safetensors import safe_open
    from lmdeploy.pytorch.models.patch import build_model_from_hf_config

    model = build_model_from_hf_config(config, dtype=torch.bfloat16, device='meta')
    weights = json.loads((path / 'model.safetensors.index.json').read_bytes())['weight_map']
    params = dict(model.named_parameters())
    expected = {}
    for name, (target, index) in model._weight_targets.items():
        param = params[target]
        expected[name] = list((param if index is None else param[index]).shape)
    aux = 'model.concept_vq_pred_norm.weight'
    if aux in weights:
        expected[aux] = [config.hidden_size]
    if expected.keys() != weights.keys():
        raise ValueError(f'Unexpected or missing keys: {expected.keys() ^ weights.keys()}')
    shards = set(weights.values())
    for filename in sorted(shards):
        with safe_open(str(path / filename), framework='pt', device='cpu') as shard:
            if set(shard.keys()) != {k for k, v in weights.items() if v == filename}:
                raise ValueError(f'Shard does not match index: {filename}')
            for name in shard.keys():
                tensor = shard.get_slice(name)
                if tensor.get_shape() != expected[name] or tensor.get_dtype() not in ('BF16', 'F32'):
                    raise ValueError(f'Incompatible tensor: {name}')
    print(f'{type(model).__name__}: {len(shards)} shards, {len(weights)} tensor headers verified.')


def load_checkpoint(checkpoint):
    """Use the native SageNCP configuration from the original checkpoint directory."""
    from lmdeploy.hf_configs import NCP_CONFIG_CLASSES, config_from_pretrained
    from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
    from lmdeploy.pytorch.configurations.ncp import validate_ncp_config, validate_ncp_geometry
    from transformers import AutoTokenizer

    path = Path(checkpoint).resolve(strict=True)
    check_download(path)
    if 'sage_ncp' not in NCP_CONFIG_CLASSES:
        raise RuntimeError('Install InternLM/lmdeploy at ac53d180 using the bundled requirements.txt.')
    cfg = config_from_pretrained(str(path), trust_remote_code=False, local_files_only=True)
    if not isinstance(cfg, NCP_CONFIG_CLASSES['sage_ncp']) or cfg.architectures != ['SageNCPForCausalLM']:
        raise ValueError('Expected a native sage_ncp checkpoint with architecture SageNCPForCausalLM.')
    validate_ncp_config(cfg)
    validate_ncp_geometry(cfg)
    limit = AutoModelConfigBuilder.build(cfg).max_supported_session_len
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False, local_files_only=True)
    stop_id = tok.convert_tokens_to_ids('<|im_end|>')
    if stop_id != 248046 or tok.eos_token_id != 248044:
        raise ValueError('Expected <|im_end|> at 248046 and <|endoftext|> at 248044.')
    return path, cfg, tok, stop_id, limit


def format_prompt(tok, system, description, session_len, max_new_tokens, limit):
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': description}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    n_input = len(tok.encode(prompt, add_special_tokens=False))
    required = n_input + max_new_tokens
    if not required <= session_len <= limit:
        raise ValueError(f'{n_input} input + {max_new_tokens} output tokens require --session-len '
                         f'between {required} and {limit}. Shorten the prompt or lower --max-new-tokens if needed.')
    return prompt, n_input


def engine_config(session_len):
    from lmdeploy import PytorchEngineConfig

    return PytorchEngineConfig(tp=1, dtype='bfloat16', max_batch_size=1, max_prefill_token_num=4096,
                               session_len=session_len, enable_prefix_caching=False)


def sample(pipe, prompt, stop_id, seed, temperature, max_new_tokens):
    from lmdeploy import GenerationConfig

    generation = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                  temperature=temperature or 1.0, top_p=1.0, top_k=0,
                                  random_seed=seed, stop_token_ids=[stop_id])
    return pipe(prompt, gen_config=generation, do_preprocess=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', nargs='?', type=Path, default=MODEL_DIR)
    parser.add_argument('--prompt', default=DEFAULT_DESCRIPTION, help='Describe one object or coherent assembly.')
    parser.add_argument('--system-prompt-file', type=Path, default=MODEL_DIR / 'text_to_3d_system_prompt.txt',
                        help='Override the bundled 3DCodeBench system prompt.')
    parser.add_argument('--output', type=Path, help='Save the syntax-checked Python response to a new file.')
    parser.add_argument('--max-new-tokens', type=int, default=32768)
    parser.add_argument('--session-len', type=int, default=34048, help='Combined input and output budget.')
    parser.add_argument('--temperature', type=float, default=0.3, help='Use 0 for greedy decoding.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check-only', action='store_true', help='Validate metadata and prompt without a GPU.')
    args = parser.parse_args()
    if not 0 <= args.temperature <= 2 or args.max_new_tokens < 1:
        parser.error('Use a temperature in [0, 2] and a positive output limit.')
    if args.output and not args.check_only and args.output.exists():
        parser.error(f'{args.output} already exists. Choose another output path.')
    system = args.system_prompt_file.read_text(encoding='utf-8').strip()
    if not system or not args.prompt.strip():
        parser.error('Both the system prompt and object description must be nonempty.')
    from lmdeploy import pipeline

    path, cfg, tok, stop_id, limit = load_checkpoint(args.checkpoint)
    try:
        prompt, n_input = format_prompt(tok, system, args.prompt, args.session_len, args.max_new_tokens, limit)
    except ValueError as exc:
        parser.error(str(exc))
    backend = engine_config(args.session_len)
    if args.check_only:
        check_weights(path, cfg)
        print(f'{cfg.architectures[0]}, context={limit}, input={n_input}, session={backend.session_len}, '
              f'model_type={cfg.model_type}, chat stop={stop_id}, EOS={tok.eos_token_id}. No generation requested.')
        return

    # The prompt already contains the checkpoint's chat template.
    with pipeline(str(path), backend_config=backend, trust_remote_code=False) as pipe:
        answer = sample(pipe, prompt, stop_id, args.seed, args.temperature, args.max_new_tokens)
        if answer.finish_reason not in ('stop', 'length') or not answer.text.strip():
            raise RuntimeError(f'Generation failed: {answer!r}')
        if answer.finish_reason == 'length':
            print('Output reached the token limit and may be incomplete.', file=sys.stderr)
        if args.output:
            ast.parse(answer.text, filename=str(args.output))
            with args.output.open('x', encoding='utf-8', newline='') as output:
                output.write(answer.text)
            print(f'Saved {args.output}. Review it before running it in Blender.', file=sys.stderr)
        else:
            sys.stdout.write(answer.text)


if __name__ == '__main__':
    main()
