"""Local SageNCP provider for the pinned 3DCodeBench text-to-3D runner."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from run_lmdeploy import MODEL_DIR, check_weights, engine_config, format_prompt, load_checkpoint, sample

BENCH_REV = 'ed9b49432de0b9c0ef3cadcb242f121edfc5acb4'
LMDEPLOY_REV = 'ac53d180ee4ada3cd349023b9f6814e8c3b1ae0e'
UNI_REV = '64e03c3c42c196e8cb5ed03857810af9fc9ac39c'
DATASET = 'YipengGao/3DCodeBench'
DATA_REV = 'b9ebb354234efcec00573e31917a07fe11603742'
DATA_SHA = 'a9617077bdc4bd83ca34c1d348e5854c74a2100c163bfe0d67d628942ba13a8e'
MODEL = 'Sage-NCP-Preview-9B-Blender'
SETTINGS = dict(task='text_to_3d', prompt_type='description', model=MODEL, provider='lmdeploy',
                thinking='off', temperature=0.3, max_output_tokens=32768, seed=42,
                parse_retries=3, max_sweeps=0, max_workers=1, max_render_retries=0)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def version(root):
    return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()


def dataset(root):
    names = sorted(p.name for p in root.glob('*_seed0') if p.is_dir())
    if len(names) != 212:
        raise ValueError(f'Expected 212 reference categories in {root}, found {len(names)}. Run download.')
    digest = hashlib.sha256()
    for name in names:
        for file in sorted([name + '.py', 'prompt_description.txt', 'prompt_instruction.txt']):
            key = f'{name}/{file}'
            digest.update(key.encode() + b'\0' + bytes.fromhex(sha(root / key)))
    if digest.hexdigest() != DATA_SHA:
        raise ValueError(f'The reference files in {root} do not match the pinned 3DCodeBench release.')
    return names


def download(root):
    """Fetch only the 636 benchmark files. Never overwrite local edits."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    def session():
        client = requests.Session()
        client.mount('https://', HTTPAdapter(max_retries=Retry(
            total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
        return client

    try:
        dataset(root)
        print(f'Already verified all 212 categories in {root}')
        return
    except (ValueError, FileNotFoundError):
        pass
    url = f'https://huggingface.co/api/datasets/{DATASET}/tree/{DATA_REV}/3DCodeBench'
    with session() as client:
        resp = client.get(url, params={'recursive': 'true', 'limit': 1000}, timeout=60)
        resp.raise_for_status()
        entries = [e for e in resp.json() if e['type'] == 'file']
    if len(entries) != 636:
        raise ValueError('Unexpected number of files in the pinned benchmark tree.')

    def fetch(group):
        with session() as client:
            for item in group:
                path = item['path']
                if not re.fullmatch(r'3DCodeBench/[\w.-]+_seed0/[\w.-]+\.(txt|py)', path):
                    raise ValueError(f'Unexpected benchmark path {path}')
                dest = root / Path(path).relative_to('3DCodeBench')
                exists = dest.exists()
                if exists:
                    data = dest.read_bytes()
                else:
                    url = f'https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REV}/{path}'
                    response = client.get(url, timeout=60)
                    response.raise_for_status()
                    data = response.content
                blob = f'blob {len(data)}\0'.encode() + data
                if hashlib.sha1(blob).hexdigest() != item['oid']:
                    raise ValueError(f'Unexpected file contents for {dest}. Check the local file and retry.')
                if not exists:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open('xb') as stream:
                        stream.write(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, [entries[i::4] for i in range(4)]))
    print(f'Verified {len(dataset(root))} categories (636 files) in {root}')


def local_call(ctx, settings, system_prompt, user_content):
    """3DCodeBench calls this once per attempt, including syntax retries."""
    idx = len(ctx['attempts'])
    seed = settings.seed + idx
    prompt, count = format_prompt(ctx['tok'], system_prompt, user_content, ctx['session'],
                                  settings.max_output_tokens, ctx['limit'])
    answer = sample(ctx['pipe'], prompt, ctx['stop'], seed, settings.temperature, settings.max_output_tokens)
    if answer.finish_reason not in ('stop', 'length'):
        raise RuntimeError(f'LMDeploy stopped with {answer.finish_reason!r}')
    text = answer.text or ''
    n = int(answer.generate_token_len)
    (ctx['folder'] / f'raw-{idx + 1}.txt').write_text(text, encoding='utf-8')
    ctx['attempts'].append(dict(seed=seed, input_tokens=count, output_tokens=n, finish_reason=answer.finish_reason))
    write_json(ctx['folder'] / 'attempts.json', ctx['attempts'])
    return text, dict(input_tokens=count, output_tokens=n, total_tokens=count + n, thoughts_tokens=0)


def manifest(bench, names, session):
    return dict(benchmark=BENCH_REV, dataset=DATASET, revision=DATA_REV, data_sha256=DATA_SHA,
                system_sha256=sha(bench / 'prompts/text_to_3d_system_prompt.txt'), lmdeploy=LMDEPLOY_REV,
                config_sha256=sha(MODEL_DIR / 'config.json'), index_sha256=sha(MODEL_DIR / 'model.safetensors.index.json'),
                settings=SETTINGS, session_len=session, top_p=1.0, top_k=0, stop_id=248046,
                retry_seed='seed + zero-based attempt index', instances=names)


def validate_run(run, spec):
    path = run / 'run.json'
    if not path.is_file() or json.loads(path.read_bytes()) != spec:
        raise ValueError(f'Run settings or selected tasks do not match {path}. Choose a new run directory.')
    pred = run / MODEL
    if pred.is_dir():
        extra = {p.name for p in pred.iterdir() if p.is_dir() and p.name != '_metrics'} - set(spec['instances'])
        if extra:
            raise ValueError(f'Unexpected result directories: {sorted(extra)}')
    return pred


def generate(args, names, system, data, runner, providers):
    from lmdeploy import pipeline
    from core.inputs import load_user_content

    path, cfg, tok, stop, limit = load_checkpoint(MODEL_DIR)
    check_weights(path, cfg)
    lengths = {}
    for name in names:
        desc = load_user_content(data / name, 'text_to_3d', 'description')
        if not desc:
            raise ValueError(f'Empty description: {name}')
        _, lengths[name] = format_prompt(tok, system, desc, args.session_len,
                                         SETTINGS['max_output_tokens'], limit)
    print(f'{len(names)} prompt(s), input range {min(lengths.values())}..{max(lengths.values())}, '
          f'session {args.session_len}, stop ID {stop}', flush=True)
    if args.stage == 'check':
        return
    run = args.run
    spec = manifest(args.bench, names, args.session_len)
    if not (run / 'run.json').exists():
        if run.exists() and any(run.iterdir()):
            raise ValueError('Choose an empty run directory.')
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / 'run.json', spec)
    pred = validate_run(run, spec)
    settings = SimpleNamespace(**{**runner.DEFAULTS, **SETTINGS, 'data_dir': data, 'output_dir': pred})
    providers._PROVIDER_FUNCS['lmdeploy'] = local_call
    pending = []
    for name in names:
        folder = pred / name
        log = folder / 'log.json'
        if log.exists():
            status = json.loads(log.read_bytes())['status']
            if status == 'ERR_PARSE' or (status == 'OK' and (folder / f'{name}.py').is_file()):
                continue
        pending.append(name)
    if not pending:
        print('All selected tasks have final records.')
        return
    with pipeline(str(path), backend_config=engine_config(args.session_len), trust_remote_code=False) as pipe:
        for i, name in enumerate(pending, 1):
            folder = pred / name
            ctx = dict(pipe=pipe, tok=tok, stop=stop, limit=limit, session=args.session_len,
                       attempts=[], folder=folder)
            # process_one owns parsing, syntax resampling, prompt.txt, the final script and log.json.
            if (folder / f'{name}.py').exists():
                raise ValueError(f'Incomplete record in {folder}. Review the files before resuming.')
            _, status, info, record = runner.process_one(ctx, settings, system, pred, data / name)
            print(f'[{i}/{len(pending)}] {name} {status} {info}', flush=True)
            with (run / 'generation.jsonl').open('a', encoding='utf-8') as f:
                print(json.dumps(record), file=f)
            if status not in ('OK', 'ERR_PARSE'):
                raise RuntimeError(f'Provider error on {name}: {info}')


def blender_runtime(executable):
    blender = shutil.which(executable)
    if not blender:
        raise FileNotFoundError('Set BLENDER to the Blender 5.0 executable.')
    blender = str(Path(blender).absolute())
    label = subprocess.check_output([blender, '--version'], text=True).splitlines()[0]
    if not label.startswith('Blender 5.0'):
        raise ValueError(f'Expected Blender 5.0, found {label}')
    probe = ('import bpy, bmesh, numpy, scipy, trimesh, shapely, skimage; '
             'from scipy.interpolate import BSpline; from skimage.measure import marching_cubes; '
             'from shapely import remove_repeated_points; print("Blender geometry imports passed")')
    subprocess.run([blender, '--background', '--factory-startup', '--python-exit-code', '1',
                    '--python-expr', probe], check=True)
    return blender, label


# Optional reference-only fix from the original Ascend evaluation. Validate the
# exact reference sources first and never edit a prediction or the upstream tree.
CORAL_REFERENCES = {
    'FanCoral_seed0': ('eef5b95928577a9a217186055f4824b7ace43ce411448de9dd650ebebf8c5c9a', 3),
    'ElkhornCoral_seed0': ('14a3d98e72a1fcfb0c7dcab4c75fd031e1b42aff3f5612241d81b5c1080bc514', 2),
}


def reference_bytes(src, fix_coral):
    data = src.read_bytes()
    if not fix_coral or src.stem not in CORAL_REFERENCES:
        return data
    digest, count = CORAL_REFERENCES[src.stem]
    jitter = b'np.random.normal(0, 1)'
    if hashlib.sha256(data).hexdigest() != digest or data.count(jitter) != count:
        raise ValueError(f'Unexpected coral reference file: {src}')
    return data.replace(jitter, b'np.random.uniform(-0.005, 0.005)')


def evaluate(args, data):
    run = args.run
    recorded = json.loads((run / 'run.json').read_bytes())
    names = recorded['instances']
    if not names or not set(names) <= set(dataset(data)) or len(names) != len(set(names)):
        raise ValueError('Invalid instance list in run.json.')
    pred = validate_run(run, manifest(args.bench, names, recorded['session_len']))
    refs = run / 'references'
    for name in names:
        folder = pred / name
        log = json.loads((folder / 'log.json').read_bytes())
        if log['status'] not in ('OK', 'ERR_PARSE') or (
                (log['status'] == 'OK') != (folder / f'{name}.py').is_file()):
            raise ValueError(f'Incomplete generation for {name}. Resume generate first.')
    blender, blender_version = blender_runtime(args.blender)
    options = dict(blender=blender_version, samples=args.samples, resolution=args.resolution,
                   engine='CYCLES', render_timeout=240, export_timeout=180, n_points=8192, seed=0)
    if args.fix_coral_references:
        options['adjusted_references'] = sorted(set(names) & CORAL_REFERENCES.keys())
    params = run / 'evaluation.json'
    if params.exists() and json.loads(params.read_bytes()) != options:
        raise ValueError('Cached results use different Blender settings. Use a fresh run directory.')
    write_json(params, options)
    for name in names:
        ref = refs / name
        ref.mkdir(parents=True, exist_ok=True)
        for fname in [name + '.py', 'prompt_description.txt']:
            src = data / name / fname
            target = ref / fname
            content = reference_bytes(src, args.fix_coral_references)
            if target.exists() and target.read_bytes() != content:
                raise ValueError(f'Reference changed: {target}')
            if not target.exists():
                target.write_bytes(content)

    def step(script, group, *flags):
        cmd = [sys.executable, str(args.bench / script), '--results-root', str(run), '--model', group, *flags]
        print('Running', *cmd[:2], group, flush=True)
        with (run / 'steps.jsonl').open('a', encoding='utf-8') as log:
            print(json.dumps(dict(started=datetime.now(timezone.utc).isoformat(), command=cmd)), file=log, flush=True)
            subprocess.run(cmd, check=True, cwd=args.bench)

    common = ['--blender', blender, '--workers', str(args.workers), '--instances', *names]
    render = ['--samples', str(args.samples), '--resolution', str(args.resolution),
              '--timeout', '240', '--engine', 'CYCLES', *common]
    step('core/render.py', MODEL, *render)
    step('metrics/executability.py', MODEL)
    for group in (MODEL, 'references'):
        step('core/export_glb.py', group, '--timeout', '180', *common)
    for name in names:
        if not (refs / name / 'glb' / f'{name}.glb').is_file():
            raise RuntimeError(f'Missing reference GLB: inspect {refs / name / "glb/export_log.json"}')
    reference = ['--data-root', str(refs)]
    step('metrics/shape_chamfer.py', MODEL, *reference, '--n-points', '8192', '--seed', '0')
    metrics = pred / '_metrics'
    rate = json.loads((metrics / 'executability.json').read_bytes())
    cd = json.loads((metrics / 'shape_chamfer.json').read_bytes())
    if rate['n_total'] != len(names) or cd['n_instances'] != len(names):
        raise RuntimeError('Scorer denominator does not match the selected tasks.')
    summary = dict(tasks=len(names), passed=rate['n_pass'], execution_rate=rate['n_pass'] / len(names),
                   valid_geometry=cd['n_ok'], cd=cd['cd'], cd_yawmin=cd['cd_yawmin'])
    if args.fix_coral_references:
        summary['adjusted_references'] = options['adjusted_references']
    write_json(run / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    if args.vision:
        step('core/render.py', 'references', *render)
        for name in names:
            ref = refs / name
            if not (ref / 'images').is_symlink() and not (ref / 'images').exists():
                (ref / 'images').symlink_to('renders', target_is_directory=True)
            if not all((ref / 'images' / f'Image_{n:03}.png').is_file() for n in (5, 15, 25, 35)):
                raise RuntimeError(f'Missing reference views in {ref}')
        for encoder in ('dinov2', 'dinov3', 'siglip2'):
            step('metrics/image_similarity.py', MODEL, *reference, '--encoder', encoder)
        step('metrics/text_image_similarity.py', MODEL, *reference, '--prompt-type', 'description')
    if args.uni3d:
        uni = Path(os.environ.get('UNI3D_REPO', args.bench / 'external/Uni3D')).resolve()
        if not (uni / 'models/point_encoder.py').is_file() or version(uni) != UNI_REV:
            raise ValueError('Set UNI3D_REPO to the pinned Uni3D checkout in README.md.')
        os.environ['UNI3D_REPO'] = str(uni)
        step('metrics/shape_uni3d.py', MODEL, *reference, '--task', 'text_to_3d', '--overwrite')
    print(f'Saved official metric reports under {metrics}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench', type=Path, required=True, help='Path to the pinned 3dcodebench checkout.')
    subs = p.add_subparsers(dest='stage', required=True)
    subs.add_parser('download', help='Fetch and verify the 212 reference categories.')
    for stage in ('check', 'generate'):
        sub = subs.add_parser(stage)
        sub.add_argument('--instances', nargs='+', help='Select exact category names, e.g. FoodBox_seed0')
        sub.add_argument('--session-len', type=int, default=34048)
        if stage == 'generate':
            sub.add_argument('--run', required=True, type=Path)
    sub = subs.add_parser('evaluate', help='Execute the generated and reference Python scripts in Blender.')
    sub.add_argument('--run', required=True, type=Path)
    sub.add_argument('--blender', default=os.environ.get('BLENDER', 'blender'))
    sub.add_argument('--workers', type=int, default=1)
    sub.add_argument('--samples', type=int, default=64)
    sub.add_argument('--resolution', type=int, default=512)
    sub.add_argument('--fix-coral-references', action='store_true',
                     help='Use the bounded disk jitter of the Ascend scoring setup for the two coral references.')
    sub.add_argument('--vision', action='store_true', help='Run the DINO and SigLIP 2 metrics.')
    sub.add_argument('--uni3d', action='store_true', help='Run the Uni3D geometry and text metrics.')
    args = p.parse_args()
    args.bench = args.bench.resolve(strict=True)
    if version(args.bench) != BENCH_REV:
        p.error(f'Use 3DCodeBench commit {BENCH_REV}')
    subprocess.run(['git', '-C', str(args.bench), 'diff', '--exit-code', '--quiet', 'HEAD',
                    '--', 'prompts', 'core', 'metrics'], check=True)
    data = args.bench / 'benchmark/categories'
    if args.stage == 'download':
        return download(data)
    if hasattr(args, 'run'):
        args.run = args.run.resolve()
    prompt_file = args.bench / 'prompts/text_to_3d_system_prompt.txt'
    if sha(prompt_file) != sha(MODEL_DIR / 'text_to_3d_system_prompt.txt'):
        p.error('The bundled and benchmark system prompts differ.')
    if args.stage == 'check' and os.environ.get('BLENDER'):
        blender_runtime(os.environ['BLENDER'])
    if args.stage == 'evaluate':
        if min(args.samples, args.resolution, args.workers) < 1:
            p.error('Use positive render settings and worker count.')
        return evaluate(args, data)
    names = dataset(data)
    if args.instances:
        unknown = set(args.instances) - set(names)
        if unknown:
            p.error(f'Unknown categories: {sorted(unknown)}')
        names = sorted(set(args.instances))
    sys.path.insert(0, str(args.bench))
    from core import providers, runner

    generate(args, names, prompt_file.read_text(encoding='utf-8').strip(), data, runner, providers)


if __name__ == '__main__':
    main()
