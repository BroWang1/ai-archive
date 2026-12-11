"""Read an embedding checkpoint's single or indexed Safetensors weights."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path

from safetensors import safe_open


@contextmanager
def open_embedding_weights(directory):
    directory = Path(directory)
    index = directory / 'model.safetensors.index.json'
    with ExitStack() as stack:
        if not index.is_file():
            yield stack.enter_context(safe_open(directory / 'model.safetensors', framework='pt', device='cpu'))
            return
        mapping = json.loads(index.read_text())['weight_map']
        by_shard = {}
        for tensor, filename in mapping.items():
            if Path(filename).name != filename or not filename.endswith('.safetensors'):
                raise ValueError(f'Invalid weight index shard: {filename}')
            by_shard.setdefault(filename, set()).add(tensor)
        if not mapping or set(by_shard) != {p.name for p in directory.glob('*.safetensors')}:
            raise ValueError('Weights do not match the index inventory')
        readers = {}
        for filename, keys in by_shard.items():
            reader = stack.enter_context(safe_open(directory / filename, framework='pt', device='cpu'))
            if set(reader.keys()) != keys:
                raise ValueError(f'Weight index tensor mismatch for {filename}')
            readers[filename] = reader

        class IndexedWeights:
            def keys(self):
                return mapping.keys()

            def get_tensor(self, tensor):
                return readers[mapping[tensor]].get_tensor(tensor)

        yield IndexedWeights()
