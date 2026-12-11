"""Hub resolution and inference-only export of the original packed weights."""
from pathlib import Path
from shutil import copyfile
from types import MethodType


def resolve_weights(identifier, options):
    root = Path(identifier)
    subfolder = options.get("subfolder") or ""
    if not root.is_dir():
        from huggingface_hub import snapshot_download
        download = {k: options[k] for k in ("revision", "cache_dir", "token", "local_files_only",
                                             "force_download") if k in options}
        revision = options.get("_commit_hash") or getattr(options.get("config"), "_commit_hash", None)
        if revision:
            download["revision"] = revision
        patterns = ["*.py", "*.json", "*.safetensors", "*.jinja", "*.md", "*.txt", ".gitattributes", "LICENSE", "licenses/*"]
        prefix = subfolder.rstrip("/") + "/" if subfolder else ""
        root = Path(snapshot_download(str(identifier), allow_patterns=[prefix + p for p in patterns], **download))
    return root / subfolder


def bind_snapshot_save(model, checkpoint):
    # Quantized inference modules use kernel-specific layouts that differ from the file format.
    # Keep native packed weights and scales together when exporting a frozen model.
    def signature():
        return {n: (None if p.is_inference() else p._version, p.dtype, tuple(p.shape))
                for n, p in model.named_parameters()}

    versions = signature()

    def save(self, save_directory, **options):
        if options.get("push_to_hub") or options.get("state_dict") is not None:
            raise ValueError("Export the frozen checkpoint locally before uploading.")
        if versions != signature():
            raise ValueError("Requantize modified weights before exporting this checkpoint.")
        target = Path(save_directory)
        if target.resolve() == checkpoint.resolve():
            raise ValueError("Choose a separate output directory for the checkpoint.")
        target.mkdir(parents=True, exist_ok=True)
        for p in sorted(checkpoint.iterdir()):
            if p.is_file() and (p.suffix in {".py", ".json", ".safetensors", ".jinja", ".md", ".txt"}
                                or p.name in {".gitattributes", "LICENSE"}):
                copyfile(p, target/p.name)
        if (checkpoint/"licenses").is_dir():
            (target/"licenses").mkdir(exist_ok=True)
            for p in (checkpoint/"licenses").glob("*.txt"):
                copyfile(p, target/"licenses"/p.name)

    model.save_pretrained = MethodType(save, model)
