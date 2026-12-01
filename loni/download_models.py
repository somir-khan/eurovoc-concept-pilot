"""Login-node download only, pinned revisions from prepared provenance."""
import os
from huggingface_hub import snapshot_download
from pilot.io import config, read, root

cfg = config()
for key, spec in read(root(cfg) / "data/models.lock.json").items():
    print(key, spec["repo"], spec["revision"], flush=True)
    snapshot_download(spec["repo"], revision=spec["revision"],
                      allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"],
                      ignore_patterns=["onnx/*", "openvino/*"], local_files_only=False)
