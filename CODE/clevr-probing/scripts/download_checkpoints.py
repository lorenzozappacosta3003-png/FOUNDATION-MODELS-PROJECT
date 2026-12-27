import os
from pathlib import Path

os.environ.setdefault(
    "HF_HOME",
    str(Path.home() / ".cache" / "huggingface")
)

from huggingface_hub import snapshot_download

CHECKPOINTS = {
    "clip": "openai/clip-vit-large-patch14",
    "siglip": "google/siglip-large-patch16-256",
    "dinov2": "facebook/dinov2-large",
    "dinov2reg": "facebook/dinov2-with-registers-large",
}

def download_checkpoints():
    print("HF_HOME:", os.environ["HF_HOME"])
    for name, repo_id in CHECKPOINTS.items():
        print(f"\n[{name}] Downloading {repo_id}")
        path = snapshot_download(repo_id=repo_id)
        print(f"[OK] Download completed: {path}")
    print("\nAll checkpoints are ready!")

if __name__ == "__main__":
    download_checkpoints()
