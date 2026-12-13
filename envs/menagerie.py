"""Download just the pinned Menagerie scene and its meshes, once per machine."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def _ensure_file(path, url, digest):
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            checksum = hashlib.sha256()
            with urlopen(url, timeout=30) as response:
                while chunk := response.read(128 * 1024):
                    checksum.update(chunk)
                    output.write(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Menagerie checksum mismatch for {path.name}")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def scene(robot):
    manifest = json.loads(Path(__file__).with_suffix(".json").read_text())
    commit = manifest["commit"]
    root = Path.home() / ".cache" / "vnrobo_rl" / commit / robot
    base = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{commit}/unitree_{robot}"
    for name, digest in manifest["models"][robot].items():
        _ensure_file(root / name, f"{base}/{name}", digest)
    return str(root / "scene.xml")
