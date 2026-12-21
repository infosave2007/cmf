"""Fetch missing public Space assets before building, or verify them offline with --check."""
import argparse
import hashlib
import os
import re
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
SPACE = "https://huggingface.co/spaces/infosave/embryo-340m/resolve/9123c6bf80f36bb981c34b563d81f896f4bff877"
MODEL = "https://huggingface.co/infosave/Embryo-340M-cmf/resolve"
# Path -> (byte limit, SHA-256). No directory listing, implicit credentials or model weights.
ASSETS = {
    "tests.json": (211153, "0178540b6bc813d0f150a09fd5e19cdfe3402dbdcc4c2f88e485a7ae53094444"),
    "tests.public.json": (44082, "a8e8df3674cd8722308068c1ca396840fb597fefe5615ff2b3b1fd0e018a4819"),
    "ifeval_pkg/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "ifeval_pkg/evaluation_lib.py": (6968, "1b192a69fd387f8e47be0b63c97470875e45688e2941cd12b98e0c8270f6f86b"),
    "ifeval_pkg/instructions.py": (55146, "571df93b6d725a248f2d58abc709a6f62cab38a69f0dac874dbd1ab0f753ad3a"),
    "ifeval_pkg/instructions_registry.py": (7224, "430dd4db5e9c512f55974bdc2a67b2fcb1534a735e2105dd4e73fa5b78c63a38"),
    "ifeval_pkg/instructions_util.py": (19538, "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b"),
    "roles/unit17-0.fcd": (30293, "b8c14526be98cfc6d9ea277940a05f423f03e026477fcedc32a3aa326ef9a05c"),
    "roles/unit18-0.fcd": (30293, "72da41a6181f1d77f58f85d2e8f2ac4f461c6cb23d4ccebfbf5cbe7c888ecfdf"),
    "roles/features.q12": (138240, "d30a1705380d016e5ad0da21ffd11f2e1a2047c41fc447cd9777c4cbf33f9811"),
    "roles/examples.json": (28067, "a59ec3a87555d6dec62796fde027748ab62369d754d0a36402cefc767dd46c66"),
}


def model_revision():
    lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    pins = [line.strip() for line in lines if re.match(r"\s*ARG\s+MODEL_REVISION\b", line, re.I)]
    if len(pins) != 1 or not re.fullmatch(r"ARG\s+MODEL_REVISION=[0-9a-f]{40}", pins[0], re.I):
        raise ValueError("Dockerfile must pin exactly one ARG MODEL_REVISION=<40 hex digits>")
    return pins[0].split("=")[1]


def verify(name, stream):
    size, digest = ASSETS[name]
    data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: size or SHA-256 mismatch")
    return data


def fetch(name, revision):
    base = f"{MODEL}/{revision}" if name.startswith("roles/") else SPACE
    with urlopen(f"{base}/{name}", timeout=45) as response:
        data = verify(name, response)
    path = ROOT / name
    path.parent.mkdir(exist_ok=True)
    # Publish verified bytes atomically; link fails if another process created the target.
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.link(temp.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only verify local files; no downloads or writes")
    args = parser.parse_args()
    revision = model_revision()
    missing = []
    for name in ASSETS:
        path = ROOT / name
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError(f"{name}: refusing symbolic link")
        if not path.exists():
            missing.append(name)
        elif not path.is_file():
            raise ValueError(f"{name}: not a regular file")
        else:
            with path.open("rb") as stream:
                verify(name, stream)
    if args.check and missing:
        raise ValueError("missing: " + ", ".join(missing))
    for name in missing:
        print(f"Fetching {name}")
        fetch(name, revision)
    print(f"Verified {len(ASSETS)} assets.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError) as exc:
        sys.exit(f"Asset sync failed: {exc}")
