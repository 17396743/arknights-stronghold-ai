"""Stage the official Windows x64 DirectML wheel beside the unchanged CPU runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

WHEEL = "onnxruntime_directml-1.24.4-cp314-cp314-win_amd64.whl"
SHA256 = "51d86bb949488e572b00422f344990a4a81d982416d73b6c0e4ced2bcd423d19"


def stage(wheel: Path, dest: Path):
    if wheel.name != WHEEL or hashlib.sha256(wheel.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Expected official {WHEEL} with sha256 {SHA256}")
    files = {}
    with zipfile.ZipFile(wheel) as z:
        for name in sorted(z.namelist()):
            if Path(name).parent not in (Path("onnxruntime"), Path("onnxruntime/capi")):
                continue
            # The Python bindings link ORT statically. The separate C API
            # runtime is not used here. Preserve the wheel's license notices.
            if name.endswith("/onnxruntime.dll"):
                continue
            out = dest / name
            out.parent.mkdir(parents=True, exist_ok=True)
            raw = z.read(name)
            out.write_bytes(raw)
            files[name] = hashlib.sha256(raw).hexdigest()
    manifest = json.dumps(dict(wheel=WHEEL, sha256=SHA256, files=files), indent=2).encode("ascii")
    (dest / "manifest.json").write_bytes(manifest)
    print("runtime", hashlib.sha256(manifest).hexdigest(), len(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    p.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "gpu" / "runtime")
    args = p.parse_args()
    stage(args.wheel, args.dest)
