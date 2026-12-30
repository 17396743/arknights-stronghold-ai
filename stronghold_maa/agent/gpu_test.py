"""Synthetic local test. Never connects to a game or starts a live task."""
import json
import sys
import time
import statistics
import numpy as np
from . import gpu_settings as gpu


def timed(fn):
    fn()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter()-start)*1000)
    return round(statistics.median(samples), 3), result


def run(key):
    rng = np.random.default_rng(2026)
    ort = gpu.runtime()
    if key == 'native':
        from . import gpu_native as native
        from .model_registry import NATIVE_PROFILES
        for name in ("alphaark_v040", *NATIVE_PROFILES):
            folder = gpu.ROOT / "models" / name
            if folder.is_dir() and all(p.is_file() for p in native.paths(folder, name)):
                model = native.graph(folder, name)
                break
        else:
            raise ValueError("未安装兼容的原生经济模型")
    else:
        path = next((gpu.ROOT/'models'/'vision_ai').rglob('rec.onnx'), None)
        if path is None:
            raise ValueError("未安装对应视觉模型")
        model = path.read_bytes()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cpu = ort.InferenceSession(model, opts, providers=['CPUExecutionProvider'])
    gpu_sess = gpu.dml_session(model)
    if key == 'native':
        feed = {'x': rng.normal(size=cpu.get_inputs()[0].shape).astype('f'),
                'bias': np.zeros((1,1,1,128), np.float32)}
    else:
        feed = {cpu.get_inputs()[0].name:rng.normal(size=(1,3,48,128)).astype('f')}
    a, ref = timed(lambda:cpu.run(None,feed)[0])
    b, got = timed(lambda:gpu_sess.run(None,feed)[0])
    err = float(np.abs(got-ref).max())
    if not np.isfinite(err) or err > .001:
        raise ValueError(f'偏差过大 {err:.3g}')
    return dict(cpu=a, gpu=b, error=round(err,7))


def main():
    gpu._active = dict(gpu.validated(json.loads(sys.argv[1])),enabled=True)
    idx = gpu.device()
    rows = {}
    for key in ('native','vision'):
        try:
            rows[key] = run(key)
        except Exception as exc:
            rows[key] = {'failure':str(exc)[:100]}
    print('GPU_RESULT '+json.dumps(dict(device=idx, rows=rows)), flush=True)


if __name__ == '__main__':
    main()
