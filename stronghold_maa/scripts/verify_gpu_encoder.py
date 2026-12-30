"""Offline equivalence check for the Rust/DirectML encoder bridge. No device input."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import engine_profiles, gpu_settings as gpu
from agent.alphaark_runtime import AlphaArkRuntime
from agent.model_registry import NATIVE_PROFILES
from verify_stronghold_engine import samples


def indexed(result):
    scores = {}
    for row in result["ranked"]:
        k = json.dumps({k: v for k, v in row.items() if k != "logit"}, sort_keys=True)
        scores.setdefault(k, []).append(row["logit"])
    return scores


def compare(result, ref):
    one, two = indexed(result), indexed(ref)
    if one.keys() != two.keys() or result["phase"] != ref["phase"]:
        raise ValueError("Candidate set differs")
    top = {k: v for k, v in result["ranked"][0].items() if k != "logit"}
    best = {k: v for k, v in ref["ranked"][0].items() if k != "logit"}
    if top != best:
        raise ValueError("Top choice differs")
    error = abs(result["value"] - ref["value"])
    for key, values in one.items():
        for a, b in zip(sorted(values), sorted(two[key]), strict=True):
            error = max(error, abs(a - b))
    if not 0 <= error <= .002:
        raise ValueError(f"Model output error {error}")
    return error


def verify(key, folder, coop=False):
    # Probe the requested installation directly, without applying local user selections.
    activation = engine_profiles.switches(key)["activation"]
    exe = engine_profiles.validate_engine(force=True)

    class Probe(AlphaArkRuntime):
        def _assets(self):
            return folder

        def _launch_spec(self, version):
            return ([str(exe), "--model", key] + (["--coop"] if coop else []),
                    dict(profile_id=key, activation=activation, unified=1))

    cases = [q for _, q in samples(key, folder) if q["op"] == "rank"]
    report = dict(activation=activation, cases=len(cases))
    baseline, errors = [], []
    for enabled in (False, True):
        gpu._active = dict(gpu.DEFAULT, enabled=enabled)
        runner = Probe(root=folder, checker=lambda **kw: {})
        try:
            runner.request("rank", cases[0])
            times = []
            for i, q in enumerate(cases):
                start = time.perf_counter()
                result = runner.request("rank", q)
                times.append(1000 * (time.perf_counter() - start))
                if enabled:
                    errors.append(compare(result, baseline[i]))
                else:
                    baseline.append(result)
            report["dml_ms" if enabled else "cpu_ms"] = round(statistics.median(times), 3)
            if enabled:
                if not runner._bridge or not runner._bridge.ready or runner._bridge.count <= len(cases):
                    raise ValueError("GPU unavailable or Rust first-frame check failed")
                report["max_error"] = max(errors)
        finally:
            runner.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    os.environ["SH_GPU_PROBE"] = "1"
    os.environ.pop("STRONGHOLD_LEGACY_RULES", None)
    results = {}
    failures = {}
    for key, profile in NATIVE_PROFILES.items():
        folder = args.models / profile.package_id
        if key == "unified_metav3_carry":
            folder /= "carry_v61"
        if not folder.is_dir():
            continue
        for coop in ((False, True) if key == "alphaark_v040" else (False,)):
            name = key + ("-coop" if coop else "")
            try:
                results[name] = verify(key, folder, coop)
                print(name, results[name], flush=True)
            except Exception as exc:
                failures[name] = str(exc)
                print("FAIL", name, exc, flush=True)
    if args.output:
        args.output.write_text(json.dumps(dict(results=results, failures=failures), indent=2), encoding="utf8")
    return 1 if failures or not results else 0


if __name__ == "__main__":
    raise SystemExit(main())
