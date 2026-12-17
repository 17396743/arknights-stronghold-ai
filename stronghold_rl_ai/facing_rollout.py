"""Collect matched four-facing samples or evaluate a sidecar with a frozen V8 ONNX policy.

Use a separate Python process for each worker. ONNX Runtime is needed here, not PyTorch.
The public rollout exposes only the forecast to the agent, then restores the actual
wave once all decisions are complete. Simulated alternatives are training labels only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

from combat_sim import FACINGS, CombatResult
from env import ACT_PLACE_START, BOARD_COLS, BOSS_ROUND_START, StrongholdRLEnv
from facing_policy import FacingPolicy, N_FEATURES, SCHEMA, features, refacing

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(difficulty_mode="mode_single_20", enable_v8_obs=True, enable_tile_placement=True,
                pure_outcome_reward=True, r14_primary_clear=True, boss_hp_scale=1.0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def quality(r: CombatResult, rnd: int, hp: int) -> float:
    """Only compare sibling battles. Prefer living to R14, then killing the boss."""
    lost = min(r.hp_damage, 10) if rnd < BOSS_ROUND_START else r.hp_damage
    clear = lost < hp
    kill_ratio = r.killed / max(1, r.total_enemies)
    if rnd >= BOSS_ROUND_START and r.boss_total:
        won = r.boss_leaks == 0 and r.boss_killed >= r.boss_total
        progress = 1.0 - r.boss_hp_remaining / max(1.0, r.boss_hp_total)
        return (2.0 * won + float(won and clear) + progress + 0.05 * kill_ratio
                - 0.001 * (r.boss_kill_sec or 0.0) - 0.003 * r.operator_deaths)
    return (float(clear) - 0.12 * lost + 0.15 * kill_ratio - 0.012 * r.operator_deaths
            - 0.002 * r.duration_sec)


class FacingRolloutEnv(StrongholdRLEnv):
    def __init__(self, *, public=True, collect=False, **kwargs):
        self.public = public
        self.collect = collect
        self._settling = False
        self.samples = []
        super().__init__(**kwargs)

    def _forecast(self):
        self.current_spawns, self.current_preview = self.catalog.waves.forecast_wave(self.round_num, None)
        m = self.catalog.maps[self.map_data.map_id]
        self.map_data = m.for_wave(self.current_spawns) if self.round_num >= BOSS_ROUND_START else m

    def reset(self, *, seed):
        self.episode_seed = seed
        self.sample_rng = random.Random(seed ^ 0xFAC3)
        self._settling = False
        self.rotated = self.deployed = self.waves = self.replays = 0
        self.r14_hp = None
        self.choices = bytearray()
        obs, info = super().reset(seed=seed)
        if self.public:
            self._actual = self.current_spawns, self.current_preview
            self._forecast()
            return self.get_obs(), self._build_info()
        return obs, info

    def _auto_select_roster(self):
        # Between rounds the parent picks a roster before sampling next round's wave.
        if self.public and self._settling:
            self._forecast()
            self._settling = False
        return super()._auto_select_roster()

    def _finalize_round_after_placement(self, placement):
        rnd = self.round_num
        team = placement.placed
        provisional = self._placed_this_wave
        assert len(provisional) == len(team)
        self.waves += 1
        self.deployed += len(team)
        self.choices.extend((rnd, len(team)))
        for p, q in zip(provisional, team):
            assert p.unit is q.unit and (p.col, p.row) == (q.col, q.row)
            self.choices.extend((p.col, p.row, FACINGS.index(q.facing)))
            self.rotated += int(p.facing != q.facing)
        # Snapshot only inputs available at the time we chose the facing.
        self._examples = None
        if self.collect and team:
            x = features(self.map_data, team, round_num=rnd, has_flying=self.current_preview.has_flying)
            # Prefer units whose orientation actually changes range or a directional skill.
            ids = []
            for i, p in enumerate(team):
                u = p.unit
                if (u.front_ally_sp_on_skill or u.witness_stun_8adj or u.name == "凛御银灰" or
                        any(refacing(p, d).attack_cells != p.attack_cells or
                            refacing(p, d).skill_attack_cells != p.skill_attack_cells for d in FACINGS)):
                    ids.append(i)
            limit = 4 if rnd >= BOSS_ROUND_START else (2 if rnd >= 9 else 1)
            selected = self.sample_rng.sample(ids, min(limit, len(ids)))
            self._examples = x, selected, [FACINGS.index(p.facing) for p in provisional]
        if self.public:
            self._settling = True
            self.current_spawns, self.current_preview = self._actual
            self.map_data = self.catalog.maps[self.map_data.map_id].for_wave(self.current_spawns)
        try:
            reward = super()._finalize_round_after_placement(placement)
            if rnd == 14:
                self.r14_hp = int(self.hp)
            if self.public and not self.done:
                assert self.round_num == rnd + 1
                self._actual = self.current_spawns, self.current_preview
            return reward
        finally:
            self._settling = False
            if self.public:
                self._forecast()

    def _run_wave_combat(self, placed, **options):
        base = super()._run_wave_combat(placed, **options)
        if self._examples is None:
            return base
        # No simulator re-seeding or extra draws from the episode RNG. Only orientation differs.
        x, selected, teacher = self._examples
        rnd = int(options["round_num"])
        before = self._combat_rng.getstate()
        for i, p in enumerate(placed):
            scores = np.zeros(4, dtype=np.float32)
            if i in selected:
                for j, d in enumerate(FACINGS):
                    if p.facing == d:
                        res = base
                    else:
                        siblings = placed[:i] + (refacing(p, d),) + placed[i+1:]
                        res = super()._run_wave_combat(siblings, **options)
                        self.replays += 1
                    scores[j] = quality(res, rnd, self.hp)
            self.samples.append((x[i], teacher[i], scores, i in selected, rnd, self.episode_seed))
        assert before == self._combat_rng.getstate()
        return base


@lru_cache(maxsize=1)
def actor(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])
    if [(a.name, a.shape[-1]) for a in session.get_inputs()] != [("obs", 2119), ("action_mask", 56)]:
        raise ValueError("Expected the 2119/56 V8 actor")
    return session


def play(env, session, seed):
    obs, info = env.reset(seed=seed)
    steps = bytearray()
    opening = (info["map_id"], sorted(env.banned_core), list(env.strategy_candidates))
    total = 0.
    while not env.done:
        mask = info["action_mask"]
        scores, = session.run(["logits"], {"obs": obs[None], "action_mask": mask[None]})
        action = int(np.argmax(scores[0]))
        if not mask[action] or not np.isfinite(scores[0][mask]).all():
            raise ValueError("Invalid base action")
        tile = env.in_placement_phase and action >= ACT_PLACE_START
        steps.append(action)
        obs, reward, _, truncated, info = env.step(action)
        total += reward
        if truncated or len(steps) > 3000 or not np.isfinite(total):
            raise RuntimeError(f"Bad trajectory {seed}")
        if tile:
            q = (env._placed_this_wave if env.in_placement_phase else env.last_placement.placed)[-1]
            assert divmod(action - ACT_PLACE_START, BOARD_COLS) == (q.row, q.col)
    assert bool(info["cleared"]) == bool(info["real_r14_cleared"])
    return dict(seed=seed, opening=opening, strategy=info["strategy"], r14=int(info["cleared"]),
                r15=int(info["r15_boss_cleared"]), r14_hp=env.r14_hp, end=int(info["round"]),
                r14_dmg=float(info["r14_boss_dmg_ratio"]), hp=int(info["hp"]), total=total,
                placements=env.deployed, changed=env.rotated, waves=env.waves, replays=env.replays,
                actions=hashlib.sha256(steps).hexdigest(), layout=hashlib.sha256(env.choices).hexdigest())


@lru_cache(maxsize=1)
def environment(base, sidecar, public, collect):
    policy = FacingPolicy.load(sidecar, base_path=base) if sidecar else None
    return FacingRolloutEnv(public=public, collect=collect, data_dir=ROOT/"data",
                            facing_policy=policy, **SETTINGS)


def block(args, start, count, stamp):
    file = args.out / f"games_{start}.json"
    data = args.out / f"examples_{start}.npz"
    if file.is_file():
        old = json.loads(file.read_text(encoding="utf-8"))
        if (old["stamp"] != stamp or [r["seed"] for r in old["games"]] != list(range(start, start+count))
                or (args.collect and digest(data) != old["examples_sha256"])):
            raise RuntimeError("Incompatible cached run")
        return old["games"]
    env = environment(args.base, args.policy, not args.raw, args.collect)
    session = actor(args.base)
    env.samples.clear()
    games = [play(env, session, s) for s in range(start, start + count)]
    meta = dict(stamp=stamp, games=games)
    if args.collect:
        x, teacher, scores, active, rnd, seed = zip(*env.samples)
        np.savez_compressed(data, x=np.asarray(x, dtype=np.float32), teacher=np.asarray(teacher, np.int64),
                            scores=np.asarray(scores, np.float32), active=np.asarray(active, bool),
                            rnd=np.asarray(rnd, np.int8), seed=np.asarray(seed, np.int64))
        meta.update(examples_sha256=digest(data), n=len(x), matched=sum(active))
        env.samples.clear()
    write_json(file, meta)
    return games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Diagnostic with true enemy preview")
    args = parser.parse_args()
    if min(args.first, args.count, args.workers, args.block) <= 0:
        parser.error("Parameters must be positive")
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 for reproducible paired runs")
    args.out.mkdir(parents=True, exist_ok=True)
    files = [ROOT/f for f in ("env.py", "combat_sim.py", "facing_policy.py", "facing_rollout.py",
                               "recruitment.py")]
    files.extend(sorted((ROOT/"data").glob("*.json")))
    stamp = dict(base=digest(args.base), policy=digest(args.policy) if args.policy else None,
                 collect=args.collect, public=not args.raw, schema=SCHEMA, dim=N_FEATURES,
                 files={p.name: digest(p) for p in files})
    start = time.monotonic()
    games = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(block, args, s, min(args.block, args.first+args.count-s), stamp)
                for s in range(args.first, args.first+args.count, args.block)]
        for i, future in enumerate(as_completed(jobs), 1):
            games.extend(future.result())
            if i % max(1, len(jobs)//24) == 0 or i == len(jobs):
                print(i, "/", len(jobs), "games", len(games), "sec", round(time.monotonic()-start, 2), flush=True)
    games.sort(key=lambda r: r["seed"])
    assert [r["seed"] for r in games] == list(range(args.first, args.first+args.count))
    result = {k: sum(g[k] for g in games) for k in ("r14","r15","placements","changed","replays","waves")}
    result.update(first=args.first, n=len(games), seconds=round(time.monotonic()-start, 2))
    print(json.dumps(result), flush=True)
    write_json(args.out/"summary.json", dict(stamp=stamp, result=result))


if __name__ == "__main__":
    main()
