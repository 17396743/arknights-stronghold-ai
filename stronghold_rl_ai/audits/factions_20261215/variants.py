"""Small, deliberately partial interventions. No production file or ONNX graph is changed."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import inspect
import json
from pathlib import Path
import random
import textwrap

from evaluate import env
import combat_sim as cs

REF = json.loads(Path(__file__).with_name("reference.json").read_text("utf8"))
IMMUNE = {key: frozenset(val["immune"]) for key, val in REF["bosses"].items()}

# Only apply to explicit +ATK skills. A blackboard atk_scale is not the same modifier.
V_ATTACK = ("维娜·维多利亚", "涤火杰西卡", "白铁", "酒神")
AB = ("stun", "cold", "feared", "attract", "groundBound", "palsy")


def can_apply(enemy, kind):
    return kind not in IMMUNE.get(enemy.key, ())


class Distinct:
    """Test the damage gate only. The random statuses do not change movement/AI in this probe."""
    def __init__(self, seed):
        # A separate stream leaves the existing simulator's roll sequence alone.
        self.rng = random.Random(f"{seed}:distinct")
        self.targets = {}

    def apply(self, en, now, dur):
        key = self.rng.choice(AB)
        if (key == "groundBound" and not en[0].flying) or not can_apply(en[0], key):
            return
        # Retain the enemy until wave end to prevent Python reusing its object id.
        status = self.targets.setdefault(id(en), (en, {}))[1]
        expiry = now + dur * (0.5 if key == "groundBound" and en[0].weight > 3 else 1.)
        status[key] = max(status.get(key, 0.), expiry)

    def count(self, en, now):
        current = {k for k, t in self.targets.get(id(en), (None, {}))[1].items() if t > now + 1e-9}
        if en[14] > 0 or en[15] > 0:
            current.add("cold")
        if en[20] > 0 and can_apply(en[0], "stun"):
            current.add("stun")
        if en[39] > 0 and can_apply(en[0], "palsy"):
            current.add("palsy")
        return len(current)


def source_edit(source, before, after, n=1):
    if source.count(before) != n:
        raise RuntimeError(f"Simulator source changed at {before!r}")
    return source.replace(before, after)


def use_basic_flags(src, flags):
    if "fear" in flags:
        for en in ("en", "en_sk"):
            start = f"{en}[20] = max({en}[20], 3.0)"
            i = src.index(start)
            indent = src[src.rfind("\n", 0, i)+1:i]
            lines = "\n".join(src[i:].splitlines()[:3])
            body = "if can_apply(" + en + '[0], "feared"):\n' + textwrap.indent(indent + lines, "    ")
            src = source_edit(src, lines, body)
    if "stun" in flags:
        src = source_edit(src, "newly_stunned = en_obj[20] <= 0.0",
                          'if not can_apply(en_obj[0], "stun"):\n            return\n        newly_stunned = en_obj[20] <= 0.0')
    if "cold" in flags:
        src = source_edit(src, "if layers_add >= 2 or en_obj[14] > 0.0:",
                          'if can_apply(en_obj[0], "frozen") and (layers_add >= 2 or en_obj[14] > 0.0):')
    if "hammer" in flags:
        # Model the equipment check, not the other sources of paralysis/debuffs.
        for en in ("en", "en_sk"):
            key = f"{en}[8] = max({en}[8], 1.2)"
            i = src.index(key)
            pad = src[src.rfind("\n", 0, i)+1:i]
            lines = "\n".join(src[i:].splitlines()[:2])
            src = source_edit(src, lines, f'if can_apply({en}[0], "palsy"):\n' + textwrap.indent(pad + lines, "    "))
        key = "en[8] = max(en[8], 2.0)"
        src = source_edit(src, key, 'if can_apply(en[0], "disarmedCombat"): ' + key)
    if "prd" in flags:
        prd = """sira_misses = 0
    def sira_trial():
        nonlocal sira_misses
        sira_misses += 1
        if sim_rng.random() < min(1., 0.00139 * sira_misses):
            sira_misses = 0
            return True
        return False
    """
        src = source_edit(src, "sira_eff_lay = ", prd + "sira_eff_lay = ")
        src = source_edit(src, "sira_fear_window and sim_rng.random() < 0.03:", "sira_fear_window and sira_trial():", 2)
    if "types" in flags:
        src = source_edit(src, "sira_eff_lay = ", "ab_types = Distinct(rng_seed)\n    sira_eff_lay = ")
        for en in ("en_sk", "en"):
            target = f"{en}[28] = max({en}[28], sira_status_dur)"
            src = source_edit(src, target, target + f"; ab_types.apply({en}, t, sira_status_dur)")
        old = next(x.strip() for x in src.splitlines() if "status_cnt = en[27]" in x)
        src = source_edit(src, old, "status_cnt = ab_types.count(en, t)")
        src = source_edit(src, "if status_cnt >= 2:", "if tick_1s and status_cnt >= 2:")
        src = source_edit(src, "sira_tick_true = sira_true_dps * dt", "sira_tick_true = sira_true_dps")
    return src


def use_skills(src, flags):
    if "add" in flags or "brigid" in flags:
        # Preserve simulator magnitudes. Change only composition with prior buffs.
        hook = "panel_a = (op_o[35] + dyn_add_p) * sk_m * dep_atk_m + op_o[62]"
        extra = """if sk_active and u_o.name in ADD_NAMES:
            b = u_o.kaz_base_atk * team_atk_mult * (INFECTION_ATK if op_o[22] == "infection" else 1.0)
            dyn_add_p += b * (sk_m - 1.)
            sk_m = 1.
        """
        if "brigid" in flags:
            # Brigid's simulator multiplier also represents four extra cuts. Keep the
            # residual multiplier separate from the documented +20/35 percent ATK.
            extra += """if sk_active and u_o.name == "水灯心":
            b = u_o.kaz_base_atk * team_atk_mult * (INFECTION_ATK if op_o[22] == "infection" else 1.0)
            bonus = 0.35 if u_o.elite else 0.20
            dyn_add_p += b * bonus
            sk_m /= (1. + bonus)
        """
        src = source_edit(src, hook, extra + hook)
    if "stop" in flags:
        guard = "elif active_enemies and not (u_sp.liberator_mode and op[40] <= 0.0):"
        checks = """if (u_sp.name == "安洁莉娜" and op[40] <= 0.0) or (u_sp.name == "铃兰" and op[40] > 0.0):
                        continue"""
        src = source_edit(src, guard, guard + "\n                    " + checks + "\n                    ")
    if "jes_speed" in flags:
        token = "cur_iv = max(0.15, op[10] / (cur_aspd / 100.0))"
        src = source_edit(src, token, 'cur_iv = max(0.15, (op[10] + (0.6 if op[40] > 0 and u_sp.name == "涤火杰西卡" else 0.)) / (cur_aspd / 100.0))')
    if "share" in flags:
        src = source_edit(src, "if u_cast.victoria_share_dur > 0.0:",
                          "if u_cast.victoria_share_dur > 0.0 and op_cast[66] <= 0.0:")
    if "jes_stun" in flags or "lap_stun" in flags:
        # Retain the original draw, so a rejected stun does not consume a different roll.
        token = "_inflict_stun(en, u_sp.skill_attack_stun_dur, ec_hit, er_hit)"
        cond = 'u_sp.name != "涤火杰西卡"' if "jes_stun" in flags else (
            'u_sp.name != "荒芜拉普兰德" or can_apply(en[0], "feared")')
        src = source_edit(src, token, 'if ' + cond + ': ' + token)
    return src


@lru_cache(None)
def simulator(flags):
    """Clone the checked-in Python function, checking that every edit matches exactly once."""
    src = inspect.getsource(cs.simulate_wave_combat)
    src = use_basic_flags(src, flags)
    src = use_skills(src, flags)
    # Side-channel for the exact kill tick, not the time when the last add despawns.
    # The two main hit paths aggregate several damage components; this is a screen only.
    src = source_edit(src, "max_time: float = 165.0,", "max_time: float = 165.0,\n    _trace=None,")
    src = source_edit(src, "boss_killed += 1",
                      'boss_killed += 1\n            if _trace is not None: _trace["time"] = t')
    for key, dmg in (("en", "final_dmg"), ("en_sk", "sk_total_dmg")):
        line = next(s for s in src.splitlines() if s.strip() == f"{key}[7] -= {dmg}")
        pad = line[:len(line)-len(line.lstrip())]
        src = source_edit(src, line, line + "\n" + pad +
                          f'if _trace is not None and {key}[0].is_boss: _trace["peak"] = max(_trace["peak"], {dmg})')
    names = V_ATTACK if "add" in flags else ()
    if "sweep" in flags:
        names += ("水灯心",)
    namespace = dict(vars(cs), can_apply=can_apply, Distinct=Distinct, ADD_NAMES=names)
    exec(compile(src, "<faction audit>", "exec"), namespace)
    return namespace["simulate_wave_combat"]


IMMUNITY = ("fear", "stun", "cold")
COMMON = dict(identical=(), immune=IMMUNITY, attack_scale=("scale",), finer=("finer",))
VIC = dict(jess_stun=("jes_stun",), add=("add",), jess_delay=("jes_speed",),
           brigid=("brigid",), sweep=("add", "sweep"),
           share=("share",), hammer=("hammer",), add_immune=("add",) + IMMUNITY,
           linked=("add", "jes_speed", "jes_stun", "share", "hammer") + IMMUNITY)
SIR = dict(fear=("fear",), prd=("prd",), types=("types",), stop=("stop",),
           lap_stun=("lap_stun",), stop_immune=("stop",)+IMMUNITY,
           linked=("prd", "types", "stop", "lap_stun") + IMMUNITY)


def replay(flags, args, kw, trace=None):
    if "scale" in flags:
        kw = {**kw, "team_atk_mult": 1.10/1.45}
    if "finer" in flags:
        kw = {**kw, "dt": .25}
    return simulator(flags)(*args, **kw, _trace=trace)


def front_targets(placement, caster, candidates, board):
    """Map the units in front of Suzuran back to board instances, accounting for duplicate names."""
    remain = list(board)
    cells, who = {}, None
    for pos in placement.placed:
        at = next((i for i, ally in enumerate(remain)
                   if ally.spec.name == pos.unit.name and ally.elite == pos.unit.elite), None)
        if at is None:
            continue
        ally = remain.pop(at)
        cells[pos.col, pos.row] = ally
        if ally is caster:
            who = pos
    chosen = []
    if who is not None:
        xy = who.col, who.row
        for _ in range(2 if caster.elite else 1):
            xy = cs.front_cell_of(*xy, who.facing)
            if any(cells.get(xy) is u for u in candidates):
                chosen.append(cells[xy])
    return chosen


@lru_cache(None)
def settlement_probe(mode):
    func = env.StrongholdRLEnv._finalize_round_after_placement
    src = textwrap.dedent(inspect.getsource(func))
    choose = "acq_allies.sort(key=lambda a: (a.elite, a.spec.tier, a.combat_power), reverse=True)"
    front = "front_targets(placement, u, acq_allies, board_snap)"
    if mode == "front":
        src = source_edit(src, choose, "acq_allies = " + front)
    elif mode == "measure":
        for code, var, kills, unit in (("sy", "2", "kills_sy", "伺夜"),
                                       ("al", "2", "kills_al", "荒芜拉普兰德")):
            token = f"add_{code} = min(eff_{code}_cap, {kills} * (4 if pu_c.unit.elite else {var}))"
            pad = " " * (src.index(token) - src.rfind("\n", 0, src.index(token)) - 1)
            test = 'self.round_num < 14 and "叙拉古" in active_map'
            if code == "al":
                test += " and not pu_c.unit.elite"
            probe = (f'if {test}:\n{pad}    '
                     f'self._credits.append([self.round_num, "{unit}", int(pu_c.unit.elite), '
                     f'{kills}, result.unit_direct_kills[pu_idx], add_{code}, '
                     f'min(eff_{code}_cap, result.unit_direct_kills[pu_idx] * (4 if pu_c.unit.elite else 2))])')
            src = source_edit(src, token, token + "\n" + pad + probe)
        pad = " " * (src.index(choose) - src.rfind("\n", 0, src.index(choose)) - 1)
        src = source_edit(src, choose, choose + "\n" + pad +
                          "if acq_allies and self.round_num <= 14:\n" + pad + "    "
                          "self._fox.append([self.round_num-1, labels(acq_allies[:2 if u.elite else 1]), labels(" +
                          front + ")])")
    else:
        raise ValueError(mode)
    # Resolve this at call time so evaluate.py's current combat recorder is preserved.
    def current_combat(*args, **kw):
        return env.simulate_wave_combat(*args, **kw)
    def labels(seq):
        return [x.spec.name + ("*" if x.elite else "") for x in seq]
    scope = dict(vars(env), front_targets=front_targets, simulate_wave_combat=current_combat, labels=labels)
    exec(compile(src, "<front check>", "exec"), scope)
    return scope[func.__name__]


def restrict_suzuran():
    return settlement_probe("front")


def direct_only(placements, result):
    values = list(result.unit_kill_witness)
    for i, p in enumerate(placements):
        if p.unit.name == "伺夜" or (p.unit.name == "荒芜拉普兰德" and not p.unit.elite):
            values[i] = result.unit_direct_kills[i]
    return replace(result, unit_kill_witness=tuple(values))
