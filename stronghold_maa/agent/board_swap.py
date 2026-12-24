"""
棋盘干员换位与让格调度纯算法模块（无 UI、无设备依赖）。

参考 AlphaArk 的中转空格破环思路，统一所有执行路径的换位策略：
1. 若待移动干员的目标格当前为空（或允许原地转向），优先直接移入目标格；
   优先顺序为：已让格中转的干员 > 当前挡住其他待移动干员目标格的干员 > 键序升序。
2. 若形成占格冲突或换位环（A 想去 B 的位置），先挑选挡住目标格的待移动干员 B，
   将 B 挪到最近的合法空位（主池排除所有待用目标格与视觉遮挡格；兜底池仅排除占格与遮挡格），
   腾空 B 原格后再让 A 进位，最后再把 B 挪入目标格。
3. 若挡位干员不在待移动集合中且未被锁定（召唤物/固定单位受 pinned_units 与 occupied_extra 保护），
   在预算允许时先将其让到合法空位。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Collection, Mapping


Cell = tuple[int, int]


@dataclass(frozen=True)
class BoardRepositionStep:
    """单步棋盘换位指令。"""

    unit_key: Any
    src_cell: Cell
    dest_cell: Cell
    dest_dir: str
    is_final: bool
    is_buffer: bool
    unblocked_for: Any = None


def _sort_key_safe(item: Any) -> tuple[str, str]:
    """兼容整数/元组/字符串混用键的稳定排序键。"""
    return (type(item).__name__, repr(item))


def select_next_board_reposition_move(
    pos: Mapping[Any, Cell],
    targets: Mapping[Any, tuple[Cell, str]],
    pending: Collection[Any],
    buffered: Collection[Any],
    occupied_extra: Collection[Cell],
    legal_tiles: Collection[Cell],
    can_stand_fn: Callable[[Any, Cell], bool],
    *,
    cur_dirs: Mapping[Any, str] | None = None,
    pinned_units: Collection[Any] | None = None,
    visual_blocks: Collection[Cell] | None = None,
    allow_in_place_turn: bool = True,
    remaining_budget: int | None = None,
) -> BoardRepositionStep | None:
    """
    计算下一步最优换位/让格动作。

    参数：
      - pos: 当前棋盘干员位置映射 `{unit_key: (col, row)}`
      - targets: 目标映射 `{unit_key: ((col, row), facing)}`
      - pending: 尚未到达目标（或朝向未就绪）的干员键集合
      - buffered: 已暂存到临时让格位、等待目标腾空的干员键集合
      - occupied_extra: 不可挪动的额外占格（召唤物、障碍物、未识别占格等）
      - legal_tiles: 地图允许部署的合法格集合
      - can_stand_fn: 地形/职业站位合法性校验 `(unit_key, cell) -> bool`
      - cur_dirs: 可选的当前朝向映射 `{unit_key: facing}`，让格时优先保持原朝向
      - pinned_units: 不可被主动让格挪走的固定干员键集合
      - visual_blocks: 当前视觉遮挡格集合（不作为中转空位）
      - allow_in_place_turn: 是否允许 `target_cell == pos[u]` 直接原地转向
      - remaining_budget: 剩余允许步数上限（`None` 表示不限）
    """
    if remaining_budget is not None and remaining_budget <= 0:
        return None

    pending_set = {u for u in pending if u in pos and u in targets}
    if not pending_set:
        return None

    buffered_set = set(buffered)
    cur_dir_map = cur_dirs or {}
    pinned_set = set(pinned_units or ())
    vblocks = {tuple(c) for c in (visual_blocks or ())}
    legal_set = {tuple(c) for c in legal_tiles}
    pos_map: dict[Any, Cell] = {u: tuple(c) for u, c in pos.items()}
    target_map: dict[Any, tuple[Cell, str]] = {
        u: (tuple(cell), str(facing))
        for u, (cell, facing) in targets.items()
    }
    occupied: set[Cell] = set(pos_map.values()) | {tuple(c) for c in occupied_extra}
    cell_to_unit: dict[Cell, Any] = {cell: u for u, cell in pos_map.items()}

    def _is_target_valid(unit_key: Any) -> bool:
        t_cell = target_map[unit_key][0]
        if legal_set and t_cell not in legal_set:
            return False
        return bool(can_stand_fn(unit_key, t_cell))

    actionable_pending = {u for u in pending_set if _is_target_valid(u)}
    if not actionable_pending:
        return None

    destinations: set[Cell] = {target_map[u][0] for u in actionable_pending}
    sorted_pending = sorted(actionable_pending, key=_sort_key_safe)

    buffer_cache: dict[Any, Cell | None] = {}

    def _pick_buffer_cell(unit_key: Any) -> Cell | None:
        if unit_key in buffer_cache:
            return buffer_cache[unit_key]
        sc, sr = pos_map[unit_key]
        primary_pool = legal_set - occupied - destinations - vblocks
        fallback_pool = legal_set - occupied - vblocks
        chosen: Cell | None = None
        for pool in (primary_pool, fallback_pool):
            candidates = sorted(
                pool,
                key=lambda cell: (abs(cell[0] - sc) + abs(cell[1] - sr), cell[0], cell[1]),
            )
            for cell in candidates:
                if can_stand_fn(unit_key, cell):
                    chosen = cell
                    break
            if chosen is not None:
                break
        buffer_cache[unit_key] = chosen
        return chosen

    def _can_direct_move(unit_key: Any) -> bool:
        src = pos_map[unit_key]
        t_cell = target_map[unit_key][0]
        if t_cell == src:
            return allow_in_place_turn
        return t_cell not in occupied

    def _trace_dependency(start_u: Any) -> tuple[str, list[Any], Any]:
        """
        沿 `u -> 占据 u 目标格的干员` 追踪实际依赖链：
          - ("direct", path, None): 链尾可直接入位/原地转向
          - ("cycle", lead, cycle_nodes): 命中长度 >= 1 的待移动干员闭环（含禁止原地转向的 1-环）
          - ("non_pending", path, blocker): 链尾被非待移动干员挡住
          - ("blocked", path, None): 链尾被召唤物/障碍物或目标无效的待移动干员永久阻断
        """
        path: list[Any] = []
        index_of: dict[Any, int] = {}
        cur = start_u
        while True:
            if cur in index_of:
                idx = index_of[cur]
                return ("cycle", path[:idx], path[idx:])
            index_of[cur] = len(path)
            path.append(cur)

            if _can_direct_move(cur):
                return ("direct", path, None)

            src = pos_map[cur]
            t_cell = target_map[cur][0]
            if t_cell == src:
                return ("cycle", path[:-1], [cur])

            blocker = cell_to_unit.get(t_cell)
            if blocker is None:
                return ("blocked", path, None)
            if blocker in actionable_pending:
                cur = blocker
                continue
            if blocker in pending_set:
                return ("blocked", path, None)
            return ("non_pending", path, blocker)

    traces: dict[Any, tuple[str, list[Any], Any]] = {
        u: _trace_dependency(u) for u in sorted_pending
    }

    # 为已在临时中转格等待收尾的干员计算最小收尾步数与阻塞解除项，防止其他动作抢占其收尾预算
    closable_buffered: list[tuple[int, tuple[str, str], set[Any], Any]] = []
    for b in sorted_pending:
        if b not in buffered_set:
            continue
        kind, path_or_lead, term = traces[b]
        if kind == "direct":
            nodes = set(path_or_lead)
            closable_buffered.append((len(nodes), _sort_key_safe(b), nodes, None))
        elif kind == "non_pending":
            nb = term
            if nb not in pinned_set and nb not in buffered_set and _pick_buffer_cell(nb) is not None:
                nodes = set(path_or_lead)
                closable_buffered.append((len(nodes) + 1, _sort_key_safe(b), nodes, ("yield", nb)))
        elif kind == "cycle" and not path_or_lead:
            cycle_nodes = term
            if len(cycle_nodes) >= 2 and any(
                m not in pinned_set and m not in buffered_set and _pick_buffer_cell(m) is not None
                for m in cycle_nodes
            ):
                nodes = set(cycle_nodes)
                closable_buffered.append(
                    (len(nodes) + 1, _sort_key_safe(b), nodes, ("cycle", frozenset(cycle_nodes)))
                )

    reserved_nodes: set[Any] = set()
    reserved_unblocks: set[Any] = set()
    for _cost, _sk, nodes, unblock_key in sorted(closable_buffered, key=lambda item: (item[0], item[1])):
        cand_nodes = reserved_nodes | nodes
        cand_unblocks = reserved_unblocks | ({unblock_key} if unblock_key is not None else set())
        cand_total = len(cand_nodes) + len(cand_unblocks)
        if remaining_budget is None or cand_total <= remaining_budget:
            reserved_nodes = cand_nodes
            reserved_unblocks = cand_unblocks
    reserved_buffered_budget = len(reserved_nodes) + len(reserved_unblocks)

    # 优先级 1：直达空目标格或允许的原地转向
    direct_candidates: list[tuple[tuple[int, int, int, tuple[str, str]], Any, Cell, Cell, str]] = []
    for u in sorted_pending:
        if not _can_direct_move(u):
            continue
        helps_buffered = u in reserved_nodes
        if (
            not helps_buffered
            and remaining_budget is not None
            and remaining_budget - 1 < reserved_buffered_budget
        ):
            continue
        src = pos_map[u]
        t_cell, t_dir = target_map[u]
        is_buffered_rank = 0 if u in buffered_set else 1
        helps_buffered_rank = 0 if helps_buffered else 1
        blocks_other_rank = (
            0
            if (src in destinations and any(target_map[o][0] == src for o in actionable_pending if o != u))
            else 1
        )
        direct_candidates.append(
            (
                (is_buffered_rank, helps_buffered_rank, blocks_other_rank, _sort_key_safe(u)),
                u,
                src,
                t_cell,
                t_dir,
            )
        )

    if direct_candidates:
        direct_candidates.sort(key=lambda item: item[0])
        _, u, src, t_cell, t_dir = direct_candidates[0]
        return BoardRepositionStep(
            unit_key=u,
            src_cell=src,
            dest_cell=t_cell,
            dest_dir=t_dir,
            is_final=True,
            is_buffer=False,
            unblocked_for=None,
        )

    def _find_cycle_break_step(*, only_reserved: bool) -> BoardRepositionStep | None:
        for u in sorted_pending:
            kind, lead, cycle_nodes = traces[u]
            if kind != "cycle" or lead or len(cycle_nodes) < 2:
                continue
            t_cell = target_map[u][0]
            blocker = cell_to_unit.get(t_cell)
            if blocker is None or blocker == u:
                continue
            if blocker not in actionable_pending or blocker in buffered_set or blocker in pinned_set:
                continue
            cycle_key = ("cycle", frozenset(cycle_nodes))
            is_reserved = cycle_key in reserved_unblocks
            if only_reserved and not is_reserved:
                continue
            need_steps = reserved_buffered_budget if is_reserved else (len(cycle_nodes) + 1 + reserved_buffered_budget)
            if remaining_budget is not None and remaining_budget < need_steps:
                continue
            buf_cell = _pick_buffer_cell(blocker)
            if buf_cell is not None:
                keep_dir = str(cur_dir_map.get(blocker) or target_map[blocker][1])
                return BoardRepositionStep(
                    unit_key=blocker,
                    src_cell=pos_map[blocker],
                    dest_cell=buf_cell,
                    dest_dir=keep_dir,
                    is_final=False,
                    is_buffer=True,
                    unblocked_for=u,
                )
        return None

    def _find_in_place_detour_step() -> BoardRepositionStep | None:
        if allow_in_place_turn:
            return None
        need_steps = 2 + reserved_buffered_budget
        if remaining_budget is not None and remaining_budget < need_steps:
            return None
        for cand in sorted_pending:
            if cand in buffered_set or cand in pinned_set:
                continue
            cand_src = pos_map[cand]
            if target_map[cand][0] != cand_src:
                continue
            buf_cell = _pick_buffer_cell(cand)
            if buf_cell is not None:
                keep_dir = str(cur_dir_map.get(cand) or target_map[cand][1])
                return BoardRepositionStep(
                    unit_key=cand,
                    src_cell=cand_src,
                    dest_cell=buf_cell,
                    dest_dir=keep_dir,
                    is_final=False,
                    is_buffer=True,
                    unblocked_for=None,
                )
        return None

    def _find_non_pending_yield_step(*, only_reserved: bool) -> BoardRepositionStep | None:
        for u in sorted_pending:
            t_cell = target_map[u][0]
            blocker = cell_to_unit.get(t_cell)
            if blocker is None or blocker == u:
                continue
            if blocker in pending_set or blocker in pinned_set or blocker in buffered_set:
                continue
            yield_key = ("yield", blocker)
            is_reserved = yield_key in reserved_unblocks
            if only_reserved and not (is_reserved and u in reserved_nodes):
                continue
            need_steps = reserved_buffered_budget if is_reserved else (2 + reserved_buffered_budget)
            if remaining_budget is not None and remaining_budget < need_steps:
                continue
            buf_cell = _pick_buffer_cell(blocker)
            if buf_cell is not None:
                keep_dir = str(cur_dir_map.get(blocker) or "right")
                return BoardRepositionStep(
                    unit_key=blocker,
                    src_cell=pos_map[blocker],
                    dest_cell=buf_cell,
                    dest_dir=keep_dir,
                    is_final=True,
                    is_buffer=True,
                    unblocked_for=u,
                )
        return None

    # 若已有中转干员等待收尾，优先解除其依赖链上的阻塞，避免在收尾前开新环抢占中转格或预算
    if reserved_unblocks:
        step = _find_cycle_break_step(only_reserved=True)
        if step is not None:
            return step
        step = _find_non_pending_yield_step(only_reserved=True)
        if step is not None:
            return step

    # 优先级 2：破环——按闭环实际长度 L 计算所需 L+1 步（禁止原地转向的 1-环按 2 步计算）
    step = _find_cycle_break_step(only_reserved=False)
    if step is not None:
        return step
    step = _find_in_place_detour_step()
    if step is not None:
        return step

    # 优先级 3：将挡住有效目标格的非待移动且未锁定干员移到空位（至少需要 2 步：让格 + 入位）
    step = _find_non_pending_yield_step(only_reserved=False)
    if step is not None:
        return step

    return None
