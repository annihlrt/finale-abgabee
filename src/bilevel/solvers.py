from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time

from src.network.types import SegmentKey
from src.bilevel.problem import BilevelBikeNetworkProblem
from src.lower_level.assignment import FastSolver, HAS_SCIPY

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


@dataclass
class SolverResult:
    z: Dict[SegmentKey, int]
    baseline_objective: float
    final_objective: float
    improvement: float
    used_budget: float
    budget: float
    chosen_upgrades: List[SegmentKey]
    history: List[dict]  # iteration logs
    runtime_sec: float


def solve_greedy(problem: BilevelBikeNetworkProblem, verbose: bool = False) -> SolverResult:
    t0 = time.time()

    z: Dict[SegmentKey, int] = {}

    fast = None
    if HAS_SCIPY:
        try:
            fast = FastSolver(
                problem.net, z={},
                alpha=problem.params.alpha, beta=problem.params.beta,
            )
        except Exception:
            fast = None

    if fast is not None:
        baseline_obj = fast.evaluate_objective(problem.od_list)
    else:
        baseline_obj = float(problem.evaluate({})["objective"])

    current_obj = baseline_obj
    used = 0.0

    history: List[dict] = [{
        "iter": 0,
        "objective": current_obj,
        "used_budget": used,
        "action": "start",
    }]

    chosen: List[SegmentKey] = []

    it = 0
    while True:
        it += 1
        best = None  

        candidates_to_check = [
            seg for seg in problem.candidates
            if z.get(seg, 0) == 0 and problem.segment_cost(seg) + used <= problem.budget
        ]

        if not candidates_to_check:
            break

        if verbose and it == 1:
            print(f"    Greedy: evaluating {len(candidates_to_check)} candidates per iteration...")

        iterator = (
            tqdm(candidates_to_check, desc=f"Greedy iter {it}", leave=False)
            if HAS_TQDM else candidates_to_check
        )

        for seg in iterator:
            c = problem.segment_cost(seg)
            if used + c > problem.budget:
                continue

            if fast is not None:
                obj_try = fast.evaluate_objective(problem.od_list, segs_on=[seg])
            else:
                z_try = dict(z)
                z_try[seg] = 1
                obj_try = float(problem.evaluate(z_try)["objective"])

            improvement = current_obj - obj_try
            if improvement <= 1e-9:
                continue

            score = improvement / c
            if best is None or score > best[0]:
                best = (score, obj_try, seg, c, improvement)

        if best is None:
            break

        _, obj_new, seg_best, c_best, improvement = best
        z[seg_best] = 1
        used += c_best
        current_obj = obj_new
        chosen.append(seg_best)

        if fast is not None:
            fast.commit_upgrade(seg_best)

        history.append({
            "iter": it,
            "objective": current_obj,
            "used_budget": used,
            "action": "add",
            "segment": tuple(sorted(list(seg_best))),
            "delta_obj": improvement,
        })

    t1 = time.time()
    return SolverResult(
        z=z,
        baseline_objective=baseline_obj,
        final_objective=current_obj,
        improvement=baseline_obj - current_obj,
        used_budget=used,
        budget=problem.budget,
        chosen_upgrades=chosen,
        history=history,
        runtime_sec=t1 - t0,
    )


def solve_local_search_1opt(
    problem: BilevelBikeNetworkProblem,
    start_z: Optional[Dict[SegmentKey, int]] = None,
    max_iters: int = 200,
    verbose: bool = False,
    max_swap_pairs: int = 500,
) -> SolverResult:
    t0 = time.time()

    z: Dict[SegmentKey, int] = dict(start_z) if start_z else {}

    # Build FastSolver 
    fast = None
    if HAS_SCIPY:
        try:
            fast = FastSolver(
                problem.net, z=z,
                alpha=problem.params.alpha, beta=problem.params.beta,
            )
        except Exception:
            fast = None

    if fast is not None:
        baseline_obj = fast.evaluate_objective(problem.od_list)
        current_obj = fast.evaluate_objective(problem.od_list)  
    else:
        baseline_obj = float(problem.evaluate({})["objective"])
        current_obj = float(problem.evaluate(z)["objective"])

    used = problem.budget_used(z)

    history: List[dict] = [{
        "iter": 0,
        "objective": current_obj,
        "used_budget": used,
        "action": "start",
    }]

    def chosen_list(z_: Dict[SegmentKey, int]) -> List[SegmentKey]:
        return [seg for seg, val in z_.items() if int(val) == 1]

    def eval_obj(segs_on=None, segs_off=None) -> float:
        """Evaluate objective for the proposed move using FastSolver or fallback."""
        if fast is not None:
            return fast.evaluate_objective(problem.od_list, segs_on=segs_on, segs_off=segs_off)
        z_try = dict(z)
        for s in (segs_on or []):
            z_try[s] = 1
        for s in (segs_off or []):
            z_try.pop(s, None)
        return float(problem.evaluate(z_try)["objective"])

    it = 0
    improved = True
    while improved and it < max_iters:
        it += 1
        improved = False
        best_move = None  

        for seg in problem.candidates:
            if z.get(seg, 0) == 1:
                continue
            c = problem.segment_cost(seg)
            if used + c > problem.budget:
                continue

            obj_try = eval_obj(segs_on=[seg])
            if obj_try + 1e-9 < current_obj:
                delta = current_obj - obj_try
                used_new = used + c
                if best_move is None or obj_try < best_move[0]:
                    best_move = (obj_try, "add", seg, used_new, delta)

       
        for seg, val in list(z.items()):
            if int(val) != 1:
                continue
            obj_try = eval_obj(segs_off=[seg])
            if obj_try + 1e-9 < current_obj:
                delta = current_obj - obj_try
                used_new = used - problem.segment_cost(seg)
                if best_move is None or obj_try < best_move[0]:
                    best_move = (obj_try, "remove", seg, used_new, delta)

        
        selected_segs = [seg for seg, val in z.items() if int(val) == 1]
        unselected_candidates = [seg for seg in problem.candidates if z.get(seg, 0) != 1]
        pairs_checked = 0
        for seg_out in selected_segs:
            cost_out = problem.segment_cost(seg_out)
            budget_after_remove = used - cost_out
            for seg_in in unselected_candidates:
                cost_in = problem.segment_cost(seg_in)
                if budget_after_remove + cost_in > problem.budget + 1e-9:
                    continue
                obj_try = eval_obj(segs_on=[seg_in], segs_off=[seg_out])
                if obj_try + 1e-9 < current_obj:
                    delta = current_obj - obj_try
                    used_new = budget_after_remove + cost_in
                    if best_move is None or obj_try < best_move[0]:
                        best_move = (obj_try, "swap", (seg_out, seg_in), used_new, delta)
                pairs_checked += 1
                if pairs_checked >= max_swap_pairs:
                    break
            if pairs_checked >= max_swap_pairs:
                break

        if best_move is not None:
            obj_new, move_type, seg_best, used_new, delta = best_move
            if move_type == "add":
                z[seg_best] = 1
                if fast is not None:
                    fast.commit_upgrade(seg_best)
            elif move_type == "remove":
                z.pop(seg_best, None)
                if fast is not None:
                    fast.commit_downgrade(seg_best)
            else:  # swap
                seg_out, seg_in = seg_best
                z.pop(seg_out, None)
                z[seg_in] = 1
                if fast is not None:
                    fast.commit_downgrade(seg_out)
                    fast.commit_upgrade(seg_in)

            current_obj = obj_new
            used = used_new
            improved = True

            history.append({
                "iter": it,
                "objective": current_obj,
                "used_budget": used,
                "action": move_type,
                "segment": tuple(sorted(list(seg_best))) if move_type != "swap"
                           else (tuple(sorted(list(seg_best[0]))), tuple(sorted(list(seg_best[1])))),
                "delta_obj": delta,
            })

    t1 = time.time()
    chosen = chosen_list(z)

    return SolverResult(
        z=z,
        baseline_objective=baseline_obj,
        final_objective=current_obj,
        improvement=baseline_obj - current_obj,
        used_budget=used,
        budget=problem.budget,
        chosen_upgrades=chosen,
        history=history,
        runtime_sec=t1 - t0,
    )
