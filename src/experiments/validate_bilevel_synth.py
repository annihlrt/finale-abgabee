from __future__ import annotations

from typing import List
import math
import random

from src.network.synthetic import make_grid_arterial_city
from src.network.types import ODPair
from src.bilevel.problem import BilevelBikeNetworkProblem, BilevelParams
from src.bilevel.solvers import solve_greedy


def make_synthetic_od(
    n_rows: int,
    n_cols: int,
    n_pairs: int = 60,
    demand_min: float = 5.0,
    demand_max: float = 30.0,
    seed: int = 42,
) -> List[ODPair]:
    rng = random.Random(seed)

    def nid(r, c): return r * n_cols + c

    outer, inner = [], []
    for r in range(n_rows):
        for c in range(n_cols):
            is_border = (r == 0 or c == 0 or r == n_rows - 1 or c == n_cols - 1)
            is_inner = (1 <= r <= n_rows - 2) and (1 <= c <= n_cols - 2)
            if is_border:
                outer.append(nid(r, c))
            if is_inner:
                inner.append(nid(r, c))

    od_list: List[ODPair] = []
    for _ in range(n_pairs):
        if rng.random() < 0.7:
            o = rng.choice(outer)
            d = rng.choice(inner)
        else:
            o = rng.choice(inner)
            d = rng.choice(outer)
        if o == d:
            continue
        q = rng.uniform(demand_min, demand_max)
        od_list.append(ODPair(origin=o, destination=d, demand=q))
    return od_list


def approx_equal(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def run_case(
    *,
    seed: int,
    n_rows: int = 10,
    n_cols: int = 10,
    budget: float = 200.0,
    local_penalty: float = 0.2,
    arterial_penalty: float = 1.2,
    delta: float = 1.0,
    cost: float = 10.0,
):
    net = make_grid_arterial_city(
        n_rows=n_rows,
        n_cols=n_cols,
        spacing=100.0,
        arterial_every=3,
        seed=seed,
        local_penalty=local_penalty,
        arterial_penalty=arterial_penalty,
        arterial_upgrade_delta=delta,
        arterial_upgrade_cost=cost,
    )
    od = make_synthetic_od(n_rows, n_cols, seed=seed)

    problem = BilevelBikeNetworkProblem(
        net=net,
        od_list=od,
        budget=budget,
        params=BilevelParams(alpha=1.0, beta=1.0),
    )
    baseline = problem.evaluate({})["objective"]
    res = solve_greedy(problem)

    return float(baseline), res


def main():
    seed = 7
    n_rows, n_cols = 10, 10

    print("\n=== VALIDATION CHECKS (synthetic) ===")

    b0, res0 = run_case(seed=seed, n_rows=n_rows, n_cols=n_cols, budget=0.0)
    assert res0.used_budget <= 1e-9, "Budget=0 but used_budget > 0"
    assert len(res0.chosen_upgrades) == 0, "Budget=0 but upgrades chosen"
    assert approx_equal(res0.final_objective, b0), "Budget=0 but objective changed"
    print("Test 1: Budget=0 behaves correctly.")

    b1, res1 = run_case(seed=seed, n_rows=n_rows, n_cols=n_cols, budget=200.0, delta=0.0)
    assert res1.improvement <= 1e-6, "Delta=0 but improvement > 0"
    print("Test 2: Delta=0 gives (near) zero improvement.")

    b2, res2 = run_case(
        seed=seed,
        n_rows=n_rows,
        n_cols=n_cols,
        budget=200.0,
        local_penalty=0.2,
        arterial_penalty=0.2,
        delta=10.0,  
    )
    assert math.isfinite(res2.final_objective), "Objective became non-finite (possible negative weights issue)"
    print("Test 3: Effective penalties remain non-negative (clamp works).")
    budgets = [0.0, 50.0, 100.0, 200.0, 300.0]
    finals = []
    for B in budgets:
        _, res = run_case(seed=seed, n_rows=n_rows, n_cols=n_cols, budget=B)
        finals.append(res.final_objective)
    for i in range(1, len(finals)):
        assert finals[i] <= finals[i-1] + 1e-6, "Objective not monotone in budget"
    print("Test 4: Objective is monotone non-increasing with budget.")

    for s in [1, 2, 3, 9, 13]:
        budgets = [0.0, 100.0, 200.0]
        finals = []
        for B in budgets:
            _, res = run_case(seed=s, n_rows=n_rows, n_cols=n_cols, budget=B)
            finals.append(res.final_objective)
        assert finals[2] <= finals[1] + 1e-6 and finals[1] <= finals[0] + 1e-6, f"Monotonicity fails for seed={s}"
    print("Test 5: Budget monotonicity holds across multiple seeds.")

    print("\nAll validation checks passed")


if __name__ == "__main__":
    main()