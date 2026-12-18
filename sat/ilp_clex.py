#!/usr/bin/env python3
"""
CPLEX ILP solver for the Alien Tiles minimum-click problem (prob027).

    python3 c_color_ILP_CPLEX.py --input-dir prob027/data/benchmark_v1 --xlsx sat/results_benchmark_v1.xlsx
    python3 c_color_ILP_CPLEX.py --input data/4x4_c3_easy.json
    python3 c_color_ILP_CPLEX.py --input data/4x4_c3_easy.json --sym --timeout 600
"""

from __future__ import annotations

import math
import os
import sys
import time
from functools import partial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sat"))

from docplex.mp.model import Model
from docplex.util.status import JobSolveStatus

import common

HEADERS = [
    "Instance", "N", "c", "Variables", "Constraints",
    "Runtime (s)", "Timeout (s)", "Total Clicks",
    "Optimal Clicks", "Status", "Machine",
]


def target_symmetry_classes(target: list[list[int]]):
    """Return (row_classes, col_classes, transpose_ok) = the automorphism group of T.

    Permuting the rows of X by pi and the columns by tau gives
        sigma'[r][k] = sigma[pi(r)][tau(k)],
    so it maps a solution for target T to a solution for target T o (pi, tau).
    That is a symmetry of the *problem family*, not of a concrete instance:
    with T fixed, (pi, tau) is a symmetry only if it *stabilises T*.

    Hence rows may only be permuted among identical target rows, columns among
    identical target columns, and the transpose X -> X^T is available only when
    T == T^T.  Ordering rows and columns simultaneously is sound because
    permuting rows leaves every column sum unchanged and vice versa.

    Only classes with >= 2 members are returned; singletons constrain nothing.
    """
    N = len(target)

    def groups(keys):
        out = {}
        for idx, key in enumerate(keys):
            out.setdefault(key, []).append(idx)
        return [g for g in out.values() if len(g) > 1]

    row_classes = groups([tuple(target[i]) for i in range(N)])
    col_classes = groups([tuple(target[i][j] for i in range(N)) for j in range(N)])
    transpose_ok = all(target[i][j] == target[j][i]
                       for i in range(N) for j in range(i))
    return row_classes, col_classes, transpose_ok


class AlienTilesILP:
    def __init__(self, N: int, c: int, target: list[list[int]]) -> None:
        self.N = N
        self.c = c
        self.target = target
        self.x_ij = [[None] * N for _ in range(N)]
        self.q_rk = [[None] * N for _ in range(N)]
        self.mdl = Model(name="AlienTilesILP")

    def _encode_variables(self) -> None:
        upper_bound = math.floor((2 * self.N - 1) * (self.c - 1) / self.c)
        for i in range(self.N):
            for j in range(self.N):
                self.x_ij[i][j] = self.mdl.integer_var(
                    name=f"x_{i}_{j}", lb=0, ub=self.c - 1
                )
        for r in range(self.N):
            for k in range(self.N):
                self.q_rk[r][k] = self.mdl.integer_var(
                    name=f"q_{r}_{k}", lb=0, ub=upper_bound
                )

    def _encode_constraints(self) -> None:
        t = self.target
        for r in range(self.N):
            for k in range(self.N):
                sigma = (self.mdl.sum(self.x_ij[r][j] for j in range(self.N))
                         + self.mdl.sum(self.x_ij[i][k] for i in range(self.N))
                         - self.x_ij[r][k])
                self.mdl.add_constraint(
                    sigma - self.c * self.q_rk[r][k] == t[r][k],
                    ctname=f"mod_eq_{r}_{k}"
                )

    def _encode_symmetry_breaking(self) -> None:
        """Break the instance's genuine symmetry group Aut(T)."""
        N = self.N
        if N < 2:
            return

        row_classes, col_classes, transpose_ok = \
            target_symmetry_classes(self.target)

        for cls in row_classes:
            for a, b in zip(cls, cls[1:]):
                self.mdl.add_constraint(
                    self.mdl.sum(self.x_ij[a][j] for j in range(N))
                    <= self.mdl.sum(self.x_ij[b][j] for j in range(N)),
                    ctname=f"row_sym_{a}_{b}"
                )
        for cls in col_classes:
            for a, b in zip(cls, cls[1:]):
                self.mdl.add_constraint(
                    self.mdl.sum(self.x_ij[i][a] for i in range(N))
                    <= self.mdl.sum(self.x_ij[i][b] for i in range(N)),
                    ctname=f"col_sym_{a}_{b}"
                )
        if transpose_ok:
            self.mdl.add_constraint(self.x_ij[0][1] <= self.x_ij[1][0],
                                    ctname="diag_sym")

    def build(self, symmetry_breaking: bool = False) -> None:
        self._encode_variables()
        self._encode_constraints()
        if symmetry_breaking:
            self._encode_symmetry_breaking()
        self.mdl.minimize(
            self.mdl.sum(self.x_ij[i][j] for i in range(self.N) for j in range(self.N))
        )

    def solve(self, time_limit: float | None = None) -> tuple[str, list[list[int]] | str | None]:
        if time_limit is not None:
            self.mdl.set_time_limit(time_limit)
        solution = self.mdl.solve()
        status = self.mdl.get_solve_status()
        if status == JobSolveStatus.OPTIMAL_SOLUTION and solution is not None:
            X = [[round(self.x_ij[i][j].solution_value)
                  for j in range(self.N)] for i in range(self.N)]
            return "optimal", X
        if status in (JobSolveStatus.INFEASIBLE_SOLUTION,
                      JobSolveStatus.INFEASIBLE_OR_UNBOUNDED_SOLUTION):
            return "infeasible", None
        if status == JobSolveStatus.FEASIBLE_SOLUTION and solution is not None:
            X = [[round(self.x_ij[i][j].solution_value)
                  for j in range(self.N)] for i in range(self.N)]
            return "limit", X
        if self.mdl.solve_details.has_hit_limit():
            return "limit", None
        return "error", self.mdl.solve_details.status


# Module-level and picklable: run_with_timeout runs this in a spawned child.

def solve_optimum(N: int, c: int, target: list[list[int]], witness=None,
                  symmetry_breaking: bool = False,
                  time_limit: float | None = None) -> common.SolveResult:
    """Minimise total clicks using CPLEX ILP."""
    model = AlienTilesILP(N, c, target)
    model.build(symmetry_breaking=symmetry_breaking)
    num_vars = model.mdl.number_of_variables
    num_constrs = model.mdl.number_of_constraints
    common.report({"Variables": num_vars, "Constraints": num_constrs})

    status, payload = model.solve(time_limit=time_limit)
    if status == "infeasible":
        return common.SolveResult(
            X=None,
            optimum=None,
            n_vars=num_vars,
            n_clauses=num_constrs,
            extra={"Constraints": num_constrs},
        )
    if status == "limit":
        if payload is not None:
            common.report({
                "Total Clicks": sum(sum(row) for row in payload),
                "_best_X": payload,
            })
        if time_limit is not None:
            time.sleep(time_limit + 60.0)
        raise RuntimeError("CPLEX ILP stopped without proving optimality")
    if status != "optimal":
        raise RuntimeError(f"CPLEX ILP solve status: {payload}")

    X = payload
    optimum = sum(sum(row) for row in X)
    return common.SolveResult(
        X=X,
        optimum=optimum,
        n_vars=num_vars,
        n_clauses=num_constrs,
        extra={"Constraints": num_constrs},
    )


def main() -> None:
    parser = common.build_parser("Alien Tiles CPLEX ILP solver (prob027)")
    parser.add_argument("--sym", action="store_true",
                        help="Enable symmetry-breaking constraints")
    args = parser.parse_args()

    instances = common.collect_instances(args)
    if not instances:
        parser.print_help()
        sys.exit(1)

    sheet_name = "cplex-ilp-sym" if args.sym else "cplex-ilp"
    timeout = args.timeout if args.timeout and args.timeout > 0 else None
    solver_time_limit = (timeout - min(1.0, timeout * 0.1)) if timeout is not None else None
    solve_fn = partial(solve_optimum, symmetry_breaking=args.sym,
                       time_limit=solver_time_limit)

    if args.upgrade_timeouts:
        names = common.names_to_upgrade(args.xlsx, sheet_name, timeout or 0)
        instances = [i for i in instances if i["name"] in names]
        print(f"Re-running {len(instances)} TIMEOUT instances at "
              f"{timeout}s.", flush=True)

    if args.only_missing:
        names = common.names_missing_fields(
            args.xlsx, sheet_name, ["Variables", "Constraints"])
        instances = [i for i in instances if i["name"] in names]
        print(f"Re-running {len(instances)} instances with missing fields.",
              flush=True)

    if args.only_status:
        wanted = {s.strip().upper() for s in args.only_status.split(",")}
        names = common.names_with_status(args.xlsx, sheet_name, wanted)
        instances = [i for i in instances if i["name"] in names]
        print(f"Re-running {len(instances)} instances with status "
              f"{', '.join(sorted(wanted))}.", flush=True)

    if args.resume:
        done = common.already_done(args.xlsx, sheet_name)
        before = len(instances)
        instances = [i for i in instances if i["name"] not in done]
        print(f"Resuming: {before - len(instances)} already done, "
              f"{len(instances)} to go.", flush=True)

    # Exported per instance so an interrupted sweep keeps what it finished.
    rows = []
    for idx, inst in enumerate(instances, start=1):
        row = common.run_instance(solve_fn, inst, timeout, verbose=not args.quiet)
        rows.append(row)

        if not args.no_excel:
            common.export_to_excel([row], sheet_name=sheet_name,
                                   xlsx_path=args.xlsx, quiet=True,
                                   headers=HEADERS)

        if args.quiet:
            clicks = row.get("Optimal Clicks")
            label = f"opt={clicks}" if clicks is not None else \
                    f"clicks={row.get('Total Clicks', '-')}"
            print(f"[{idx}/{len(instances)}] {inst['name']}: "
                  f"{row.get('Status')} ({label}, "
                  f"{row.get('Runtime (s)')}s)", flush=True)

    solved = sum(1 for r in rows if r.get("Status") == "OK")
    unsat = sum(1 for r in rows if r.get("Status") == "UNSAT")
    timeouts = sum(1 for r in rows if r.get("Status") == "TIMEOUT")
    print(f"Done: {solved} solved+verified, {unsat} UNSAT, "
          f"{timeouts} timeout, {len(rows)} total.")


if __name__ == "__main__":
    # Required: multiprocessing spawns a child that re-imports this module.
    main()
