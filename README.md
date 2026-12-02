# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/wandy90/nonogram-solver/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/wandy90/nonogram-solver/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

An exact nonogram (paint-by-numbers) solver, entered in the [make.fun Nonogram Solver bounty](https://make.fun/c/nonogram-solver-01-run-20261202).

## How it works

`main.ts` (Node 22, no dependencies, no network) reads every `puzzle.txt`
under `/input/<id>/` and writes `/output/<id>/solution.txt` for each one:

1. **Exact line solving** — a forward/backward dynamic program over each
   row and column computes the cells every valid placement of the clue
   agrees on, iterated to a fixpoint over the whole grid.
2. **Probing** — every unknown cell is tried both ways; a value that
   contradicts is ruled out, and cells both trials agree on are fixed.
   Probing also ranks cells by how much each trial fixes, which picks the
   branch cell.
3. **Depth-first search** — branches on the most constrained unfinished
   line (fewest unknown cells, ties broken by fewest remaining placements
   counted by DP), trying the higher-impact value first.

All budgets are counted in deterministic work units (line solves, search
nodes), never wall time, so two runs produce byte-identical output. Every
instance is always answered in the required format: if search exhausts its
budget, the fallback is a correctly-formatted all-empty grid.

## Practice results

On the kit's practice set: **600,000 / 1,000,000 in ~16 s** — all six
puzzles up to 49×40 solved, the four 60–70 puzzles answered with the
fallback grid (random dense grids at that size barely constrain line
solving, and probing derives almost nothing there). The house baseline
(line-guess 1.0.0) scores 200,000 on the same set.

Local check (no docker needed):

```sh
node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process
```

## License

MIT — see [LICENSE](LICENSE).
