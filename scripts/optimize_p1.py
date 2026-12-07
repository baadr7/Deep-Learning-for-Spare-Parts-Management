"""Règle la politique P1 et enregistre ses paramètres.

Deux méthodes de recherche sont disponibles, toutes deux évaluées sur les graines de réglage
101-103 (distinctes des graines d'évaluation 9000-9029, pour qu'un réglage ne soit pas juge de
sa propre comparaison) :

- ``random`` : recherche aléatoire, la méthode d'origine ;
- ``coordinate`` : montée de coordonnée à départs multiples. Chaque dimension — seuil de
  réapprovisionnement, niveau de réapprovisionnement, facteur d'intervalle de maintenance d'un
  composant — est balayée sur une grille fine en gardant les autres fixées, et le balayage se
  répète jusqu'à ce qu'aucune coordonnée ne s'améliore. C'est un optimum local, non certifié,
  mais qui domine la recherche aléatoire à budget comparable.

Exemple : uv run python scripts/optimize_p1.py --scenario s1_nominal --method coordinate
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

from spareparts.config import load_scenario
from spareparts.evaluation import optimize_fixed_threshold
from spareparts.policies import TUNED_DIR
from spareparts.policies.classic import FixedThresholdPolicy
from spareparts.sim import FleetSimulation

# Bornes de la recherche sur les seuils, identiques à ``optimize_fixed_threshold``.
PM_MIN, PM_MAX = 0.5, 1.6
PM_STEP = 0.05


def _evaluate(job: tuple) -> float:
    """Coût annuel d'un jeu de paramètres sur une graine."""
    scenario, params, seed = job
    cfg = load_scenario(scenario)
    sim = FleetSimulation(cfg, seed=seed, log_events=False)
    return float(sim.run(FixedThresholdPolicy(name="P1", **params)).kpis["cout_total"])


def _mean_costs(pool: ProcessPoolExecutor, scenario: str, candidates: list[dict],
                seeds: list[int]) -> list[float]:
    """Coût moyen de chaque candidat, tous candidats et graines évalués en parallèle.

    Les couples (candidat, graine) sont soumis ensemble au pool : un balayage de centaines de
    candidats se répartit ainsi sur tous les cœurs au lieu de s'égrener en série.
    """
    jobs = [(scenario, cand, seed) for cand in candidates for seed in seeds]
    values = np.array(list(pool.map(_evaluate, jobs))).reshape(len(candidates), len(seeds))
    return [float(v) for v in values.mean(axis=1)]


def _grids(cfg, current: dict) -> list[tuple[str, int, list]]:
    """Grilles de balayage : pour chaque composant, seuils, niveaux et facteur de maintenance."""
    s0 = [p.s for p in cfg.parts]
    S0 = [p.S for p in cfg.parts]
    K = cfg.n_components
    grids: list[tuple[str, int, list]] = []
    for i in range(K):
        grids.append(("s", i, [int(v) for v in range(0, 3 * s0[i] + 3)]))
        width = max(3, 3 * (S0[i] - s0[i]))
        grids.append(("S", i, [int(v) for v in range(current["s"][i] + 1,
                                                     current["s"][i] + width + 2)]))
    values = np.round(np.arange(PM_MIN, PM_MAX + PM_STEP / 2, PM_STEP), 3)
    for i in range(K):
        grids.append(("pm_factor", i, [float(v) for v in values]))
    return grids


def _with(params: dict, key: str, index: int, value) -> dict:
    """Copie des paramètres dont une seule coordonnée change."""
    out = {k: list(v) for k, v in params.items()}
    out[key][index] = value
    return out


def coordinate_ascent(pool, scenario: str, cfg, start: dict, seeds: list[int],
                      rounds: int) -> tuple[dict, float]:
    """Monte de coordonnée jusqu'à ce qu'aucun balayage n'améliore plus le coût."""
    K = cfg.n_components
    current = {
        "s": [int(v) for v in start["s"]],
        "S": [int(v) for v in start["S"]],
        "pm_factor": [float(v) for v in np.broadcast_to(np.asarray(start["pm_factor"], float),
                                                        (K,))],
    }
    current_cost = _mean_costs(pool, scenario, [current], seeds)[0]
    for _ in range(rounds):
        improved = False
        for key, index, values in _grids(cfg, current):
            candidates = [
                _with(current, key, index, value) for value in values
                if value != current[key][index]
            ]
            costs = _mean_costs(pool, scenario, candidates, seeds)
            best = int(np.argmin(costs))
            if costs[best] < current_cost - 1e-9:
                current, current_cost = candidates[best], costs[best]
                improved = True
        if not improved:
            break
    return current, current_cost


def random_start(cfg, rng: np.random.Generator) -> dict:
    """Un point de départ tiré au hasard dans les mêmes bornes que la recherche aléatoire."""
    s0 = np.array([p.s for p in cfg.parts])
    S0 = np.array([p.S for p in cfg.parts])
    K = cfg.n_components
    s = np.array([rng.integers(0, 3 * a + 3) for a in s0])
    width = np.array([rng.integers(1, max(3, 3 * (b - a)) + 1) for a, b in zip(s0, S0,
                                                                             strict=True)])
    return {
        "s": s.tolist(),
        "S": (s + width).tolist(),
        "pm_factor": np.round(rng.uniform(PM_MIN, PM_MAX, K), 3).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="s1_nominal")
    parser.add_argument("--method", choices=["random", "coordinate"], default="random")
    parser.add_argument("--trials", type=int, default=40, help="essais de la recherche aléatoire")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--starts", type=int, default=4,
                        help="départs de la montée de coordonnée (le premier est le réglage courant)")
    parser.add_argument("--rounds", type=int, default=8,
                        help="balayages au plus par départ")
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    cfg = load_scenario(args.scenario)
    path = TUNED_DIR / f"p1_{args.scenario}.yaml"

    if args.method == "random":
        def progress(i, cost, best):
            print(f"essai {i + 1:3d}/{args.trials}  coût {cost:10.1f}  meilleur {best:10.1f}",
                  flush=True)

        best, best_cost, _ = optimize_fixed_threshold(
            cfg, n_trials=args.trials, seeds=args.seeds, progress=progress
        )
        header = (f"# Paramètres de P1 obtenus par recherche aléatoire ({args.trials} essais).\n"
                  f"# Coût moyen sur les graines {args.seeds} : {best_cost:.1f} UR\n")
    else:
        import os

        rng = np.random.default_rng(args.rng_seed)
        starts = []
        if path.exists():
            starts.append(yaml.safe_load(path.read_text(encoding="utf-8")))
            print(f"départ 1 : réglage courant ({path.name})", flush=True)
        while len(starts) < args.starts:
            starts.append(random_start(cfg, rng))

        best, best_cost = None, float("inf")
        with ProcessPoolExecutor(max_workers=args.workers or os.cpu_count()) as pool:
            for i, start in enumerate(starts):
                params, cost = coordinate_ascent(pool, args.scenario, cfg, start, args.seeds,
                                                 args.rounds)
                print(f"départ {i + 1}/{len(starts)} : coût {cost:10.1f} UR  {params}", flush=True)
                if cost < best_cost:
                    best, best_cost = params, cost
        header = (f"# Paramètres de P1 obtenus par montée de coordonnée "
                  f"({len(starts)} départs, graines {args.seeds}).\n"
                  f"# Coût moyen sur les graines {args.seeds} : {best_cost:.1f} UR\n")

    for key in ("s", "S"):
        best[key] = [int(v) for v in best[key]]
    best["pm_factor"] = [round(float(v), 3) for v in np.atleast_1d(best["pm_factor"])]

    TUNED_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(header)
        yaml.safe_dump(best, fh, allow_unicode=True, sort_keys=False)
    print(f"enregistré dans {path}")


if __name__ == "__main__":
    main()
