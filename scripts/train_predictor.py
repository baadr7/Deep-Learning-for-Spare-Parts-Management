"""Entraîne et compare les modèles de prédiction de pannes (§ 5.2, protocole).

Exemple : uv run python scripts/train_predictor.py --models lightgbm gru tcn lstm --epochs 15

Le jeu de données est simulé une fois (graines 1 à 5 : apprentissage 1 à 3, validation 4,
test 5) puis mis en cache dans data/processed. Les métriques vont dans reports/metrics.

Chaque modèle est entraîné sur plusieurs graines (``--seeds``) : les métriques publiées en
sont la moyenne, et la dispersion d'un entraînement à l'autre est conservée à part
(``dispersion``), ce qui remplace l'exécution unique par une moyenne accompagnée de son écart.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from spareparts import tracking
from spareparts.config import ROOT
from spareparts.predict.dataset import PredictionData, simulate_dataset
from spareparts.predict.training import (
    evaluate_network,
    split_by_group,
    train_lightgbm,
    train_network,
)


def merge_metrics(metrics_list: list[dict]) -> dict:
    """Moyenne des métriques d'une même famille sur plusieurs graines.

    Les scalaires à virgule (rappel, F1, PR-AUC, Brier, ECE, seuil) et les structures
    imbriquées le sont récursivement ; les effectifs, les courbes de calibration et les
    libellés sont repris de la première graine, faute de sens à en faire une moyenne.
    """
    first = metrics_list[0]
    out: dict = {}
    for key, value in first.items():
        if isinstance(value, dict):
            out[key] = merge_metrics([m[key] for m in metrics_list])
        elif isinstance(value, float):
            out[key] = float(np.mean([m[key] for m in metrics_list]))
        else:
            out[key] = value
    return out


def dispersion(metrics_list: list[dict], keys: tuple[str, ...]) -> dict:
    """Écart-type d'un entraînement à l'autre des indicateurs publiés.

    Vide lorsqu'une seule graine a été jouée : la variabilité n'est alors pas mesurable.
    """
    if len(metrics_list) < 2:
        return {}
    out: dict = {}
    for key in keys:
        path = key.split(".")
        values = []
        for metrics in metrics_list:
            value = metrics
            for step in path:
                value = value[step]
            values.append(float(value))
        node = out
        for step in path[:-1]:
            node = node.setdefault(step, {})
        node[path[-1]] = float(np.std(values, ddof=1))
    return out


DISPERSION_KEYS = ("rappel", "f1", "pr_auc", "a_7_jours.f1", "a_7_jours.pr_auc")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="s1_nominal")
    parser.add_argument("--models", nargs="+", default=["lightgbm", "gru", "tcn", "lstm"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="graines d'entraînement ; les métriques publiées en sont la moyenne",
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--source",
        choices=["simulation", "azure"],
        default="simulation",
        help="azure : données réelles, découpage temporel (janvier-août, septembre-octobre, "
        "novembre-décembre)",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="évalue les réseaux déjà entraînés sans les réentraîner (LightGBM est réentraîné)",
    )
    args = parser.parse_args()

    if args.source == "azure":
        args.scenario = "azure"
        # Versionné pour ne pas réutiliser silencieusement un cache normalisé sur le test.
        cache = ROOT / "data" / "processed" / "predict_azure_trainnorm_20150901.npz"
    else:
        cache = ROOT / "data" / "processed" / f"predict_{args.scenario}_{args.days}j.npz"
    if cache.exists() and not args.rebuild:
        data = PredictionData.load(cache)
    else:
        start = time.perf_counter()
        if args.source == "azure":
            from spareparts.predict.azure_dataset import build_azure_dataset

            data = build_azure_dataset()
        else:
            data = simulate_dataset(args.scenario, seeds=(1, 2, 3, 4, 5), days=args.days)
        cache.parent.mkdir(parents=True, exist_ok=True)
        data.save(cache)
        print(f"{len(data)} exemples construits en {time.perf_counter() - start:.0f} s")

    if args.source == "azure":
        # Découpage temporel : la variable « group » contient le mois.
        train, val, test = split_by_group(data, val_groups=[9, 10], test_groups=[11, 12])
    else:
        train, val, test = split_by_group(data, val_groups=[4], test_groups=[5])
    print(f"apprentissage {len(train)}, validation {len(val)}, test {len(test)}")

    # Une évaluation ne relit que le dernier jeu de poids écrit : elle se fait donc sur une graine.
    seeds = args.seeds[:1] if args.evaluate_only else args.seeds

    results = {}
    with tracking.tracked(
        "prediction",
        {
            "scenario": args.scenario,
            "source": args.source,
            "days": args.days,
            "epochs": args.epochs,
            "models": args.models,
            "seeds": seeds,
        },
    ):
        for name in args.models:
            start = time.perf_counter()
            out = ROOT / "models" / "predict"
            runs = []
            for seed in seeds:
                if name == "lightgbm":
                    metrics = train_lightgbm(train, val, test, seed=seed)
                elif args.evaluate_only:
                    import torch

                    from spareparts.predict.dataset import HORIZON
                    from spareparts.predict.models import ARCHITECTURES

                    model = ARCHITECTURES[name](
                        5, train.static.shape[1], train.event_bin.shape[1], HORIZON
                    )
                    model.load_state_dict(torch.load(out / f"{name}_{args.scenario}.pt"))
                    metrics = evaluate_network(model, val, test)
                else:
                    import torch

                    model, metrics = train_network(
                        name, train, val, test, epochs=args.epochs, seed=seed
                    )
                    out.mkdir(parents=True, exist_ok=True)
                    weights = out / f"{name}_{args.scenario}.pt"
                    torch.save(model.state_dict(), weights)
                    tracking.register(f"predict_{name}", weights)
                runs.append(metrics)
                print(
                    f"{name:9s} graine {seed} : 24 h PR-AUC {metrics['pr_auc']:.3f}  "
                    f"F1 {metrics['f1']:.3f} | 7 j PR-AUC {metrics['a_7_jours']['pr_auc']:.3f}  "
                    f"F1 {metrics['a_7_jours']['f1']:.3f}",
                    flush=True,
                )
            merged = merge_metrics(runs)
            merged["graines"] = list(seeds)
            merged["dispersion"] = dispersion(runs, DISPERSION_KEYS)
            merged["duree_s"] = round(time.perf_counter() - start, 1)
            results[name] = merged
            week = merged["a_7_jours"]
            spread = merged["dispersion"]
            print(
                f"{name:9s} 24 h : rappel {merged['rappel']:.3f}  F1 {merged['f1']:.3f}  "
                f"PR-AUC {merged['pr_auc']:.3f} | 7 j : rappel {week['rappel']:.3f}  "
                f"F1 {week['f1']:.3f}  PR-AUC {week['pr_auc']:.3f}"
                + (f"  (σ PR-AUC {spread['pr_auc']:.3f})" if spread else "")
            )

        report = ROOT / "reports" / "metrics"
        report.mkdir(parents=True, exist_ok=True)
        path = report / f"prediction_{args.scenario}.json"
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        tracking.log(
            {
                f"{name}_{label}": value
                for name, m in results.items()
                for label, value in (
                    ("pr_auc_24h", m["pr_auc"]),
                    ("f1_24h", m["f1"]),
                    ("brier_24h", m["brier"]),
                    ("ece_24h", m["ece"]),
                    ("pr_auc_7j", m["a_7_jours"]["pr_auc"]),
                    ("f1_7j", m["a_7_jours"]["f1"]),
                    ("brier_7j", m["a_7_jours"]["brier"]),
                    ("ece_7j", m["a_7_jours"]["ece"]),
                )
            }
        )
        tracking.artifact(path)
    print(f"métriques enregistrées dans {path}")


if __name__ == "__main__":
    main()
