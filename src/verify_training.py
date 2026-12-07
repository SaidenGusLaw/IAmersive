import json
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR


def main():
    """Comparer la baseline et le pipeline industrialisé."""

    # Définir les dossiers des deux expériences
    baseline_dir = (
        RESULTS_DIR / "camembert_baseline" / "metrics"
    )

    pipeline_dir = (
        RESULTS_DIR / "camembert_pipeline_v2" / "metrics"
    )

    # Charger les métriques de la baseline
    with open(
        baseline_dir / "experiment_metrics.json",
        encoding="utf-8"
    ) as file:
        baseline_metrics = json.load(file)

    # Définir les métriques à comparer
    metric_names = [
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]

    # Stocker les résultats des comparaisons
    comparisons = []

    # Comparer la validation et le test
    for split in ("validation", "test"):

        # Charger les métriques du pipeline
        with open(
            pipeline_dir / f"{split}_metrics.json",
            encoding="utf-8"
        ) as file:
            pipeline_metrics = json.load(file)

        # Déterminer le préfixe utilisé dans la baseline
        baseline_prefix = (
            "eval" if split == "validation" else "test"
        )

        # Comparer chaque métrique
        for metric in metric_names:

            original = baseline_metrics[split][
                f"{baseline_prefix}_{metric}"
            ]

            current = pipeline_metrics[
                f"{split}_{metric}"
            ]

            comparisons.append({
                "split": split,
                "metric": metric,
                "baseline": original,
                "pipeline": current,
                "difference": abs(original - current),
                "identique": original == current,
                "conforme": np.isclose(
                    original,
                    current,
                    rtol=1e-5,
                    atol=1e-6
                )
            })

    # Construire le rapport de comparaison
    comparison_df = pd.DataFrame(comparisons)

    # Afficher les résultats
    print(comparison_df.to_string(index=False))

    print(
        "\nReproductibilité exacte :",
        comparison_df["identique"].all()
    )

    print(
        "Reproductibilité numérique :",
        comparison_df["conforme"].all()
    )


if __name__ == "__main__":
    main()