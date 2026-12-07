import json
import pandas as pd
import matplotlib.pyplot as plt
import platform
import torch
import transformers
import datasets
import sklearn
import accelerate
import numpy as np

from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import (
    MODEL_NAME,
    DATASET_NAME,
    MAX_LENGTH,
    NUM_LABELS,
    LABELS,
    ID2LABEL,
    LABEL2ID,
    SEED
)


def save_evaluation_results(results, split, metrics_dir):
    """Sauvegarder les résultats d'une évaluation."""

    # Créer le dossier de destination
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Sauvegarder les métriques globales
    with open(
        metrics_dir / f"{split}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results["metrics"],
            file,
            indent=4,
            ensure_ascii=False
        )

    # Sauvegarder le rapport de classification
    results["classification_report"].to_csv(
        metrics_dir / f"{split}_classification_report.csv",
        index_label="label"
    )

    # Sauvegarder les matrices de confusion
    for name in (
        "confusion_matrix",
        "confusion_matrix_normalized"
    ):
        matrix_df = pd.DataFrame(
            results[name],
            index=LABELS,
            columns=LABELS
        )

        matrix_df.to_csv(
            metrics_dir / f"{split}_{name}.csv",
            index_label="true_label"
        )

    print(f"Résultats sauvegardés : {split}")


def save_training_history(trainer, metrics_dir):
    """Sauvegarder les historiques d'entraînement."""

    # Créer le dossier de destination
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Convertir l'historique complet en DataFrame
    history_df = pd.DataFrame(trainer.state.log_history)

    # Extraire les informations d'entraînement
    train_history = history_df.loc[
        history_df["loss"].notna(),
        ["step", "epoch", "loss", "grad_norm", "learning_rate"]
    ].copy()

    # Extraire les informations de validation
    eval_history = history_df.loc[
        history_df["eval_loss"].notna(),
        [
            "step",
            "epoch",
            "eval_loss",
            "eval_accuracy",
            "eval_precision",
            "eval_recall",
            "eval_f1"
        ]
    ].copy()

    # Extraire le bilan global de l'entraînement
    train_summary = history_df.loc[
        history_df["train_loss"].notna(),
        [
            "train_loss",
            "train_runtime",
            "train_samples_per_second",
            "train_steps_per_second"
        ]
    ].copy()

    # Sauvegarder les historiques
    history_df.to_csv(
        metrics_dir / "history.csv", index=False
    )

    train_history.to_csv(
        metrics_dir / "train_history.csv", index=False
    )

    eval_history.to_csv(
        metrics_dir / "eval_history.csv", index=False
    )

    train_summary.to_csv(
        metrics_dir / "train_summary.csv", index=False
    )

    # Retourner les historiques pour les futures visualisations
    return history_df, train_history, eval_history, train_summary


def save_training_loss_plot(train_history, eval_history, figures_dir):
    """Générer et sauvegarder le graphique de la perte d'entraînement."""

    # Créer le dossier de destination
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Créer la figure et ses axes
    fig, ax = plt.subplots(figsize=(12, 5))

    # Tracer la perte d'entraînement
    ax.plot(
        train_history["step"],
        train_history["loss"],
        color="royalblue",
        marker="o",
        markersize=4,
        label="Training Loss"
    )

    # Ajouter les séparations entre les epochs
    for step in eval_history["step"].unique():
        ax.axvline(
            x=step,
            color="gray",
            linestyle="--",
            alpha=0.5
        )

    # Personnaliser le graphique
    ax.set_title("Évolution de la perte d'entraînement de CamemBERT")
    ax.set_xlabel("Nombre de steps")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # Ajuster la disposition
    fig.tight_layout()

    # Sauvegarder la figure
    fig.savefig(
        figures_dir / "training_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Fermer la figure pour libérer la mémoire
    plt.close(fig)


def save_loss_comparison_plot(
    train_history,
    eval_history,
    figures_dir
):
    """Générer le graphique de comparaison des pertes."""

    # Créer le dossier de destination
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Créer la figure et ses axes
    fig, ax = plt.subplots(figsize=(12, 5))

    # Tracer la perte d'entraînement
    ax.plot(
        train_history["step"],
        train_history["loss"],
        color="royalblue",
        marker="o",
        markersize=4,
        label="Training Loss"
    )

    # Tracer la perte de validation
    ax.plot(
        eval_history["step"],
        eval_history["eval_loss"],
        color="seagreen",
        marker="o",
        markersize=7,
        label="Validation Loss"
    )

    # Ajouter les séparations entre les epochs
    for step in eval_history["step"].unique():
        ax.axvline(
            x=step,
            color="gray",
            linestyle="--",
            alpha=0.5
        )

    # Personnaliser le graphique
    ax.set_title("Comparaison des pertes de CamemBERT")
    ax.set_xlabel("Nombre de steps")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # Ajuster et sauvegarder la figure
    fig.tight_layout()

    fig.savefig(
        figures_dir / "loss_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Libérer les ressources
    plt.close(fig)

def save_validation_metrics_plot(eval_history, figures_dir):
    """Générer le graphique des métriques de validation."""

    # Créer le dossier de destination
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Créer la figure et ses axes
    fig, ax = plt.subplots(figsize=(12, 5))

    # Définir les métriques et leurs couleurs
    metrics = {
        "eval_accuracy": ("Accuracy", "royalblue"),
        "eval_precision": ("Precision macro", "darkorange"),
        "eval_recall": ("Recall macro", "seagreen"),
        "eval_f1": ("F1-score macro", "purple")
    }

    # Tracer chaque métrique
    for column, (label, color) in metrics.items():
        ax.plot(
            eval_history["epoch"],
            eval_history[column] * 100,
            marker="o",
            color=color,
            label=label
        )

    # Personnaliser le graphique
    ax.set_title("Évolution des métriques de validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(eval_history["epoch"].unique())
    ax.legend()
    ax.grid(alpha=0.3)

    # Ajuster et sauvegarder la figure
    fig.tight_layout()

    fig.savefig(
        figures_dir / "validation_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Libérer les ressources
    plt.close(fig)

def save_confusion_matrix_plot(
    matrix,
    split,
    figures_dir,
    normalized=False
):
    """Générer et sauvegarder une matrice de confusion."""

    # Créer le dossier de destination
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Créer la figure et ses axes
    fig, ax = plt.subplots(figsize=(9, 7))

    # Configurer le format d'affichage
    values_format = ".1%" if normalized else "d"

    # Construire la matrice de confusion
    display_matrix = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=LABELS
    )

    # Générer la visualisation
    display_matrix.plot(
        ax=ax,
        cmap="Blues",
        values_format=values_format,
        xticks_rotation=45
    )

    # Construire le titre et le nom du fichier
    title = f"Matrice de confusion - {split}"
    filename = f"{split}_confusion_matrix"

    if normalized:
        title += " (normalisée)"
        filename += "_normalized"

    # Personnaliser le graphique
    ax.set_title(title)
    ax.set_xlabel("Émotion prédite")
    ax.set_ylabel("Émotion réelle")

    # Ajuster et sauvegarder la figure
    fig.tight_layout()

    fig.savefig(
        figures_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Libérer les ressources
    plt.close(fig)

def save_error_analysis(results, cleaned_dataset, split, analysis_dir):
    """Sauvegarder les prédictions et les erreurs de classification."""

    # Créer le dossier de destination
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Récupérer les textes et les labels originaux
    predictions_df = cleaned_dataset[split].to_pandas()

    # Vérifier la correspondance avec les labels évalués
    if predictions_df["label"].map(LABEL2ID).tolist() != (
        results["labels"].tolist()
    ):
        raise ValueError(
            "Les labels originaux et évalués ne correspondent pas."
        )

    # Convertir les identifiants prédits en émotions
    predictions_df["predicted_label"] = [
        ID2LABEL[int(label)]
        for label in results["predicted_labels"]
    ]

    # Identifier les prédictions correctes
    predictions_df["correct"] = (
        predictions_df["label"]
        == predictions_df["predicted_label"]
    )

    # Extraire les erreurs de classification
    errors_df = predictions_df.loc[
        ~predictions_df["correct"]
    ].copy()

     # Sélectionner jusqu'à cinq erreurs par émotion
    if not errors_df.empty:
        sampled_errors = pd.concat([
            group.sample(
                n=min(5, len(group)),
                random_state=SEED
            )
            for _, group in errors_df.groupby("label")
        ])
    else:
        sampled_errors = errors_df.copy()

    # Sauvegarder les résultats
    predictions_df.to_csv(
        analysis_dir / f"{split}_predictions.csv",
        index_label="example_id"
    )

    errors_df.to_csv(
        analysis_dir / f"{split}_errors.csv",
        index_label="example_id"
    )

    sampled_errors.to_csv(
        analysis_dir / f"{split}_sampled_errors.csv",
        index_label="example_id"
    )

    return predictions_df, errors_df, sampled_errors

def save_experiment_config(trainer, dataset, metrics_dir):
    """Sauvegarder la configuration et l'environnement de l'expérience."""

    # Créer le dossier de destination
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Récupérer la configuration du Trainer
    training_config = trainer.args.to_dict()

    # Collecter les informations de l'environnement
    environment = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "scikit_learn": sklearn.__version__,
        "accelerate": accelerate.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else None,
        "bf16_supported": torch.cuda.is_bf16_supported()
            if torch.cuda.is_available() else False
    }

    # Documenter les caractéristiques de l'expérience
    experiment_config = {
        "experiment_name": metrics_dir.parent.name,
        "model_name": MODEL_NAME,
        "dataset_name": DATASET_NAME,
        "seed": trainer.args.seed,
        "max_length": MAX_LENGTH,
        "num_labels": NUM_LABELS,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
        "dataset_sizes": {
            split: len(dataset[split])
            for split in dataset
        },
        "training_method": "full_fine_tuning",
        "total_parameters": sum(
            p.numel() for p in trainer.model.parameters()
        ),
        "trainable_parameters": sum(
            p.numel()
            for p in trainer.model.parameters()
            if p.requires_grad
        ),
        "best_checkpoint": (
            Path(trainer.state.best_model_checkpoint).name
            if trainer.state.best_model_checkpoint else None
        ),
        "best_metric": trainer.state.best_metric
    }

    # Regrouper les configurations à sauvegarder
    configurations = {
        "training_config.json": training_config,
        "environment.json": environment,
        "experiment_config.json": experiment_config
    }

    # Sauvegarder chaque configuration
    for filename, configuration in configurations.items():
        with open(
            metrics_dir / filename,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                configuration,
                file,
                indent=4,
                ensure_ascii=False
            )

def save_final_model(trainer, tokenizer, model_dir):
    """Sauvegarder le modèle final et son tokenizer."""

    # Créer le dossier de destination
    model_dir.mkdir(parents=True, exist_ok=True)

    # Sauvegarder le modèle entraîné
    trainer.save_model(str(model_dir))

    # Sauvegarder le tokenizer associé
    tokenizer.save_pretrained(str(model_dir))

    print(f"Modèle et tokenizer sauvegardés : {model_dir}")