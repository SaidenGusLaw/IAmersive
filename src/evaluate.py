import numpy as np

from sklearn.metrics import confusion_matrix

from src.config import NUM_LABELS
from src.metrics import create_classification_dataframe


def evaluate_model(trainer, dataset, split):
    """Évaluer le modèle sur un jeu de données."""

    # Vérifier que le jeu de données est autorisé
    if split not in ("validation", "test"):
        raise ValueError(
            "Le split doit être 'validation' ou 'test'."
        )

    # Générer les prédictions et calculer les métriques
    prediction_output = trainer.predict(
        dataset[split],
        metric_key_prefix=split
    )

    # Récupérer les logits et les labels réels
    logits = prediction_output.predictions
    labels = prediction_output.label_ids

    # Déterminer les classes prédites
    predicted_labels = np.argmax(logits, axis=-1)

    # Générer le rapport de classification
    report = create_classification_dataframe(
        labels,
        predicted_labels
    )

    # Calculer la matrice de confusion
    cm = confusion_matrix(
        labels,
        predicted_labels,
        labels=list(range(NUM_LABELS))
    )

    # Calculer la matrice de confusion normalisée
    cm_normalized = confusion_matrix(
        labels,
        predicted_labels,
        labels=list(range(NUM_LABELS)),
        normalize="true"
    )

    # Regrouper les résultats de l'évaluation
    return {
        "metrics": prediction_output.metrics,
        "logits": logits,
        "labels": labels,
        "predicted_labels": predicted_labels,
        "classification_report": report,
        "confusion_matrix": cm,
        "confusion_matrix_normalized": cm_normalized
    }