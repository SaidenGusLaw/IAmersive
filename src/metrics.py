import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

from src.config import NUM_LABELS, LABELS


def compute_metrics(eval_pred):
    """Calculer les métriques globales de classification."""

    # Récupérer les logits et les labels réels
    logits, labels = eval_pred

    # Déterminer les classes prédites
    predictions = np.argmax(logits, axis=-1)

    # Calculer l'accuracy
    accuracy = accuracy_score(labels, predictions)

    # Calculer les métriques macro
    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=list(range(NUM_LABELS)),
            average="macro",
            zero_division=0
        )
    )

    # Retourner les métriques au Trainer
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def create_classification_dataframe(y_true, y_pred):
    """Créer un rapport de classification par émotion."""

    # Générer le rapport sous forme de dictionnaire
    report_dict = classification_report(
        y_true=y_true,
        y_pred=y_pred,
        labels=list(range(NUM_LABELS)),
        target_names=LABELS,
        output_dict=True,
        zero_division=0
    )

    # Convertir le rapport en DataFrame
    return pd.DataFrame(report_dict).T