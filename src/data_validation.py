# Importer Pandas pour manipuler les données
import pandas as pd

# Importer les émotions autorisées
from src.config import LABELS

def check_anomaly(df):
    """
    Vérifie l'intégrité d'un DataFrame.

    Retourne un dictionnaire contenant
    le nombre d'anomalies détectées.
    """

    return {
        #isna()	Détecte les valeurs manquantes.
        # Compter les textes manquants
        "Textes manquants": df["text"].isna().sum(),

        # Compter les labels manquants
        "Labels manquants": df["label"].isna().sum(),

        # str.strip()	Supprime les espaces au début et à la fin d'un texte.
        # Compter les textes vides ou contenant uniquement des espaces
        "Textes vides": (df["text"].str.strip() == "").sum(),

        # Compter les labels vides ou contenant uniquement des espaces
        "Labels vides": (df["label"].str.strip() == "").sum()
    }

def validate_labels(df, expected_labels):
    """
    Vérifie la conformité des labels d'un DataFrame
    avec les émotions attendues.
    """
    # Convertir les émotions attendues en ensemble
    expected_labels = set(expected_labels)
    actual_labels = set(df["label"].unique())

    # Identifier les labels présents mais non autorisés
    unexpected_labels = actual_labels - expected_labels

    # Identifier les émotions attendues mais absentes
    missing_labels = expected_labels - actual_labels

    # Retourner les résultats de la validation
    return {
        "Nombre de classes": len(actual_labels),
        "Classes inattendues": unexpected_labels,
        "Classes absentes": missing_labels,
        "Labels conformes": actual_labels == expected_labels
    }

def double_check(df):
    """
    Détecte les doublons internes d'un DataFrame.

    Retourne le nombre de textes et de lignes dupliqués.
    """

    return {
        # Compter les répétitions de textes
        "Textes dupliqués": df["text"].duplicated().sum(),

        # Compter les répétitions de lignes complètes
        "Lignes dupliquées": df.duplicated().sum()
    }

def normalize_texts(texts):
    """
    Normalise une Series de textes pour faciliter
    la détection des doublons.

    Ne modifie pas les textes originaux.
    """

    # Convertir les textes en minuscules
    texts = texts.str.lower()

    # Remplacer les espaces successifs par un seul espace
    texts = texts.str.replace(r"\s+", " ", regex=True)

    # Supprimer les espaces en début et en fin de texte
    texts = texts.str.strip()

    return texts

def validate_leakage(df_a, df_b):
    """
    Compte le nombre de textes normalisés distincts
    présents dans deux jeux de données.
    """

    # Normaliser les textes des 2 jeux
    texts_a = set(normalize_texts(df_a["text"]))
    texts_b = set(normalize_texts(df_b["text"]))

    # Identifier les textes communs aux deux ensembles
    common_texts = texts_a.intersection(texts_b)

    # Retourner le nombre de textes communs
    return len(common_texts)