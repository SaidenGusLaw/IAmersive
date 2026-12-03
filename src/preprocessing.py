# Importer notre fonction de normalisation
from src.data_validation import normalize_texts


def remove_overlaps(df, reference_df):
    """
    Supprime les textes également présents
    dans un DataFrame de référence.
    """

    # Normaliser temporairement les textes
    texts = normalize_texts(df["text"])
    reference_texts = normalize_texts(reference_df["text"])

    # Identifier les chevauchements
    overlaps = texts.isin(reference_texts)

    # Conserver uniquement les textes sans chevauchement
    return df[~overlaps].copy()


def clean_dataframes(dataframes):
    """
    Nettoie les trois jeux de données en respectant
    la priorité test > validation > train.
    """

    # Supprimer les doublons exacts dans chaque split
    cleaned_dataframes = {
        split: df.drop_duplicates().copy()
        for split, df in dataframes.items()
    }

    # Nettoyer le jeu de validation par rapport au test
    cleaned_dataframes["validation"] = remove_overlaps(
        cleaned_dataframes["validation"],
        cleaned_dataframes["test"]
    )

    # Nettoyer le train par rapport au test
    cleaned_dataframes["train"] = remove_overlaps(
        cleaned_dataframes["train"],
        cleaned_dataframes["test"]
    )

    # Nettoyer le train par rapport à la validation
    cleaned_dataframes["train"] = remove_overlaps(
        cleaned_dataframes["train"],
        cleaned_dataframes["validation"]
    )

    # Retourner les trois jeux nettoyés
    return cleaned_dataframes