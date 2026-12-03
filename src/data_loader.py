# Importer les fonctions de chargement de Hugging Face
from datasets import load_dataset, load_from_disk

# Importer les paramètres depuis notre configuration
from src.config import (
    DATASET_NAME,
    CLEANED_DATASET_PATH,
    TOKENIZED_DATASET_PATH
)


def load_raw_dataset():
    """
    Charge le dataset original depuis Hugging Face.
    """

    return load_dataset(DATASET_NAME)


def load_cleaned_dataset():
    """
    Charge le dataset nettoyé depuis le disque.
    """

    return load_from_disk(str(CLEANED_DATASET_PATH))


def load_tokenized_dataset():
    """
    Charge le dataset tokenisé prêt pour l'entraînement.
    """

    return load_from_disk(str(TOKENIZED_DATASET_PATH))