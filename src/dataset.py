# Importer les outils de Hugging Face
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

# Importer les paramètres de configuration
from src.config import (
    MODEL_NAME,
    LABEL2ID,
    MAX_LENGTH
)


def create_dataset(dataframes):
    """
    Convertit un dictionnaire de DataFrames Pandas
    en DatasetDict Hugging Face.
    """

    return DatasetDict({
        split: Dataset.from_pandas(
            df,
            preserve_index=False
        )
        for split, df in dataframes.items()
    })


def encode_labels(example):
    """
    Convertit une émotion textuelle en identifiant numérique.
    """

    label = example["label"]
    label_id = LABEL2ID[label]

    return {"labels": label_id}


def load_tokenizer():
    """
    Charge le tokenizer du modèle préentraîné.
    """

    return AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_dataset(dataset, tokenizer):
    """
    Encode les labels et tokenise les textes
    sans appliquer de remplissage.
    """

    # Encoder les labels
    encoded_dataset = dataset.map(encode_labels)

    # Définir la fonction de tokenisation
    def tokenize_examples(examples):

        return tokenizer(
            examples["text"],
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False
        )

    # Tokeniser les trois jeux de données
    tokenized_dataset = encoded_dataset.map(
        tokenize_examples,
        batched=True
    )

    # Supprimer les colonnes inutiles à l'entraînement
    model_dataset = tokenized_dataset.remove_columns(
        ["text", "label"]
    )

    return model_dataset