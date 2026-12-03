# Importer les chemins de sauvegarde
from src.config import (
    CLEANED_DATASET_PATH,
    TOKENIZED_DATASET_PATH,
    TOKENIZER_PATH
)

# Importer la fonction de chargement
from src.data_loader import load_raw_dataset

# Importer la fonction de nettoyage
from src.preprocessing import clean_dataframes

# Importer les fonctions de préparation du dataset
from src.dataset import (
    create_dataset,
    load_tokenizer,
    tokenize_dataset
)

# Importer les émotions autorisées
from src.config import LABELS

# Importer les fonctions de validation
from src.data_validation import (
    check_anomaly,
    validate_labels,
    double_check,
    validate_leakage
)

def validate_dataframes(dataframes, strict=False):
    """
    Vérifie la qualité des trois jeux de données.

    En mode strict, interrompt le pipeline
    si des anomalies sont détectées.
    """

    # Initialiser l'indicateur de conformité
    is_valid = True

    # Parcourir les trois jeux de données
    for split, df in dataframes.items():

        # Effectuer les contrôles
        anomalies = check_anomaly(df)
        labels_result = validate_labels(df, LABELS)
        duplicates = double_check(df)

        # Afficher les résultats
        print(f"\n--- {split.upper()} ---")
        print("Anomalies :", anomalies)
        print("Labels :", labels_result)
        print("Doublons :", duplicates)

        # Vérifier la présence d'anomalies
        if sum(anomalies.values()) > 0:
            is_valid = False

        # Vérifier la conformité des labels
        if not labels_result["Labels conformes"]:
            is_valid = False

        # Vérifier la présence de doublons
        if sum(duplicates.values()) > 0:
            is_valid = False

    # Vérifier les chevauchements entre les splits
    leakage = {
        "Train / Validation": validate_leakage(
            dataframes["train"],
            dataframes["validation"]
        ),
        "Train / Test": validate_leakage(
            dataframes["train"],
            dataframes["test"]
        ),
        "Validation / Test": validate_leakage(
            dataframes["validation"],
            dataframes["test"]
        )
    }

    print("\nChevauchements :", leakage)

    # Vérifier l'absence de chevauchements
    if sum(leakage.values()) > 0:
        is_valid = False

    # Interrompre le pipeline si les données
    # ne sont pas conformes en mode strict
    if strict and not is_valid:
        raise ValueError(
            "Les données nettoyées ne sont pas conformes."
        )

    return is_valid


def main(save=True):
    """
    Exécute le pipeline de préparation des données.
    """

    # 1. Charger le dataset original
    print("\n[1/7] Chargement du dataset...")
    raw_dataset = load_raw_dataset()

    # Convertir les splits en DataFrames Pandas
    dataframes = {
        split: ds.to_pandas()
        for split, ds in raw_dataset.items()
    }

    # 2. Validation initiale
    print("\n[2/7] Validation initiale...")
    validate_dataframes(dataframes, strict=False)

    # 3. Nettoyer les données
    print("\n[3/7] Nettoyage des données...")
    cleaned_dataframes = clean_dataframes(dataframes)

    # 4. Validation après nettoyage
    print("\n[4/7] Validation après nettoyage...")
    validate_dataframes(cleaned_dataframes, strict=True)

    # 5. Créer le dataset nettoyé
    print("\n[5/7] Création du dataset nettoyé...")
    cleaned_dataset = create_dataset(cleaned_dataframes)

    # 6. Encoder et tokeniser les données
    print("\n[6/7] Encodage et tokenisation...")
    tokenizer = load_tokenizer()

    tokenized_dataset = tokenize_dataset(
        cleaned_dataset,
        tokenizer
    )

    # 7. Sauvegarder les résultats si demandé
    if save:

        print("\n[7/7] Sauvegarde des données...")

        cleaned_dataset.save_to_disk(
            str(CLEANED_DATASET_PATH)
        )

        tokenized_dataset.save_to_disk(
            str(TOKENIZED_DATASET_PATH)
        )

        tokenizer.save_pretrained(
            str(TOKENIZER_PATH)
        )

    else:

        print("\n[7/7] Sauvegarde désactivée.")

    # Afficher la structure finale
    print(tokenized_dataset)

    print("\nPréparation des données terminée.")

    # Retourner les résultats pour permettre leur validation
    return cleaned_dataset, tokenized_dataset


if __name__ == "__main__":
    main()