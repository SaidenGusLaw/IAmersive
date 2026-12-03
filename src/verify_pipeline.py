# Importer notre pipeline
from src.prepare_data import main

# Importer les fonctions de chargement
from src.data_loader import (
    load_cleaned_dataset,
    load_tokenized_dataset
)


def verify_pipeline():
    """
    Vérifie que le pipeline reproduit exactement
    les datasets générés dans les notebooks.
    """

    # Charger les datasets de référence
    reference_cleaned = load_cleaned_dataset()
    reference_tokenized = load_tokenized_dataset()

    # Exécuter le pipeline sans sauvegarder
    generated_cleaned, generated_tokenized = main(
        save=False
    )

    # Comparer les différentes versions des datasets
    comparisons = {
        "Dataset nettoyé": (
            reference_cleaned,
            generated_cleaned
        ),
        "Dataset tokenisé": (
            reference_tokenized,
            generated_tokenized
        )
    }

    print("\n--- VERIFICATION DE LA REPRODUCTIBILITE ---")

    # Parcourir les deux comparaisons
    for name, (reference, generated) in comparisons.items():

        print(f"\n{name}")

        # Comparer chaque split
        for split in reference:

            identical = reference[split].to_pandas().equals(
                generated[split].to_pandas()
            )

            print(f"{split} : {identical}")

            # Interrompre la vérification en cas de différence
            if not identical:
                raise ValueError(
                    f"Différence détectée : {name} - {split}"
                )

    print("\nReproductibilité validée.")


if __name__ == "__main__":
    verify_pipeline()