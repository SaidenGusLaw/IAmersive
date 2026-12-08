import math

from src.inference import EmotionClassifier
from src.config import LABELS


def main():
    """Vérifier le fonctionnement du pipeline d'inférence."""

    # Charger le classificateur une seule fois
    classifier = EmotionClassifier()

    texts = [
        "Je suis tellement heureux de te revoir !",
        "Comment oses-tu me parler ainsi !",
        "Je ne le reverrai jamais..."
    ]

    # Comparer la prédiction individuelle et par batch
    individual_results = [
        classifier.predict(text)
        for text in texts
    ]

    batch_results = classifier.predict_batch(
        texts,
        batch_size=2
    )

    # Vérifier le nombre de résultats
    assert len(batch_results) == len(texts)

    for text, individual, batch in zip(
        texts, individual_results, batch_results
    ):

        # Vérifier la conservation du texte et de son ordre
        assert batch["text"] == text

        # Vérifier la validité de l'émotion
        assert batch["emotion"] in LABELS

        # Vérifier la cohérence des prédictions
        assert individual["emotion"] == batch["emotion"]

        # Vérifier la proximité des scores de confiance
        assert math.isclose(
            individual["confidence"],
            batch["confidence"],
            rel_tol=1e-5,
            abs_tol=1e-6
        )

        # Vérifier la présence des sept émotions
        assert set(batch["probabilities"]) == set(LABELS)

        # Vérifier la somme des probabilités
        assert math.isclose(
            sum(batch["probabilities"].values()),
            1.0,
            abs_tol=1e-6
        )

        # Vérifier la validité du score de confiance
        assert 0 <= batch["confidence"] <= 1

    print("Prédictions individuelles et par batch : OK")

    # Vérifier le comportement avec une liste vide
    assert classifier.predict_batch([]) == []

    print("Liste vide : OK")

    # Vérifier le rejet des entrées invalides
    for invalid_text in ["", "   ", None, 123]:
        try:
            classifier.predict(invalid_text)
        except ValueError:
            continue

        raise AssertionError("Une entrée invalide a été acceptée.")

    print("Entrées invalides : OK")

    print("\nTous les tests d'inférence sont validés.")


if __name__ == "__main__":
    main()