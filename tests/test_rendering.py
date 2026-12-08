from src.rendering import (
    render_colored_text,
    render_emotion_legend
)
from src.config import EMOTION_COLORS


def test_rendering():

    # Construire des segments fictifs pour tester le rendu
    segments = [
        {
            "type": "narration",
            "text": "Il ouvrit la porte.\n"
        },
        {
            "type": "dialogue",
            "text": "« Je suis heureux ! »",
            "emotion": "joie",
            "confidence": 0.95
        },
        {
            "type": "narration",
            "text": "\n<script>test</script>"
        }
    ]

    # Générer le rendu HTML
    result = render_colored_text(segments)

    # Vérifier la conservation de la narration
    assert "Il ouvrit la porte." in result

    # Vérifier la conservation du dialogue
    assert "« Je suis heureux ! »" in result

    # Vérifier la couleur associée à la joie
    assert EMOTION_COLORS["joie"] in result

    # Vérifier la présence du score de confiance
    assert "95.00%" in result

    # Vérifier la sécurisation du contenu HTML
    assert "<script>" not in result
    assert "&lt;script&gt;" in result

    # Vérifier la présence des sept couleurs dans la légende
    legend = render_emotion_legend()

    for color in EMOTION_COLORS.values():
        assert color in legend

    print("Tous les tests de rendu sont validés.")


if __name__ == "__main__":
    test_rendering()