import html

from src.config import EMOTION_COLORS


def render_colored_text(segments):
    """Générer le rendu HTML du texte enrichi."""

    html_segments = []

    for segment in segments:

        # Échapper les caractères spéciaux du texte
        text = html.escape(segment["text"])

        # Coloriser uniquement les dialogues classifiés
        if (
            segment["type"] == "dialogue"
            and "emotion" in segment
        ):
            emotion = segment["emotion"]
            color = EMOTION_COLORS[emotion]

            # Récupérer le score de confiance
            confidence = segment["confidence"]

            # Construire le contenu de l'infobulle
            tooltip = html.escape(
                f"Émotion prédite : {emotion} | "
                f"Confiance : {confidence:.2%}",
                quote=True
            )

            # Coloriser le dialogue et ajouter une infobulle
            html_segments.append(
                f'<span title="{tooltip}" '
                f'style="color: {color}; cursor: help;">'
                f'{text}</span>'
            )

        else:
            # Conserver la narration sans colorisation
            html_segments.append(text)

    # Reconstituer le texte dans son ordre original
    content = "".join(html_segments)

    # Préserver les espaces et les retours à la ligne
    return (
        '<div style="white-space: pre-wrap; '
        'overflow-wrap: anywhere; '
        'line-height: 1.5; font-size: 18px; width: 70%; margin: 0 auto;">'
        f'{content}</div>'
    )


def render_emotion_legend():
    """Générer la légende des couleurs émotionnelles."""

    items = []

    # Associer chaque émotion à sa couleur
    for emotion, color in EMOTION_COLORS.items():
        items.append(
            f'<span style="color: {color}; font-weight: bold;">'
            f'● {emotion.capitalize()}</span>'
        )

    # Organiser les éléments de la légende
    content = "".join(items)

    return (
        '<div style="display: flex; flex-wrap: wrap; '
        'justify-content: center; gap: 20px; '
        'margin: 20px 0;">'
        f'{content}</div>'
    )