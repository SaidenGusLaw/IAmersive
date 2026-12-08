import re


# Définir les conventions typographiques des dialogues
DIALOGUE_PATTERN = re.compile(
    r'«[^»]+»'
    r'|“[^”]+”'
    r'|"[^"\r\n]+"'
    r'|^[ \t]*[—–-][ \t]+[^\r\n]+',
    flags=re.MULTILINE
)


def extract_segments(text):
    """Segmenter un texte en passages narratifs et dialogues."""

    # Vérifier le type du texte
    if not isinstance(text, str):
        raise ValueError("Le texte doit être une chaîne de caractères.")

    # Initialiser les segments
    segments = []

    # Mémoriser la dernière position traitée
    cursor = 0

    # Parcourir les dialogues détectés
    for match in DIALOGUE_PATTERN.finditer(text):

        start = match.start()
        end = match.end()

        # Conserver la narration précédant le dialogue
        if start > cursor:
            segments.append({
                "type": "narration",
                "text": text[cursor:start],
                "start": cursor,
                "end": start
            })

        # Enregistrer le dialogue détecté
        segments.append({
            "type": "dialogue",
            "text": text[start:end],
            "start": start,
            "end": end
        })

        # Actualiser la position du curseur
        cursor = end

    # Conserver la narration restante
    if cursor < len(text):
        segments.append({
            "type": "narration",
            "text": text[cursor:],
            "start": cursor,
            "end": len(text)
        })

    return segments