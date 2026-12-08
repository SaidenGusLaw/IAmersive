from src.dialogue_extractor import extract_segments
from src.inference import EmotionClassifier


def clean_dialogue(text):
    """Retirer les délimiteurs du dialogue pour la classification."""

    # Retirer les espaces périphériques
    text = text.strip()

    # Retirer les guillemets encadrant le dialogue
    quote_pairs = [
        ("«", "»"),
        ("“", "”"),
        ('"', '"')
    ]

    for opening, closing in quote_pairs:
        if text.startswith(opening) and text.endswith(closing):
            return text[1:-1].strip()

    # Retirer le tiret introducteur
    if text.startswith(("—", "–", "-")):
        return text[1:].strip()

    return text


def analyze_text(text, classifier):
    """Analyser les émotions des dialogues d'un texte littéraire."""

    # Extraire les segments du texte
    segments = extract_segments(text)

    # Préparer les dialogues à classifier
    dialogue_indices = []
    dialogue_texts = []

    for index, segment in enumerate(segments):

        if segment["type"] == "dialogue":

            cleaned_text = clean_dialogue(segment["text"])

            # Ignorer les dialogues sans contenu exploitable
            if cleaned_text:
                dialogue_indices.append(index)
                dialogue_texts.append(cleaned_text)

    # Prédire les émotions de tous les dialogues
    predictions = classifier.predict_batch(dialogue_texts)

    # Enrichir les segments avec les prédictions
    for index, prediction in zip(dialogue_indices, predictions):

        segments[index]["emotion"] = prediction["emotion"]
        segments[index]["confidence"] = prediction["confidence"]
        segments[index]["probabilities"] = prediction["probabilities"]

    return segments


def reconstruct_text(segments):
    """Reconstruire le texte original à partir de ses segments."""

    return "".join(segment["text"] for segment in segments)