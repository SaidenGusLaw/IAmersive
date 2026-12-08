from src.inference import EmotionClassifier
from src.pipeline import analyze_text, reconstruct_text


# Définir un extrait littéraire fictif
text = """Élena ouvrit lentement la porte.

« Je suis tellement heureux de te revoir ! »

L'homme baissa les yeux.

— Comment oses-tu me parler ainsi !

Un long silence s'installa.

« Je ne le reverrai jamais... »

Tous se retournèrent vers la fenêtre.

« Quoi ? Tu étais ici depuis le début ? »

La nuit promettait d'être longue."""


# Charger le classificateur
classifier = EmotionClassifier()

# Analyser le texte complet
segments = analyze_text(text, classifier)

# Afficher les résultats
for segment in segments:

    if segment["type"] == "dialogue":

        print(
            f"[{segment['emotion'].upper()} - "
            f"{segment['confidence']:.2%}] "
            f"{segment['text']}"
        )

    else:
        print(segment["text"], end="")


# Vérifier la reconstruction du texte
reconstructed_text = reconstruct_text(segments)

assert reconstructed_text == text

print("\nReconstruction identique :", reconstructed_text == text)