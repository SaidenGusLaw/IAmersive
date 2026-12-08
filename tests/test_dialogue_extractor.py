from src.dialogue_extractor import extract_segments


# Définir un extrait littéraire fictif
text = """Élena ouvrit lentement la porte.

« Enfin ! Tu es revenu ! »

L'homme baissa les yeux.

— Comment as-tu osé partir sans nous prévenir ?

Un long silence s'installa.

"Je pensais ne jamais vous revoir..."

Tous se retournèrent vers la fenêtre.

“Vous avez entendu ce bruit ?”

La nuit promettait d'être longue."""


# Extraire les segments
segments = extract_segments(text)

# Afficher les segments détectés
for segment in segments:
    print(
        segment["type"].upper(),
        ":",
        repr(segment["text"])
    )

# Compter les dialogues
dialogues = [
    segment for segment in segments
    if segment["type"] == "dialogue"
]

print("\nNombre de dialogues :", len(dialogues))

# Reconstruire le texte original
reconstructed_text = "".join(
    segment["text"] for segment in segments
)

# Vérifier l'intégrité de la reconstruction
assert reconstructed_text == text

print("Reconstruction identique :", reconstructed_text == text)