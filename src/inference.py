import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from src.config import FINAL_MODEL_PATH, MAX_LENGTH


class EmotionClassifier:
    """Classificateur d'émotions pour les dialogues littéraires."""

    def __init__(self, model_path=FINAL_MODEL_PATH):

        # Sélectionner automatiquement le périphérique
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Charger le tokenizer local
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True
        )

        # Charger le modèle entraîné
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path),
            local_files_only=True
        )

        # Transférer le modèle vers le périphérique
        self.model.to(self.device)

        # Activer le mode évaluation
        self.model.eval()

        # Récupérer les paramètres de classification
        self.id2label = self.model.config.id2label
        self.max_length = MAX_LENGTH


    def predict_batch(self, texts, batch_size=32):
        """Prédire les émotions de plusieurs textes par batch."""

        # Vérifier la validité des entrées
        if not isinstance(texts, list):
            raise ValueError("Les textes doivent être fournis dans une liste.")

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("Chaque texte doit être une chaîne non vide.")

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("La taille du batch doit être positive.")

        # Initialiser la liste des résultats
        results = []

        # Parcourir les textes par batch
        for start in range(0, len(texts), batch_size):

            batch_texts = texts[start:start + batch_size]

            # Tokeniser les textes avec padding dynamique
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            # Transférer les entrées vers le périphérique
            inputs = inputs.to(self.device)

            # Réaliser l'inférence
            with torch.inference_mode():
                outputs = self.model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1
                ).cpu()

            # Structurer les résultats de chaque texte
            for text, probs in zip(batch_texts, probabilities):

                predicted_id = probs.argmax().item()

                results.append({
                    "text": text,
                    "emotion": self.id2label[predicted_id],
                    "confidence": probs[predicted_id].item(),
                    "probabilities": {
                        self.id2label[i]: probability.item()
                        for i, probability in enumerate(probs)
                    }
                })

        return results

    def predict(self, text):
            """Prédire l'émotion dominante d'un texte."""
    
            return self.predict_batch([text], batch_size=1)[0]