from pathlib import Path

# ==================================================
# CHEMINS DU PROJET
# ==================================================

# Récupérer le chemin absolu de la racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Définir les principaux dossiers du projet
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "clean"
MODELS_DIR = PROJECT_ROOT / "models"

# Définir les chemins de sauvegarde
CLEANED_DATASET_PATH = PROCESSED_DIR / "french_emotion"
TOKENIZED_DATASET_PATH = PROCESSED_DIR / "french_emotion_tokenized"
TOKENIZER_PATH = MODELS_DIR / "tokenizer"


# ==================================================
# CONFIGURATION DU DATASET ET DU MODELE
# ==================================================

# Identifiant du dataset Hugging Face
DATASET_NAME = "JusteLeo/French-emotion"

# Identifiant du modèle préentraîné
MODEL_NAME = "almanach/camembert-base"

# Longueur maximale des séquences
MAX_LENGTH = 64

# Graine aléatoire pour la reproductibilité
SEED = 42


# ==================================================
# CONFIGURATION DES EMOTIONS
# ==================================================

LABELS = [
    "colere",
    "degout",
    "joie",
    "neutre",
    "peur",
    "surprise",
    "tristesse"
]

# Nombre de classes à prédire
NUM_LABELS = len(LABELS)

# Correspondance émotion vers identifiant
LABEL2ID = {
    label: idx
    for idx, label in enumerate(LABELS)
}

# Correspondance identifiant vers émotion
ID2LABEL = {
    idx: label
    for idx, label in enumerate(LABELS)
}