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

# ==================================================
# CONFIGURATION DE L'ENTRAINEMENT
# ==================================================

# Nombre de textes traités simultanément
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32

# Nombre de parcours du dataset d'entraînement
NUM_EPOCHS = 3

# Taux d'apprentissage maximal
LEARNING_RATE = 2e-5

# Optimiseur utilisé pendant l'entraînement
OPTIMIZER = "adamw_torch"

# Stratégie d'évolution du taux d'apprentissage
LR_SCHEDULER_TYPE = "linear"

# Proportion des steps consacrés au warmup
WARMUP_RATIO = 0.1

# Coefficient de régularisation des poids
WEIGHT_DECAY = 0.01

# Nombre de batches avant une mise à jour des poids
GRADIENT_ACCUMULATION_STEPS = 1

# Configuration de la précision mixte
BF16 = True
FP16 = False

# Métrique utilisée pour sélectionner le meilleur modèle
METRIC_FOR_BEST_MODEL = "f1"

# Dossier de sauvegarde des résultats d'entraînement
TRAINING_OUTPUT_DIR = MODELS_DIR / "camembert_baseline"

# Dossier de sauvegarde du modèle final
FINAL_MODEL_PATH = MODELS_DIR / "camembert_emotion"

# Désactiver le profilage mémoire pour éviter
# les ralentissements observés expérimentalement
SKIP_MEMORY_METRICS = True


# Définir les chemins des résultats expérimentaux
RESULTS_DIR = PROJECT_ROOT / "results"

BASELINE_RESULTS_DIR = RESULTS_DIR / "camembert_baseline"

METRICS_DIR = BASELINE_RESULTS_DIR / "metrics"

FIGURES_DIR = BASELINE_RESULTS_DIR / "figures"

ANALYSIS_DIR = BASELINE_RESULTS_DIR / "analysis"

# Corpus d'évaluation littéraire
LITERARY_DATASET_PATH = (
    DATA_DIR / "evaluation" / "literary_dialogues.csv"
)


# Répertoires des résultats de l'évaluation littéraire
LITERARY_RESULTS_DIR = RESULTS_DIR / "literary_evaluation"

LITERARY_METRICS_DIR = LITERARY_RESULTS_DIR / "metrics"
LITERARY_FIGURES_DIR = LITERARY_RESULTS_DIR / "figures"
LITERARY_ANALYSIS_DIR = LITERARY_RESULTS_DIR / "analysis"

# Couleurs associées aux émotions
EMOTION_COLORS = {
    "colere": "#EF4444",
    "degout": "#14B8A6",
    "joie": "#22C55E",
    "neutre": "#9CA3AF",
    "peur": "#A855F7",
    "surprise": "#F59E0B",
    "tristesse": "#3B82F6"
}