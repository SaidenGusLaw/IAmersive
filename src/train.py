import argparse
from src.config import MODELS_DIR, RESULTS_DIR
from transformers import (
    AutoModelForSequenceClassification,
    set_seed
)
from transformers import AutoTokenizer, DataCollatorWithPadding
from transformers import TrainingArguments
from transformers import Trainer

from src.metrics import compute_metrics
from src.evaluate import evaluate_model
from src.data_loader import load_cleaned_dataset

from src.reporting import (
    save_evaluation_results,
    save_training_history,
    save_training_loss_plot,
    save_loss_comparison_plot,
    save_validation_metrics_plot,
    save_confusion_matrix_plot,
    save_error_analysis,
    save_experiment_config,
    save_final_model
)

from src.config import (
    TOKENIZER_PATH,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    OPTIMIZER,
    LR_SCHEDULER_TYPE,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    GRADIENT_ACCUMULATION_STEPS,
    BF16,
    FP16,
    METRIC_FOR_BEST_MODEL,
    SKIP_MEMORY_METRICS,
    TRAINING_OUTPUT_DIR,
    MODEL_NAME,
    NUM_LABELS,
    LABEL2ID,
    ID2LABEL,
    SEED
)

from src.data_loader import load_tokenized_dataset


def load_model():
    """Charger et initialiser le modèle de classification."""

    # Fixer la graine aléatoire
    set_seed(SEED)

    # Charger le modèle préentraîné
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        label2id=LABEL2ID,
        id2label=ID2LABEL
    )

    return model

def load_training_data():
    """Charger les données et préparer les batches."""

    # Charger le dataset tokenisé
    dataset = load_tokenized_dataset()

    # Charger le tokenizer sauvegardé localement
    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_PATH),
        local_files_only=True
    )

    # Configurer le padding dynamique
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt"
    )

    return dataset, tokenizer, data_collator



def create_training_arguments(output_dir):
    """Construire la configuration du Trainer."""

    training_args = TrainingArguments(

        # Dossier de sauvegarde des checkpoints
        output_dir=str(output_dir),

        # Paramètres d'entraînement
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        # Optimisation
        learning_rate=LEARNING_RATE,
        optim=OPTIMIZER,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_steps=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,

        # Précision numérique
        bf16=BF16,
        fp16=FP16,

        # Évaluation et sauvegarde
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,

        # Journalisation
        logging_strategy="steps",
        logging_steps=50,
        logging_first_step=True,

        # Sélection du meilleur modèle
        load_best_model_at_end=True,
        metric_for_best_model=METRIC_FOR_BEST_MODEL,
        greater_is_better=True,

        # Performances
        skip_memory_metrics=SKIP_MEMORY_METRICS,
        dataloader_num_workers=0,

        # Reproductibilité
        seed=SEED,

        # Désactivation des services externes
        report_to="none",
        push_to_hub=False
    )

    return training_args

def create_trainer(
    model,
    dataset,
    tokenizer,
    data_collator,
    training_args
):
    """Construire le Trainer pour la classification des émotions."""

    # Assembler les composants nécessaires à l'entraînement
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    return trainer

def create_experiment_paths(experiment_name):
    """Définir les chemins associés à une expérience."""

    # Définir les dossiers principaux
    model_dir = MODELS_DIR / experiment_name
    results_dir = RESULTS_DIR / experiment_name

    # Protéger les expériences existantes
    if model_dir.exists() or results_dir.exists():
        raise FileExistsError(
            f"L'expérience '{experiment_name}' existe déjà."
        )

    # Construire les chemins de destination
    paths = {
        "checkpoints": model_dir / "checkpoints",
        "final_model": model_dir / "final_model",
        "metrics": results_dir / "metrics",
        "figures": results_dir / "figures",
        "analysis": results_dir / "analysis"
    }

    return paths

def main(experiment_name, run_training=False):
    """Exécuter le pipeline complet d'entraînement et d'évaluation."""

    # Définir les chemins de l'expérience
    print("Configuration des chemins...")
    paths = create_experiment_paths(experiment_name)

    # Charger les données et le tokenizer
    print("Chargement des données...")
    dataset, tokenizer, data_collator = load_training_data()

    # Initialiser le modèle
    print("Chargement du modèle...")
    model = load_model()

    # Construire la configuration d'entraînement
    training_args = create_training_arguments(
        paths["checkpoints"]
    )

    # Construire le Trainer
    print("Construction du Trainer...")
    trainer = create_trainer(
        model,
        dataset,
        tokenizer,
        data_collator,
        training_args
    )

    # Interrompre le pipeline en mode vérification
    if not run_training:
        print("Mode vérification : aucun entraînement lancé.")
        return

    # Lancer l'entraînement
    print("Lancement de l'entraînement...")
    set_seed(SEED)
    trainer.train()

    # Sauvegarder immédiatement les historiques
    _, train_history, eval_history, _ = save_training_history(
        trainer,
        paths["metrics"]
    )

    # Évaluer le meilleur modèle sur la validation
    print("Évaluation sur la validation...")
    validation_results = evaluate_model(
        trainer,
        dataset,
        "validation"
    )

    # Évaluer le meilleur modèle sur le test
    print("Évaluation sur le test...")
    test_results = evaluate_model(
        trainer,
        dataset,
        "test"
    )

    # Sauvegarder les résultats d'évaluation
    save_evaluation_results(
        validation_results,
        "validation",
        paths["metrics"]
    )

    save_evaluation_results(
        test_results,
        "test",
        paths["metrics"]
    )

    # Générer les graphiques d'entraînement
    save_training_loss_plot(
        train_history,
        eval_history,
        paths["figures"]
    )

    save_loss_comparison_plot(
        train_history,
        eval_history,
        paths["figures"]
    )

    save_validation_metrics_plot(
        eval_history,
        paths["figures"]
    )

    # Générer les matrices de confusion
    save_confusion_matrix_plot(
        validation_results["confusion_matrix"],
        "validation",
        paths["figures"]
    )

    save_confusion_matrix_plot(
        validation_results["confusion_matrix_normalized"],
        "validation",
        paths["figures"],
        normalized=True
    )

    save_confusion_matrix_plot(
        test_results["confusion_matrix"],
        "test",
        paths["figures"]
    )

    # Charger les textes originaux pour l'analyse des erreurs
    cleaned_dataset = load_cleaned_dataset()

    # Sauvegarder les erreurs de validation
    save_error_analysis(
        validation_results,
        cleaned_dataset,
        "validation",
        paths["analysis"]
    )

    # Sauvegarder la configuration expérimentale
    save_experiment_config(
        trainer,
        dataset,
        paths["metrics"]
    )

    # Sauvegarder le meilleur modèle et son tokenizer
    save_final_model(
        trainer,
        tokenizer,
        paths["final_model"]
    )

    print(f"Expérience terminée : {experiment_name}")

if __name__ == "__main__":

    # Créer le gestionnaire des arguments
    parser = argparse.ArgumentParser(
        description="Pipeline d'entraînement de CamemBERT"
    )

    # Définir le nom de l'expérience
    parser.add_argument(
        "--experiment-name",
        type=str,
        required=True,
        help="Nom unique de l'expérience"
    )

    # Autoriser explicitement le lancement de l'entraînement
    parser.add_argument(
        "--train",
        action="store_true",
        help="Lancer l'entraînement complet"
    )

    # Récupérer les arguments transmis depuis le terminal
    args = parser.parse_args()

    # Exécuter le pipeline
    main(
        experiment_name=args.experiment_name,
        run_training=args.train
    )