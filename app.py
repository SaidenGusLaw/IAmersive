import streamlit as st

from src.inference import EmotionClassifier
from src.pipeline import analyze_text, reconstruct_text
from src.rendering import (
    render_colored_text,
    render_emotion_legend
)


# Configurer la page de l'application
st.set_page_config(
    page_title="IAmersive",
    page_icon="📖",
    layout="wide"
)


# Charger le classificateur et le conserver en mémoire
@st.cache_resource
def load_classifier():
    return EmotionClassifier()


# Initialiser les variables de session
if "segments" not in st.session_state:
    st.session_state.segments = None

if "analyzed_text" not in st.session_state:
    st.session_state.analyzed_text = None


# Afficher le titre de l'application
st.title("📖 IAmersive")

# Présenter le principe de l'application
st.markdown(
    "Lecture immersive enrichie par "
    "la classification émotionnelle des dialogues."
)


# Initialiser le modèle de classification émotionnelle
with st.spinner("Chargement de CamemBERT..."):
    classifier = load_classifier()


# Afficher le statut du modèle
st.sidebar.header("Bienvenue !")

st.sidebar.success("Le classifieur est prêt à l'emploi.")

st.sidebar.write(
    f"Périphérique utilisé : {classifier.device}"
)


# Permettre l'importation d'un fichier texte
uploaded_file = st.file_uploader(
    "Importer un chapitre",
    type=["txt"],
    accept_multiple_files=False
)


# Réinitialiser la session si aucun fichier n'est importé
if uploaded_file is None:
    st.session_state.segments = None
    st.session_state.analyzed_text = None

else:

    try:
        # Décoder le contenu du fichier
        text = uploaded_file.getvalue().decode("utf-8-sig")

    except UnicodeDecodeError:
        # Réinitialiser les résultats en cas de fichier invalide
        st.session_state.segments = None
        st.session_state.analyzed_text = None

        st.error(
            "Impossible de lire ce fichier. "
            "Veuillez utiliser un fichier encodé en UTF-8."
        )

    else:

        # Réinitialiser les résultats si le chapitre change
        if st.session_state.analyzed_text != text:
            st.session_state.segments = None
            st.session_state.analyzed_text = None

        # Vérifier que le fichier contient du texte
        if not text.strip():
            st.warning("Le fichier importé est vide.")

        else:
            st.success("Chapitre importé avec succès.")

            # Afficher les informations du chapitre
            st.subheader(uploaded_file.name)

            # Afficher le texte original
            st.text_area(
                "Aperçu du chapitre",
                value=text,
                height=300,
                disabled=True
            )

            # Déclencher l'analyse du chapitre
            if st.button(
                "Analyser le chapitre",
                type="primary"
            ):

                with st.spinner(
                    "Analyse émotionnelle en cours..."
                ):
                    segments = analyze_text(text, classifier)

                # Vérifier la conservation du texte original
                if reconstruct_text(segments) != text:

                    st.session_state.segments = None
                    st.session_state.analyzed_text = None

                    st.error(
                        "Erreur lors de la reconstruction du texte."
                    )

                else:
                    # Conserver les résultats dans la session
                    st.session_state.segments = segments
                    st.session_state.analyzed_text = text

            # Afficher les résultats enregistrés dans la session
            if st.session_state.segments is not None:

                segments = st.session_state.segments

                # Récupérer les dialogues classifiés
                dialogues = [
                    segment for segment in segments
                    if segment["type"] == "dialogue"
                    and "emotion" in segment
                ]

                st.success("Analyse terminée.")

                # Afficher les indicateurs
                col1, col2 = st.columns(2)

                col1.metric(
                    "Segments détectés",
                    len(segments)
                )

                col2.metric(
                    "Dialogues classifiés",
                    len(dialogues)
                )

                # Afficher la zone de lecture
                st.subheader("Lecture immersive")

                # Afficher la légende
                st.markdown(
                    render_emotion_legend(),
                    unsafe_allow_html=True
                )

                # Afficher le chapitre colorisé
                st.markdown(
                    render_colored_text(segments),
                    unsafe_allow_html=True
                )

                # Gérer l'absence de dialogues
                if not dialogues:
                    st.info(
                        "Aucun dialogue classifiable détecté."
                    )