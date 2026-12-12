
# Utiliser une image Linux légère avec Python 3.11
FROM python:3.11-slim

# Installer uv depuis son image officielle
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Définir le répertoire de travail dans le conteneur
WORKDIR /app

# Configurer l'environnement Python
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV UV_PYTHON_DOWNLOADS=0
ENV PATH="/app/.venv/bin:$PATH"

# Copier les fichiers de dépendances spécifiques au CPU
COPY deploy/pyproject.toml deploy/uv.lock ./

# Installer les dépendances de déploiement
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Copier le code nécessaire à l'application
COPY src/ ./src/
COPY app.py ./

# Intégrer le modèle CamemBERT et son tokenizer
COPY models/camembert_emotion/ ./models/camembert_emotion/

# Déclarer le port utilisé par Streamlit
EXPOSE 8501

# Démarrer l'application
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
