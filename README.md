## Déploiement avec Docker

IAmersive est disponible sous la forme d'une application conteneurisée intégrant son environnement Python, ses dépendances et son modèle CamemBERT entraîné.

### Prérequis

- Docker installé et opérationnel.
- Docker Compose pour la construction depuis les sources.
- Machine compatible avec les conteneurs Linux x86_64.
- Espace disque suffisant pour stocker l'image Docker.

Aucune carte graphique NVIDIA ni installation locale de Python n'est nécessaire.

### Architecture de déploiement

L'environnement de déploiement est indépendant de l'environnement d'entraînement.

- L'entraînement utilise PyTorch avec CUDA.
- Le déploiement utilise PyTorch CPU.
- Les dépendances de déploiement sont verrouillées dans `deploy/uv.lock`.
- Le modèle CamemBERT et son tokenizer sont directement intégrés à l'image Docker.

Ce choix facilite la distribution de l'application et évite de télécharger séparément le modèle lors du lancement.

### Construction depuis les sources

Le modèle entraîné doit être disponible dans le dossier `models/camembert_emotion/` avant la construction de l'image.

Depuis la racine du projet :

```bash
docker compose build
```

### Lancement de l'application

```bash
docker compose up -d
```

L'interface Streamlit est accessible à l'adresse :

http://localhost:8501

### Arrêt de l'application

```bash
docker compose down
```

### Consultation des logs

```bash
docker compose logs -f
```

### Exportation de l'image Docker

```bash
docker save -o iamersive-v0.1.0.tar iamersive:0.1.0
```

### Utilisation d'une image préconstruite

L'utilisateur peut récupérer l'archive Docker sans télécharger le code source ni entraîner le modèle.

Importer l'image :

```bash
docker load -i iamersive-v0.1.0.tar
```

Démarrer l'application :

```bash
docker run --rm -p 127.0.0.1:8501:8501 iamersive:0.1.0
```

Accéder à l'application depuis un navigateur :

http://localhost:8501

### Reproductibilité et portabilité

La conteneurisation permet d'isoler l'environnement logiciel et de garantir la disponibilité des dépendances et du modèle entraîné.

L'utilisation exclusive du CPU pour le déploiement réduit les contraintes matérielles et facilite la distribution du MVP.

Les dépendances Python sont verrouillées afin de garantir leur reproductibilité. Les images de base Python et uv utilisent toutefois des tags évolutifs.

### Limites actuelles

- La construction de l'image Docker a été réalisée avec succès.
- L'application est accessible localement et n'est pas hébergée sur Internet.
- Une mise à jour du modèle nécessite la reconstruction de l'image Docker.