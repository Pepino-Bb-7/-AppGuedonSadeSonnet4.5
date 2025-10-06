# Hautbois-Transformer

Application de traitement et génération MIDI pour la voix de Hautbois, utilisant un modèle Transformer PyTorch et des patterns mélodico-rythmiques appris.

## Description

Hautbois-Transformer est un système complet de génération musicale qui :
- **Apprend votre style** à partir de vos compositions MIDI
- **Génère des variations** fidèles à votre écriture
- **Préserve les patterns mélodico-rythmiques** (séquences de 12 notes)
- **Respecte la monophonie** du hautbois
- **Évite les répétitions** excessives

### Approche hybride unique

Le système combine :
1. **Transformer PyTorch** : Génère les mélodies (pitches)
2. **Bibliothèque de patterns** : Extrait les rythmes et phrasés de vos morceaux
3. **Matching intelligent** : Associe chaque mélodie aux patterns rythmiques correspondants de votre style

## Structure du Projet

```
AppGuedonSadeSonnet4.5/
├── config.yaml              # Configuration principale
├── requirements.txt         # Dépendances Python
├── main.py                          # Script principal (pipeline complet)
├── train.py                         # Entraînement Transformer
├── generate_melodic_rhythmic.py     # 🌟 GÉNÉRATEUR PRINCIPAL (recommandé)
├── generate_with_model.py           # Génération Transformer simple
├── generate_hybrid.py               # Génération hybride (patterns 4-8 notes)
├── analyze_rhythms.py               # Analyse des patterns rythmiques
├── check_training.py                # Vérification de l'entraînement
├── src/                             # Modules source
│   ├── config_loader.py    # Chargement configuration
│   ├── ingestion.py        # Ingestion MIDI (symusic)
│   ├── structuration.py    # Structuration (partitura)
│   ├── tokenization.py     # Tokenisation (miditok)
│   ├── context.py          # Résumé contexte multi-voix
│   ├── generator.py        # Génération MIDI (avec Transformer)
│   ├── transformer_model.py # Modèle Transformer PyTorch
│   └── trainer.py          # Module d'entraînement
├── corpus midi/            # Fichiers MIDI source (13 fichiers)
├── data_clean/             # MIDI normalisés
├── analysis/               # Analyses JSON
├── tokens/                 # Tokens et contextes
│   ├── voice_hautbois/     # Tokens voix Hautbois
│   └── context/            # Résumés contexte
├── checkpoints/            # Checkpoints du modèle
└── out/                    # Fichiers MIDI générés
```

## Installation

### Prérequis

- Python >= 3.10
- macOS (Intel ou Apple Silicon)
- Xcode Command Line Tools (pour symusic)

### Installation des dépendances

```bash
# Installer les Command Line Tools (si nécessaire)
xcode-select --install

# Créer un environnement virtuel
python3 -m venv venv
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation Rapide (Recommandé)

### 🌟 Génération avec patterns mélodico-rythmiques

**C'est la méthode recommandée pour obtenir les meilleurs résultats :**

```bash
# Générer des variations de hautbois
python3 generate_melodic_rhythmic.py
```

Ce script :
- Charge le modèle Transformer entraîné
- Extrait 2600+ patterns mélodico-rythmiques de vos 13 morceaux
- Génère 5 segments de 12 mesures (60 mesures au total)
- Utilise des séquences de **12 notes** pour une cohérence maximale
- Sortie : `out/hautbois_melodic_rhythmic.mid`

### Pipeline complet (si besoin de ré-entraîner)

```bash
python main.py --config config.yaml --corpus "corpus midi" --base-dir .
```

### Étapes individuelles

#### 1. Ingestion et normalisation

```bash
python main.py --stage ingestion --corpus "corpus midi"
```

Normalise les fichiers MIDI :
- Unifie TPB (Ticks Per Beat) à 480
- Corrige les overlaps et doublons
- Sortie : `data_clean/*.mid`

#### 2. Structuration

```bash
python main.py --stage structuration
```

Analyse la structure :
- Découpe en mesures
- Identifie les voix
- Crée des fenêtres glissantes (12 mesures, stride 4)
- Sortie : `analysis/*_analysis.json`

#### 3. Tokenisation

```bash
python main.py --stage tokenization
```

Tokenise la voix Hautbois :
- Extrait la piste Hautbois
- Convertit en tokens REMI
- Sortie : `tokens/voice_hautbois/*_tokens.json`

#### 4. Extraction de contexte

```bash
python main.py --stage context
```

Crée des résumés contextuels :
- Analyse toutes les voix sauf Hautbois
- Calcule densité, registre, pitch class histogram
- Sortie : `tokens/context/*_context.json`

#### 5. Génération

```bash
python main.py --stage generation --num-variations 3
```

Génère des variations MIDI :
- Utilise les fichiers normalisés comme templates
- Génère N variations par fichier
- Sortie : `out/*_var1.mid`, `out/*_var2.mid`, etc.

### Génération uniquement

Pour générer rapidement sans refaire tout le pipeline :

```bash
python main.py --generate-only --num-variations 5
```

## Configuration

Le fichier `config.yaml` contient tous les paramètres :

### Paramètres clés

- **dataset.target_voice** : Voix cible (défaut: "Hautbois")
- **dataset.instrument_ranges** : Tessitures par instrument
- **windowing.length_bars** : Longueur des fenêtres (défaut: 12 mesures)
- **windowing.stride_bars** : Pas de glissement (défaut: 4 mesures)
- **inference.max_bars** : Nombre de mesures à générer (défaut: 12)
- **inference.sampling.temperature** : Température d'échantillonnage (défaut: 0.9)

## Corpus MIDI

Le dossier `corpus midi/` contient 13 fichiers MIDI :

- C'est.midi
- Loi&pas.midi
- Parjur.midi
- Peur.midi
- ScEtren.midi
- ScL'ouie.midi
- ScLL.midi
- ScPays.midi
- Suplice.midi
- Volup.midi
- imag.midi
- scHPB.midi
- scrNatur.midi

### Organisation des pistes

Ordre attendu des pistes dans les fichiers MIDI :
1. Voix
2. Hautbois (voix cible)
3. Clarinet en Bb
4. Bass clarinet
5. Bassoon
6. Trumpet in Bb
7. Tenor sax
8. Acoustic bass
9. Drum set

## Logs

Les logs sont écrits dans :
- Console (stdout)
- Fichier `hautbois_transformer.log`

## Exemples d'utilisation

### Générer 5 variations de chaque fichier

```bash
python main.py --generate-only --num-variations 5
```

### Pipeline complet avec corpus personnalisé

```bash
python main.py --corpus "/path/to/midi/files" --base-dir "./output"
```

### Analyser uniquement la structure

```bash
python main.py --stage structuration
```

## Architecture technique

### Modules

1. **ingestion.py** : MIDIIngestion
   - Lecture avec symusic
   - Normalisation TPB
   - Nettoyage overlaps/duplicates

2. **structuration.py** : ScoreStructuration
   - Analyse avec partitura
   - Extraction mesures
   - Création fenêtres glissantes

3. **tokenization.py** : VoiceTokenizer
   - Tokenisation REMI (miditok)
   - Extraction voix cible
   - Conversion tokens ↔ MIDI

4. **context.py** : ContextSummarizer
   - Résumé par beat
   - Profil de registre
   - Histogramme pitch class

5. **generator.py** : MIDIGenerator
   - Génération avec Transformer ou rule-based
   - Sampling avec température et top-p
   - Respect des contraintes de tessiture

6. **transformer_model.py** : Modèles PyTorch
   - TransformerDecoder : Modèle autorégressif
   - ContextConditionedTransformer : Avec contexte
   - Positional encoding et attention causale

7. **trainer.py** : TransformerTrainer
   - Boucle d'entraînement
   - Validation et checkpoints
   - Learning rate scheduling

### Pipeline de données

```
corpus midi/*.midi
    ↓ [ingestion]
data_clean/*.mid
    ↓ [structuration]
analysis/*_analysis.json
    ↓ [tokenization]
tokens/voice_hautbois/*_tokens.json
    ↓ [context]
tokens/context/*_context.json
    ↓ [generation]
out/*_var*.mid
```

## Entraînement du Modèle Transformer

### Configuration optimale pour 13 morceaux

Le modèle actuel a été entraîné avec ces paramètres optimisés :

```bash
python3 train.py --epochs 200 --batch-size 8 --d-model 256 --num-layers 4 --learning-rate 5e-5 --device cpu
```

**Résultats :**
- Train Loss: 1.35
- Val Loss: 3.28
- Meilleur checkpoint: Epoch 103
- Temps: ~1h30 sur CPU

### Préparer les données

Avant d'entraîner, exécuter le pipeline pour créer les tokens :

```bash
python main.py --stage ingestion
python main.py --stage tokenization
```

### Paramètres recommandés

Pour un corpus de **13 morceaux** :
- `--d-model 256` : Modèle plus petit pour éviter l'overfitting
- `--num-layers 4` : 4 couches suffisent
- `--epochs 200` : Entraînement long pour bien apprendre
- `--batch-size 8` : Petit batch pour stabilité
- `--learning-rate 5e-5` : Learning rate bas

Pour un corpus de **50+ morceaux** :
- `--d-model 512` : Modèle plus grand
- `--num-layers 6-8` : Plus de couches
- `--epochs 100` : Moins d'epochs nécessaires
- `--batch-size 16-32` : Batch plus grand

### Génération avec patterns mélodico-rythmiques (Recommandé)

```bash
# Méthode principale - Meilleurs résultats
python3 generate_melodic_rhythmic.py
```

**Caractéristiques :**
- Séquences de **12 notes** (phrases de ~3 mesures)
- Détection de **triolets et quintolets**
- **Monophonie garantie** (pas de notes superposées)
- **Anti-boucles** (max 2 répétitions)
- Matching par **contour mélodique** (ascending, descending, arch, valley)
- Sortie : `out/hautbois_melodic_rhythmic.mid`

### Autres méthodes de génération

```bash
# Génération hybride (patterns 4-8 notes)
python3 generate_hybrid.py

# Génération Transformer simple (sans patterns rythmiques)
python3 generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/C'est.mid" \
    --num-variations 5 \
    --temperature 0.9

# Analyse des patterns rythmiques
python3 analyze_rhythms.py
```

### Paramètres de génération

- `--checkpoint` : Chemin vers le checkpoint du modèle (requis)
- `--template` : Template MIDI spécifique (optionnel)
- `--template-dir` : Dossier de templates (défaut: data_clean)
- `--num-variations` : Nombre de variations (défaut: 3)
- `--num-bars` : Nombre de mesures à générer (défaut: 12)
- `--temperature` : Température d'échantillonnage (défaut: 0.9)
- `--top-p` : Nucleus sampling (défaut: 0.9)
- `--use-context` : Utiliser le contexte
- `--device` : Device (cpu/cuda)

## Architecture du Modèle Transformer

### TransformerDecoder

Modèle autorégressif pour génération MIDI :
- **Architecture** : Decoder-only Transformer
- **Embedding** : Token embedding + positional encoding
- **Attention** : Multi-head self-attention causale
- **Génération** : Autoregressive avec top-k/top-p sampling

### ContextConditionedTransformer

Modèle avec conditionnement contexte multi-voix :
- **Context encoder** : Projection linéaire des features contexte
- **Cross-attention** : Attention entre tokens et contexte
- **Features contexte** : Densité, registre, pitch class histogram

### Paramètres du modèle

```python
vocab_size: ~500-1000  # Dépend du tokenizer
d_model: 512           # Dimension des embeddings
num_layers: 6          # Couches Transformer
num_heads: 8           # Têtes d'attention
dim_feedforward: 2048  # Dimension FFN
dropout: 0.1           # Taux de dropout
max_seq_len: 2048      # Longueur max de séquence
```

## Notes importantes

### Modes de génération

L'application supporte trois modes :

1. **Mélodico-rythmique** (⭐ Recommandé) :
   - Transformer pour les mélodies + Patterns rythmiques appris
   - Séquences de 12 notes copiées de vos morceaux
   - Meilleure fidélité au style original
   - Script : `generate_melodic_rhythmic.py`

2. **Hybride** :
   - Transformer pour les mélodies + Patterns rythmiques (4-8 notes)
   - Bon équilibre cohérence/variété
   - Script : `generate_hybrid.py`

3. **Transformer simple** :
   - Génération neuronale pure
   - Plus créatif mais moins fidèle
   - Script : `generate_with_model.py`

### Amélioration des résultats

Pour obtenir des générations encore plus proches de votre style :

1. **Ajouter plus de morceaux** : 30-50 fichiers MIDI minimum
2. **Ré-entraîner** : Plus de données = meilleur apprentissage
3. **Ajuster la température** : 0.6-0.7 pour plus de conservatisme, 0.9-1.0 pour plus de créativité

### Compatibilité macOS

- Testé sur macOS (Intel et Apple Silicon)
- Nécessite Xcode Command Line Tools pour compiler symusic
- Si problème avec symusic, installer manuellement : `pip install symusic --no-binary symusic`

## Références

- **symusic** : https://yikai-liao.github.io/symusic/
- **partitura** : https://partitura.readthedocs.io/
- **miditok** : https://miditok.readthedocs.io/
- **muspy** : https://hermandong.com/muspy/doc/muspy.html

## Résultats et Performance

### Statistiques du corpus

- **13 morceaux** analysés
- **2604 patterns** mélodico-rythmiques extraits
- **2593 séquences** de 12 notes
- **Durées détectées** : 32nd (28.9%), 16th (24.3%), 8th (10.6%), triolets (12.2%), quintolets (8.2%)

### Qualité de génération

- ✅ **Monophonie** : Aucune note superposée
- ✅ **Rythmes authentiques** : Triolets, quintolets, durées variées
- ✅ **Phrases cohérentes** : Séquences de 12 notes (~3 mesures)
- ✅ **Pas de boucles** : Maximum 2 répétitions d'un motif
- ✅ **Contours mélodiques** : Ascending, descending, arch, valley, wave

### Fichiers générés

- `out/hautbois_melodic_rhythmic.mid` : Génération principale (recommandé)
- `out/hautbois_hybrid.mid` : Génération hybride
- `out/hautbois_conservateur.mid` : Génération conservatrice (température basse)
- `metadata/*.json` : Métadonnées de génération

## Licence

Projet académique - Hautbois-Transformer v1.0

## Auteur

Application développée avec PyTorch, symusic, miditok et partitura.
