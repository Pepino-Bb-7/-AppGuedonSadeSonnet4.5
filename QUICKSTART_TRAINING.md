# Guide Rapide : Entraînement et Génération avec Transformer

## Workflow Complet

### 1. Préparer les données (une seule fois)

```bash
# Activer l'environnement virtuel
source venv/bin/activate

# Exécuter le pipeline de préparation
python main.py --stage ingestion --corpus "corpus midi"
python main.py --stage tokenization
python main.py --stage context
```

Cela créera :
- `data_clean/` : MIDI normalisés
- `tokens/voice_hautbois/` : Tokens de la voix Hautbois
- `tokens/context/` : Résumés contexte multi-voix

### 2. Entraîner le modèle

#### Option A : Entraînement basique (recommandé pour débuter)

```bash
python train.py \
    --epochs 50 \
    --batch-size 16 \
    --d-model 256 \
    --num-layers 4 \
    --learning-rate 1e-4
```

#### Option B : Entraînement avancé avec contexte

```bash
python train.py \
    --epochs 100 \
    --batch-size 32 \
    --d-model 512 \
    --num-layers 6 \
    --num-heads 8 \
    --use-context \
    --learning-rate 5e-5 \
    --device cuda  # Si GPU disponible
```

#### Option C : Entraînement sur CPU (plus lent mais fonctionne partout)

```bash
python train.py \
    --epochs 30 \
    --batch-size 8 \
    --d-model 256 \
    --num-layers 3 \
    --device cpu
```

### 3. Surveiller l'entraînement

Les logs sont écrits dans :
- Console : Progression en temps réel
- `training.log` : Log complet
- `checkpoints/` : Modèles sauvegardés

Checkpoints sauvegardés :
- `best_model.pt` : Meilleur modèle (validation loss)
- `checkpoint_epoch_N.pt` : Checkpoint tous les 5 epochs

### 4. Générer avec le modèle entraîné

#### Génération depuis un template spécifique

```bash
python generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/C'est.mid" \
    --num-variations 5 \
    --temperature 0.9 \
    --output-dir out_model
```

#### Génération batch (tous les templates)

```bash
python generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template-dir data_clean \
    --num-variations 3 \
    --temperature 0.85 \
    --top-p 0.9
```

#### Génération avec contexte (si entraîné avec --use-context)

```bash
python generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --use-context \
    --temperature 0.8 \
    --num-variations 5
```

## Paramètres Importants

### Température (temperature)

- **0.5-0.7** : Génération conservatrice, proche du corpus
- **0.8-0.9** : Équilibre créativité/cohérence (recommandé)
- **1.0-1.2** : Génération plus créative/imprévisible
- **>1.5** : Très aléatoire, peut perdre cohérence

### Top-p (nucleus sampling)

- **0.8** : Conservateur
- **0.9** : Équilibré (recommandé)
- **0.95** : Plus de diversité

### Taille du modèle

**Petit modèle** (rapide, CPU-friendly) :
```bash
--d-model 256 --num-layers 3 --num-heads 4
```

**Modèle moyen** (recommandé) :
```bash
--d-model 512 --num-layers 6 --num-heads 8
```

**Grand modèle** (GPU requis) :
```bash
--d-model 768 --num-layers 12 --num-heads 12
```

## Résolution de Problèmes

### Erreur : Out of Memory (OOM)

Réduire :
- `--batch-size` (essayer 8, 4, ou 2)
- `--d-model` (essayer 256 ou 128)
- `--num-layers` (essayer 3 ou 4)

### Entraînement trop lent

- Utiliser GPU si disponible : `--device cuda`
- Réduire `--batch-size` et `--d-model`
- Réduire nombre d'epochs

### Génération incohérente

- Réduire `--temperature` (essayer 0.7-0.8)
- Réduire `--top-p` (essayer 0.85)
- Entraîner plus longtemps (plus d'epochs)

### Génération trop répétitive

- Augmenter `--temperature` (essayer 0.95-1.0)
- Augmenter `--top-p` (essayer 0.95)
- Vérifier que le modèle n'est pas en overfitting

## Workflow Recommandé

### Pour débuter (CPU, petit corpus)

```bash
# 1. Préparer données
python main.py --stage ingestion
python main.py --stage tokenization

# 2. Entraîner petit modèle
python train.py --epochs 30 --batch-size 8 --d-model 256 --num-layers 3

# 3. Générer
python generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --num-variations 3
```

### Pour production (GPU, corpus complet)

```bash
# 1. Préparer données avec contexte
python main.py --stage ingestion
python main.py --stage tokenization
python main.py --stage context

# 2. Entraîner grand modèle avec contexte
python train.py \
    --epochs 100 \
    --batch-size 32 \
    --d-model 512 \
    --num-layers 6 \
    --use-context \
    --device cuda

# 3. Générer avec contexte
python generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --use-context \
    --temperature 0.85 \
    --num-variations 5
```

## Vérifier les Résultats

Les fichiers MIDI générés sont dans `out/` ou `out_model/`.

Écouter les résultats avec :
- MuseScore
- GarageBand
- Logic Pro
- Ou tout lecteur MIDI

Comparer :
- Génération rule-based : `out/`
- Génération Transformer : `out_model/`

## Métriques de Qualité

Pendant l'entraînement, surveiller :
- **Train Loss** : Doit diminuer régulièrement
- **Val Loss** : Doit diminuer (si augmente = overfitting)
- **Écart Train/Val** : Si trop grand = overfitting

Bon entraînement :
```
Epoch 1  - Train: 4.5, Val: 4.6
Epoch 10 - Train: 3.2, Val: 3.3
Epoch 20 - Train: 2.5, Val: 2.6
Epoch 50 - Train: 1.8, Val: 2.0
```

Overfitting :
```
Epoch 1  - Train: 4.5, Val: 4.6
Epoch 10 - Train: 3.2, Val: 3.3
Epoch 20 - Train: 1.5, Val: 3.5  ⚠️ Val loss augmente
Epoch 50 - Train: 0.5, Val: 4.2  ⚠️ Grand écart
```

## Conseils

1. **Commencer petit** : Entraîner d'abord un petit modèle pour vérifier que tout fonctionne
2. **Sauvegarder régulièrement** : Les checkpoints sont automatiques tous les 5 epochs
3. **Expérimenter** : Tester différentes températures et top-p
4. **Comparer** : Générer plusieurs variations et garder les meilleures
5. **Patience** : Un bon modèle nécessite 50-100 epochs

## Support

Pour plus d'informations, voir :
- `README.md` : Documentation complète
- `config.yaml` : Configuration détaillée
- Logs : `training.log` et `hautbois_transformer.log`
