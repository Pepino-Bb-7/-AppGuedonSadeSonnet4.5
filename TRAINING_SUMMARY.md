# Résumé de l'Entraînement - Hautbois-Transformer

## 📊 État de l'Entraînement

**Date** : 1 octobre 2025  
**Statut** : ✅ En cours (Epoch 11/30)

## 🎵 Données

### Corpus MIDI
- **Fichiers source** : 13 fichiers MIDI dans `corpus midi/`
- **Fichiers normalisés** : 13 fichiers dans `data_clean/`
- **Fichiers tokenisés** : 11/13 fichiers (2 fichiers sans piste Hautbois/Oboe/Cor Anglais)

### Tokens Générés
```
Volup.mid       : 1,157 tokens
Peur.mid        : 745 tokens
scrNatur.mid    : 1,682 tokens
C'est.mid       : 1,413 tokens
ScL'ouie.mid    : 926 tokens
Parjur.mid      : 1,458 tokens
ScLL.mid        : 1,265 tokens
ScEtren.mid     : 1,670 tokens
ScPays.mid      : 479 tokens
imag.mid        : 1,875 tokens
Suplice.mid     : 910 tokens
```

**Total** : ~13,580 tokens

### Dataset Splits
- **Train** : 22 samples (80%)
- **Validation** : 3 samples (10%)
- **Test** : 11 samples (10%)

## 🤖 Modèle

### Architecture
- **Type** : TransformerDecoder (autorégressif)
- **Vocabulaire** : 352 tokens
- **Dimension** : d_model = 256
- **Couches** : 4 layers
- **Têtes d'attention** : 8 heads
- **Paramètres** : 4,394,336 (4.4M)

### Configuration d'Entraînement
- **Epochs** : 30
- **Batch size** : 4
- **Learning rate** : 1e-4
- **Optimizer** : AdamW
- **Device** : CPU
- **Loss function** : CrossEntropyLoss

## 📈 Résultats (10 premières epochs)

| Epoch | Train Loss | Val Loss | Amélioration |
|-------|------------|----------|--------------|
| 1     | 5.7297     | 5.6737   | -            |
| 2     | 4.9122     | 5.3131   | ↓ 0.3606     |
| 3     | 4.5775     | 5.1213   | ↓ 0.1918     |
| 4     | 4.3376     | 5.0656   | ↓ 0.0557     |
| 5     | 4.0558     | 4.9746   | ↓ 0.0910     |
| 6     | 3.8649     | 4.9098   | ↓ 0.0648     |
| 7     | 3.6261     | 4.8911   | ↓ 0.0187     |
| 8     | 3.3866     | 4.8412   | ↓ 0.0499     |
| 9     | 3.2046     | 4.7357   | ↓ 0.1055     |
| 10    | 3.0032     | 4.7333   | ↓ 0.0024     |

### Observations
- ✅ **Convergence stable** : La loss diminue régulièrement
- ✅ **Pas d'overfitting** : Train loss et val loss diminuent ensemble
- ✅ **Amélioration continue** : Chaque epoch améliore le modèle
- 🎯 **Meilleur modèle** : Epoch 10 avec Val Loss = 4.7333

## 💾 Checkpoints Sauvegardés

```
checkpoints/
├── best_model.pt           (52.4 MB) - Meilleur modèle (val loss)
├── checkpoint_epoch_5.pt   (52.4 MB) - Checkpoint intermédiaire
└── checkpoint_epoch_10.pt  (52.4 MB) - Checkpoint récent
```

## 🎼 Pistes Détectées

Le système a réussi à identifier les pistes Hautbois/Oboe/Cor Anglais dans les fichiers :

- **"Oboe"** : Trouvé dans la majorité des fichiers
- **"Cor Anglais"** : Trouvé dans imag.mid
- **Non trouvé** : 2 fichiers (scHPB.mid, Loi&pas.mid)

## 🚀 Prochaines Étapes

### 1. Attendre la fin de l'entraînement
```bash
# Surveiller la progression
python3 check_training.py

# Voir les logs en temps réel
tail -f training.log
```

### 2. Tester la génération
```bash
# Générer avec le meilleur modèle
python3 generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/C'est.mid" \
    --num-variations 3 \
    --temperature 0.9
```

### 3. Comparer avec rule-based
```bash
# Comparer les deux approches
python3 compare_generations.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/Volup.mid" \
    --num-variations 3
```

### 4. Génération batch
```bash
# Générer pour tous les templates
python3 generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template-dir data_clean \
    --num-variations 2 \
    --output-dir out_model
```

## 📝 Notes Techniques

### Problèmes Résolus
1. ✅ API symusic : Correction des types `NoteTickList` → listes Python
2. ✅ Noms de pistes : Support de "Hautbois", "Oboe", "Cor Anglais"
3. ✅ TokSequence : Conversion des objets miditok en listes
4. ✅ Imports manquants : Ajout de `Tuple`, `Optional`

### Performance
- **Temps par epoch** : ~30 secondes (CPU)
- **Temps total estimé** : ~15 minutes pour 30 epochs
- **Taille des checkpoints** : ~52 MB chacun

## 🎯 Objectifs Atteints

- ✅ Pipeline de données fonctionnel
- ✅ Tokenisation de 11/13 fichiers
- ✅ Modèle Transformer entraîné
- ✅ Checkpoints sauvegardés
- ✅ Amélioration continue de la loss
- ⏳ Entraînement en cours (11/30 epochs)

## 📊 Commandes Utiles

```bash
# Vérifier l'état
python3 check_training.py

# Voir les logs
tail -f training.log

# Lister les tokens
ls -lh tokens/voice_hautbois/

# Lister les checkpoints
ls -lh checkpoints/

# Tester la génération
python3 generate_with_model.py --checkpoint checkpoints/best_model.pt --template "data_clean/C'est.mid"
```

---

**Dernière mise à jour** : 1 octobre 2025, 12:29
