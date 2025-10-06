# Guide de Génération MIDI - Hautbois-Transformer

## 📁 Organisation des Fichiers

### Dossier `out/` - Fichiers MIDI uniquement
```
out/
├── C'est_var1.mid
├── C'est_var2.mid
├── Volup_var1.mid
├── Volup_var2.mid
├── Peur_var1.mid
├── ScLL_var1.mid
├── imag_var1.mid
└── ScEtren_var1.mid
```
**✅ Contient UNIQUEMENT les fichiers MIDI générés**

### Dossier `metadata/` - Métadonnées JSON
```
metadata/
├── C'est_var1.json
├── C'est_var2.json
└── ...
```
**📝 Contient les informations sur chaque génération (template, epoch, paramètres)**

## 🎵 Générer des Variations

### Méthode 1 : Depuis un template spécifique

```bash
python3 generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/C'est.mid" \
    --num-variations 3 \
    --temperature 0.9
```

**Résultat** : 
- 3 fichiers MIDI dans `out/` : `C'est_var1.mid`, `C'est_var2.mid`, `C'est_var3.mid`
- 3 fichiers JSON dans `metadata/` : `C'est_var1.json`, etc.

### Méthode 2 : Script simplifié

```bash
# Générer 3 variations depuis un template
./generate.sh "data_clean/Volup.mid" 3

# Générer depuis tous les templates (2 variations chacun)
./generate.sh
```

### Méthode 3 : Génération batch

```bash
# Générer 1 variation de chaque fichier du corpus
for file in data_clean/*.mid; do
    python3 generate_with_model.py \
        --checkpoint checkpoints/best_model.pt \
        --template "$file" \
        --num-variations 1
done
```

## ⚙️ Paramètres de Génération

### Temperature (--temperature)
Contrôle la créativité de la génération :
- **0.7** : Conservateur, proche du style appris
- **0.9** : Équilibré (recommandé) ✅
- **1.1** : Plus créatif et varié
- **1.5** : Très expérimental

```bash
# Génération conservatrice
python3 generate_with_model.py --checkpoint checkpoints/best_model.pt \
    --template "data_clean/Peur.mid" --temperature 0.7

# Génération créative
python3 generate_with_model.py --checkpoint checkpoints/best_model.pt \
    --template "data_clean/Peur.mid" --temperature 1.1
```

### Top-p (--top-p)
Nucleus sampling (défaut: 0.9) :
- **0.8** : Plus déterministe
- **0.9** : Équilibré ✅
- **0.95** : Plus de diversité

### Nombre de mesures (--num-bars)
Longueur de la génération (défaut: 12 mesures) :
```bash
python3 generate_with_model.py --checkpoint checkpoints/best_model.pt \
    --template "data_clean/ScLL.mid" --num-bars 16
```

## 📊 Vérifier les Générations

### Lister les fichiers générés
```bash
# Fichiers MIDI
ls -lh out/*.mid

# Métadonnées
ls -lh metadata/*.json

# Compter
echo "MIDI: $(ls out/*.mid | wc -l) fichiers"
echo "JSON: $(ls metadata/*.json | wc -l) fichiers"
```

### Voir les métadonnées d'une génération
```bash
cat metadata/C\'est_var1.json
```

Exemple de contenu :
```json
{
  "template": "data_clean/C'est.mid",
  "variation": 1,
  "target_voice": "Hautbois",
  "num_bars": 12
}
```

## 🎼 Écouter les Générations

### macOS
```bash
# Ouvrir avec l'application par défaut
open out/C\'est_var1.mid

# Ouvrir avec GarageBand
open -a GarageBand out/C\'est_var1.mid

# Ouvrir avec Logic Pro
open -a "Logic Pro" out/C\'est_var1.mid
```

### Lecteurs MIDI recommandés
- **MuseScore** (gratuit, multi-plateforme)
- **GarageBand** (macOS)
- **Logic Pro** (macOS)
- **Synthesia** (apprentissage piano)

## 🔄 Comparer les Approches

Pour comparer génération rule-based vs Transformer :

```bash
python3 compare_generations.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/Volup.mid" \
    --num-variations 3
```

**Résultat** :
- `out/rule_based/Volup_var*.mid` - Génération algorithmique
- `out/transformer/Volup_var*.mid` - Génération neuronale

## 🧹 Nettoyer les Générations

```bash
# Supprimer toutes les générations
rm out/*.mid
rm metadata/*.json

# Supprimer seulement les variations d'un template
rm out/C\'est_var*.mid
rm metadata/C\'est_var*.json
```

## 📝 Bonnes Pratiques

1. **Tester différentes températures** : Commencer à 0.9, puis ajuster
2. **Générer plusieurs variations** : Au moins 3-5 pour avoir du choix
3. **Garder les métadonnées** : Utile pour savoir quels paramètres ont bien fonctionné
4. **Organiser par template** : Créer des sous-dossiers si beaucoup de générations

## 🎯 Exemples d'Utilisation

### Cas 1 : Exploration créative
```bash
# Générer 5 variations très différentes
python3 generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/imag.mid" \
    --num-variations 5 \
    --temperature 1.2
```

### Cas 2 : Variations subtiles
```bash
# Générer 3 variations proches du style original
python3 generate_with_model.py \
    --checkpoint checkpoints/best_model.pt \
    --template "data_clean/Volup.mid" \
    --num-variations 3 \
    --temperature 0.75
```

### Cas 3 : Production batch
```bash
# Générer 2 variations de chaque template
for template in data_clean/*.mid; do
    echo "Génération depuis: $(basename $template)"
    python3 generate_with_model.py \
        --checkpoint checkpoints/best_model.pt \
        --template "$template" \
        --num-variations 2 \
        --temperature 0.9
done
```

## ⚠️ Important

- ✅ **Fichiers MIDI** → Toujours dans `out/`
- ✅ **Fichiers JSON** → Toujours dans `metadata/`
- ❌ **Ne jamais** mettre de JSON dans `out/`
- ✅ Les deux dossiers sont synchronisés (même noms de fichiers)

## 🚀 Workflow Recommandé

1. **Choisir un template** du corpus (`data_clean/`)
2. **Générer 3-5 variations** avec température 0.9
3. **Écouter** les résultats
4. **Ajuster** la température si nécessaire
5. **Régénérer** avec les meilleurs paramètres
6. **Garder** les meilleures variations

---

**Dernière mise à jour** : 1 octobre 2025
