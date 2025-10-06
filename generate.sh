#!/bin/bash
# Script simple pour générer des variations MIDI
# Tous les fichiers seront créés dans le dossier 'out/'

CHECKPOINT="checkpoints/best_model.pt"
OUTPUT_DIR="out"

# Vérifier que le checkpoint existe
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Erreur: Checkpoint introuvable: $CHECKPOINT"
    echo "Veuillez d'abord entraîner le modèle avec: python3 train.py"
    exit 1
fi

# Si un template est fourni en argument
if [ $# -gt 0 ]; then
    TEMPLATE="$1"
    NUM_VAR="${2:-3}"  # Par défaut 3 variations
    
    echo "🎵 Génération depuis: $TEMPLATE"
    echo "📊 Nombre de variations: $NUM_VAR"
    echo "📁 Dossier de sortie: $OUTPUT_DIR/"
    echo ""
    
    python3 generate_with_model.py \
        --checkpoint "$CHECKPOINT" \
        --template "$TEMPLATE" \
        --num-variations "$NUM_VAR" \
        --temperature 0.9 \
        --output-dir "$OUTPUT_DIR"
else
    # Générer depuis tous les templates
    echo "🎵 Génération depuis tous les templates du corpus"
    echo "📁 Dossier de sortie: $OUTPUT_DIR/"
    echo ""
    
    for template in data_clean/*.mid; do
        basename=$(basename "$template" .mid)
        echo "  → Génération depuis: $basename.mid"
        
        python3 generate_with_model.py \
            --checkpoint "$CHECKPOINT" \
            --template "$template" \
            --num-variations 2 \
            --temperature 0.9 \
            --output-dir "$OUTPUT_DIR" 2>&1 | grep -E "(Saved|ERROR)" || true
    done
fi

echo ""
echo "✅ Génération terminée !"
echo "📁 Fichiers MIDI générés dans: $OUTPUT_DIR/"
ls -lh "$OUTPUT_DIR"/*.mid 2>/dev/null | wc -l | xargs echo "   Total:"
