#!/usr/bin/env python3
"""
Génération conservatrice (proche du style original).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from generate_hautbois_complet import *

if __name__ == '__main__':
    # Modifier la température pour être plus conservateur
    import argparse
    
    logger.info("=" * 60)
    logger.info("GÉNÉRATION HAUTBOIS - MODE CONSERVATEUR")
    logger.info("Température réduite pour rester proche du style original")
    logger.info("=" * 60)
    
    config = load_config('config.yaml')
    
    # FORCER température basse
    config['inference']['sampling']['temperature'] = 0.6  # Plus conservateur
    config['inference']['sampling']['top_p'] = 0.85
    
    device = 'cpu'
    checkpoint_path = 'checkpoints/best_model.pt'
    
    tokenizer = VoiceTokenizer(config)
    vocab_size = tokenizer.get_vocab_size()
    
    model = load_model(checkpoint_path, vocab_size, device)
    generator = MIDIGenerator(config, tokenizer, model, device)
    
    # Générer pour TOUS les templates
    template_dir = Path('data_clean')
    templates = sorted(list(template_dir.glob('*.mid')))  # TOUS les fichiers
    
    logger.info(f"\n📁 Génération avec TOUS les {len(templates)} templates")
    logger.info(f"🌡️ Température: 0.6 (conservateur)")
    logger.info(f"📏 12 mesures par template → ~{len(templates) * 12} mesures au total")
    
    hautbois_tracks = []
    
    for i, template_path in enumerate(templates, 1):
        logger.info(f"\n[{i}/{len(templates)}] {template_path.name}")
        try:
            track = generate_hautbois_from_template(generator, str(template_path), num_bars=12)
            if track is not None:
                hautbois_tracks.append(track)
        except Exception as e:
            logger.error(f"  ❌ Erreur: {e}")
    
    final_score = concatenate_tracks(hautbois_tracks)
    output_path = Path('out/hautbois_conservateur.mid')
    final_score.dump_midi(str(output_path))
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ Fichier créé: {output_path}")
    logger.info(f"🎵 {len(hautbois_tracks)} segments, {len(final_score.tracks[0].notes)} notes")
    logger.info("🎼 Comparez avec hautbois_complet.mid (temp=0.9)")
    logger.info("=" * 60)
