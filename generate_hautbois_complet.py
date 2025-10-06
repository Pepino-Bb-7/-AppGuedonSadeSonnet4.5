#!/usr/bin/env python3
"""
Script pour générer une partition complète de hautbois
en assemblant plusieurs morceaux bout à bout.
"""
import sys
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from tokenization import VoiceTokenizer
from transformer_model import TransformerDecoder
from generator import MIDIGenerator
import torch
import symusic

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model(checkpoint_path: str, vocab_size: int, device: str = 'cpu'):
    """Charge le modèle depuis un checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get actual parameters from checkpoint
    actual_vocab_size = checkpoint['model_state_dict']['token_embedding.weight'].shape[0]
    d_model = checkpoint['model_state_dict']['token_embedding.weight'].shape[1]
    
    # Detect number of layers
    num_layers = 0
    for key in checkpoint['model_state_dict'].keys():
        if 'transformer_decoder.layers.' in key:
            layer_num = int(key.split('.')[2])
            num_layers = max(num_layers, layer_num + 1)
    
    logger.info(f"Checkpoint: vocab_size={actual_vocab_size}, d_model={d_model}, num_layers={num_layers}")
    
    model = TransformerDecoder(
        vocab_size=actual_vocab_size,
        d_model=d_model,
        nhead=8,
        num_layers=num_layers,
        dim_feedforward=d_model * 4,
        dropout=0.1,
        max_seq_len=2048
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"Modèle chargé depuis {checkpoint_path}")
    return model


def generate_hautbois_from_template(generator, template_path: str, num_bars: int = 12):
    """Génère uniquement la piste hautbois depuis un template."""
    logger.info(f"Génération depuis {template_path} ({num_bars} mesures)")
    
    # Charger le template
    template = symusic.Score(template_path)
    
    # Trouver la piste hautbois
    target_patterns = ['hautbois', 'oboe', 'cor anglais']
    target_idx = None
    
    for idx, track in enumerate(template.tracks):
        track_name_lower = track.name.lower().strip()
        for pattern in target_patterns:
            if pattern in track_name_lower:
                target_idx = idx
                logger.info(f"  Piste trouvée: '{track.name}' (index {idx})")
                break
        if target_idx is not None:
            break
    
    if target_idx is None:
        logger.warning(f"  Aucune piste hautbois trouvée dans {template_path}")
        return None
    
    # Générer SEULEMENT les notes (pas tout le score)
    tpb = template.ticks_per_quarter
    ticks_per_bar = tpb * 4
    end_time = num_bars * ticks_per_bar
    
    # Appeler directement la génération de notes
    generated_notes = generator._generate_notes(
        template,
        target_idx,
        0,
        end_time,
        tpb
    )
    
    # Créer une nouvelle piste avec seulement ces notes
    hautbois_track = symusic.Track(
        name="Hautbois (Généré)",
        program=68,  # Oboe
        is_drum=False
    )
    
    # Ajouter les notes générées
    for note in generated_notes:
        hautbois_track.notes.append(note)
    
    logger.info(f"  → {len(hautbois_track.notes)} notes générées")
    
    return hautbois_track


def concatenate_tracks(tracks, tpb: int = 480):
    """Concatène plusieurs pistes bout à bout."""
    logger.info(f"Assemblage de {len(tracks)} segments...")
    
    # Créer un nouveau score avec une seule piste
    final_score = symusic.Score()
    final_score.ticks_per_quarter = tpb
    
    # Créer la piste finale
    final_track = symusic.Track(
        name="Hautbois (Généré)",
        program=68,  # Oboe
        is_drum=False
    )
    
    current_time = 0
    bars_per_segment = 12
    ticks_per_bar = tpb * 4  # Assume 4/4 time
    segment_duration = bars_per_segment * ticks_per_bar  # 12 mesures en ticks
    
    for i, track in enumerate(tracks):
        if track is None:
            continue
            
        logger.info(f"  Segment {i+1}: {len(track.notes)} notes, offset={current_time} ticks ({current_time/tpb:.1f} beats)")
        
        # Ajouter les notes avec décalage temporel
        for note in track.notes:
            new_note = symusic.Note(
                time=note.time + current_time,
                duration=note.duration,
                pitch=note.pitch,
                velocity=note.velocity
            )
            final_track.notes.append(new_note)
        
        # Avancer d'une durée fixe (12 mesures) pour le prochain segment
        current_time += segment_duration
    
    final_score.tracks.append(final_track)
    
    # Ajouter un tempo par défaut
    final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
    
    total_duration_beats = current_time / tpb
    total_duration_bars = total_duration_beats / 4
    logger.info(f"✅ Assemblage terminé: {len(final_track.notes)} notes, {total_duration_bars:.0f} mesures")
    
    return final_score


def main():
    logger.info("=" * 60)
    logger.info("GÉNÉRATION HAUTBOIS COMPLET")
    logger.info("=" * 60)
    
    # Configuration
    config = load_config('config.yaml')
    device = 'cpu'
    checkpoint_path = 'checkpoints/best_model.pt'
    
    # Initialiser tokenizer et modèle
    tokenizer = VoiceTokenizer(config)
    vocab_size = tokenizer.get_vocab_size()
    logger.info(f"Vocabulaire: {vocab_size} tokens")
    
    model = load_model(checkpoint_path, vocab_size, device)
    
    # Initialiser générateur
    generator = MIDIGenerator(config, tokenizer, model, device)
    
    # Liste des templates à utiliser
    template_dir = Path('data_clean')
    templates = sorted(list(template_dir.glob('*.mid')))
    
    logger.info(f"\n📁 {len(templates)} templates trouvés")
    
    # Générer pour chaque template (12 mesures chacun)
    hautbois_tracks = []
    
    for i, template_path in enumerate(templates, 1):
        logger.info(f"\n[{i}/{len(templates)}] {template_path.name}")
        
        try:
            track = generate_hautbois_from_template(generator, str(template_path), num_bars=12)
            if track is not None:
                hautbois_tracks.append(track)
        except Exception as e:
            logger.error(f"  ❌ Erreur: {e}")
            continue
    
    # Assembler tous les segments
    logger.info("\n" + "=" * 60)
    logger.info("ASSEMBLAGE FINAL")
    logger.info("=" * 60)
    
    final_score = concatenate_tracks(hautbois_tracks)
    
    # Sauvegarder
    output_path = Path('out/hautbois_complet.mid')
    output_path.parent.mkdir(exist_ok=True)
    
    final_score.dump_midi(str(output_path))
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ TERMINÉ !")
    logger.info(f"📁 Fichier créé: {output_path}")
    logger.info(f"🎵 {len(hautbois_tracks)} segments assemblés")
    logger.info(f"🎼 {len(final_score.tracks[0].notes)} notes au total")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
