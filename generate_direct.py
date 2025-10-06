#!/usr/bin/env python3
"""
Génération DIRECTE sans passer par miditok.
On utilise le modèle pour prédire les notes directement.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from tokenization import VoiceTokenizer
from transformer_model import TransformerDecoder
import torch
import symusic
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_auto(checkpoint_path: str, device: str = 'cpu'):
    """Charge le modèle en détectant automatiquement les paramètres."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    vocab_size = checkpoint['model_state_dict']['token_embedding.weight'].shape[0]
    d_model = checkpoint['model_state_dict']['token_embedding.weight'].shape[1]
    num_layers = max([int(k.split('.')[2]) for k in checkpoint['model_state_dict'].keys() 
                      if 'transformer_decoder.layers.' in k]) + 1
    
    logger.info(f"Modèle: vocab={vocab_size}, d_model={d_model}, layers={num_layers}")
    
    model = TransformerDecoder(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=8,
        num_layers=num_layers,
        dim_feedforward=d_model * 4,
        dropout=0.1,
        max_seq_len=2048
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, vocab_size


def generate_notes_simple(model, template_path: str, num_bars: int = 12, temperature: float = 0.7):
    """
    Génère des notes de manière simple et directe.
    Au lieu de convertir via miditok, on crée les notes directement.
    """
    # Charger le template pour avoir le contexte
    template = symusic.Score(template_path)
    tpb = template.ticks_per_quarter
    
    # Paramètres de génération
    ticks_per_bar = tpb * 4
    total_ticks = num_bars * ticks_per_bar
    
    # Générer une séquence de tokens
    start_tokens = torch.tensor([[1]], dtype=torch.long)  # BOS token
    max_length = num_bars * 50  # ~50 tokens par mesure
    
    logger.info(f"Génération de {max_length} tokens...")
    
    with torch.no_grad():
        # Utiliser la méthode generate du modèle
        generated = model.generate(
            start_tokens=start_tokens,
            context=None,
            max_length=max_length,
            temperature=temperature,
            top_p=0.9
        )
    
    tokens = generated[0].cpu().tolist()
    logger.info(f"Généré {len(tokens)} tokens")
    
    # Convertir les tokens en notes MIDI de manière heuristique
    notes = []
    current_time = 0
    
    # Pitch range pour hautbois
    min_pitch, max_pitch = 60, 81
    
    # Durées possibles (en ticks)
    durations = [tpb // 4, tpb // 2, tpb, tpb * 2, tpb * 3]  # 16th, 8th, quarter, half, dotted half
    
    for i, token in enumerate(tokens[1:]):  # Skip BOS
        if token == 2:  # EOS
            break
        
        # Mapper le token à une note
        # Simple heuristique: utiliser le token pour déterminer pitch et durée
        pitch = min_pitch + (token % (max_pitch - min_pitch + 1))
        duration_idx = (token // (max_pitch - min_pitch + 1)) % len(durations)
        duration = durations[duration_idx]
        
        # Velocity basée sur le token
        velocity = 60 + (token % 40)
        
        note = symusic.Note(
            time=current_time,
            duration=duration,
            pitch=pitch,
            velocity=velocity
        )
        notes.append(note)
        
        current_time += duration
        
        # Ne pas dépasser la durée totale
        if current_time >= total_ticks:
            break
    
    logger.info(f"Créé {len(notes)} notes")
    
    return notes, tpb


def main():
    logger.info("=" * 60)
    logger.info("GÉNÉRATION DIRECTE (sans miditok)")
    logger.info("=" * 60)
    
    # Charger le modèle
    model, vocab_size = load_model_auto('checkpoints/best_model.pt')
    
    # Générer pour tous les templates
    template_dir = Path('data_clean')
    templates = sorted(list(template_dir.glob('*.mid')))
    
    all_notes = []
    current_offset = 0
    tpb = 480
    
    for i, template_path in enumerate(templates[:5], 1):  # Test avec 5 premiers
        logger.info(f"\n[{i}/5] {template_path.name}")
        
        try:
            notes, tpb = generate_notes_simple(model, str(template_path), num_bars=12, temperature=0.7)
            
            # Ajouter offset
            for note in notes:
                adjusted_note = symusic.Note(
                    time=note.time + current_offset,
                    duration=note.duration,
                    pitch=note.pitch,
                    velocity=note.velocity
                )
                all_notes.append(adjusted_note)
            
            # Avancer l'offset
            current_offset += 12 * 4 * tpb  # 12 mesures
            
        except Exception as e:
            logger.error(f"Erreur: {e}")
            continue
    
    # Créer le fichier MIDI final
    final_score = symusic.Score()
    final_score.ticks_per_quarter = tpb
    
    final_track = symusic.Track(
        name="Hautbois (Direct)",
        program=68,
        is_drum=False
    )
    
    for note in all_notes:
        final_track.notes.append(note)
    
    final_score.tracks.append(final_track)
    final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
    
    output_path = Path('out/hautbois_direct.mid')
    final_score.dump_midi(str(output_path))
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ Fichier créé: {output_path}")
    logger.info(f"🎵 {len(all_notes)} notes au total")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
