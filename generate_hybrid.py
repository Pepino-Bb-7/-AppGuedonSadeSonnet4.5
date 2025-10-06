#!/usr/bin/env python3
"""
Générateur HYBRIDE : Transformer (pitches) + Patterns rythmiques appris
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
import json
import logging
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_auto(checkpoint_path: str, device: str = 'cpu'):
    """Charge le modèle automatiquement."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    vocab_size = checkpoint['model_state_dict']['token_embedding.weight'].shape[0]
    d_model = checkpoint['model_state_dict']['token_embedding.weight'].shape[1]
    num_layers = max([int(k.split('.')[2]) for k in checkpoint['model_state_dict'].keys() 
                      if 'transformer_decoder.layers.' in k]) + 1
    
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
    
    logger.info(f"Modèle chargé: vocab={vocab_size}, d_model={d_model}, layers={num_layers}")
    return model


def analyze_rhythms_advanced(midi_path: str):
    """Analyse avancée incluant triolets et quintolets."""
    score = symusic.Score(midi_path)
    tpb = score.ticks_per_quarter
    
    # Trouver la piste hautbois
    target_track = None
    for track in score.tracks:
        if any(p in track.name.lower() for p in ['oboe', 'hautbois', 'cor anglais']):
            target_track = track
            break
    
    if not target_track or len(target_track.notes) == 0:
        return []
    
    notes_sorted = sorted(target_track.notes, key=lambda n: n.time)
    
    rhythm_sequence = []
    
    for i in range(len(notes_sorted) - 1):
        note = notes_sorted[i]
        next_note = notes_sorted[i + 1]
        
        duration_beats = note.duration / tpb
        interval_beats = (next_note.time - note.time) / tpb
        
        # Quantifier avec détection de triolets/quintolets
        duration_type = quantize_with_tuplets(duration_beats)
        
        rhythm_sequence.append({
            'duration': duration_type,
            'interval': interval_beats,
            'duration_ticks': note.duration
        })
    
    return rhythm_sequence


def quantize_with_tuplets(duration_beats: float) -> str:
    """Quantifie avec support des triolets et quintolets."""
    # Valeurs standards
    standard = {
        0.125: '32nd',
        0.25: '16th',
        0.5: '8th',
        1.0: 'quarter',
        2.0: 'half',
        3.0: 'dotted-half',
        4.0: 'whole'
    }
    
    # Triolets (division par 3)
    triplets = {
        1/6: 'triplet-8th',      # Croche de triolet
        1/3: 'triplet-quarter',  # Noire de triolet
        2/3: 'triplet-half'      # Blanche de triolet
    }
    
    # Quintolets (division par 5)
    quintuplets = {
        1/5: 'quintuplet-quarter',  # Noire de quintolet
        2/5: 'quintuplet-half'      # Blanche de quintolet
    }
    
    # Pointées
    dotted = {
        0.375: 'dotted-16th',
        0.75: 'dotted-8th',
        1.5: 'dotted-quarter'
    }
    
    # Combiner tous les rythmes
    all_rhythms = {**standard, **triplets, **quintuplets, **dotted}
    
    # Trouver le plus proche
    closest = min(all_rhythms.keys(), key=lambda x: abs(x - duration_beats))
    
    # Tolérance
    if abs(closest - duration_beats) > 0.15:
        return 'long' if duration_beats > 2 else 'short'
    
    return all_rhythms[closest]


def duration_name_to_ticks(name: str, tpb: int) -> int:
    """Convertit un nom de durée en ticks."""
    durations = {
        '32nd': tpb / 8,
        '16th': tpb / 4,
        'dotted-16th': tpb * 3 / 8,
        '8th': tpb / 2,
        'dotted-8th': tpb * 3 / 4,
        'quarter': tpb,
        'dotted-quarter': tpb * 1.5,
        'half': tpb * 2,
        'dotted-half': tpb * 3,
        'whole': tpb * 4,
        # Triolets
        'triplet-8th': tpb / 3,
        'triplet-quarter': tpb * 2 / 3,
        'triplet-half': tpb * 4 / 3,
        # Quintolets
        'quintuplet-quarter': tpb / 5,
        'quintuplet-half': tpb * 2 / 5,
        # Autres
        'long': tpb * 2,
        'short': tpb / 4
    }
    return int(durations.get(name, tpb))


def remove_loops(pitches: list, min_loop_length: int = 3, max_repetitions: int = 2) -> list:
    """
    Détecte et supprime les boucles répétitives.
    
    Args:
        pitches: Liste de pitches
        min_loop_length: Longueur minimale d'une boucle à détecter
        max_repetitions: Nombre max de répétitions autorisées
    
    Returns:
        Liste sans boucles excessives
    """
    if len(pitches) < min_loop_length * 2:
        return pitches
    
    cleaned = []
    i = 0
    
    while i < len(pitches):
        # Chercher des boucles de différentes longueurs
        loop_found = False
        
        for loop_len in range(min_loop_length, min(20, len(pitches) - i)):
            if i + loop_len * (max_repetitions + 1) > len(pitches):
                continue
            
            # Extraire le motif potentiel
            pattern = pitches[i:i + loop_len]
            
            # Compter les répétitions consécutives
            repetitions = 1
            pos = i + loop_len
            
            while pos + loop_len <= len(pitches):
                next_pattern = pitches[pos:pos + loop_len]
                if next_pattern == pattern:
                    repetitions += 1
                    pos += loop_len
                else:
                    break
            
            # Si trop de répétitions, ne garder que max_repetitions
            if repetitions > max_repetitions:
                # Ajouter le pattern max_repetitions fois
                for _ in range(max_repetitions):
                    cleaned.extend(pattern)
                
                # Sauter toutes les répétitions
                i = pos
                loop_found = True
                break
        
        if not loop_found:
            cleaned.append(pitches[i])
            i += 1
    
    return cleaned


def generate_hybrid(model, template_path: str, rhythm_library: list, num_bars: int = 12, temperature: float = 0.7):
    """Génération hybride : Transformer (pitches) + Rythmes appris."""
    
    template = symusic.Score(template_path)
    tpb = template.ticks_per_quarter
    
    logger.info(f"Génération hybride depuis {Path(template_path).name}")
    
    # 1. Générer les PITCHES avec le Transformer
    start_tokens = torch.tensor([[1]], dtype=torch.long)
    max_length = num_bars * 60  # Plus de tokens pour avoir assez de pitches
    
    with torch.no_grad():
        generated = model.generate(
            start_tokens=start_tokens,
            context=None,
            max_length=max_length,
            temperature=temperature,
            top_p=0.9
        )
    
    tokens = generated[0].cpu().tolist()
    
    # Extraire les pitches
    min_pitch, max_pitch = 60, 81
    pitches = []
    for token in tokens[1:]:
        if token == 2:  # EOS
            break
        pitch = min_pitch + (token % (max_pitch - min_pitch + 1))
        pitches.append(pitch)
    
    # Détecter et supprimer les boucles répétitives
    pitches = remove_loops(pitches)
    
    logger.info(f"  Pitches générés: {len(pitches)}")
    
    # 2. Appliquer les RYTHMES appris
    notes = []
    current_time = 0
    total_duration = num_bars * 4 * tpb
    
    pitch_idx = 0
    
    while current_time < total_duration and pitch_idx < len(pitches):
        # Choisir un rythme aléatoire depuis la bibliothèque
        rhythm = random.choice(rhythm_library)
        
        duration_ticks = duration_name_to_ticks(rhythm['duration'], tpb)
        
        # Limiter les durées extrêmes
        duration_ticks = max(tpb / 8, min(duration_ticks, tpb * 3))
        
        # Avancer le temps (avec intervalle)
        interval = rhythm['interval']
        
        # Limiter les silences trop longs
        if interval > 4.0:  # Max 4 beats de silence
            interval = random.uniform(0.25, 1.0)
        
        next_time = current_time + int(interval * tpb)
        
        # MONOPHONIE : Limiter la durée pour ne pas chevaucher la note suivante
        max_duration = next_time - current_time
        actual_duration = min(int(duration_ticks), max_duration)
        
        # Créer la note
        note = symusic.Note(
            time=current_time,
            duration=actual_duration,
            pitch=pitches[pitch_idx],
            velocity=random.randint(70, 100)
        )
        notes.append(note)
        
        current_time = next_time
        pitch_idx += 1
    
    logger.info(f"  Notes créées: {len(notes)}")
    
    return notes, tpb


def main():
    logger.info("=" * 60)
    logger.info("GÉNÉRATION HYBRIDE")
    logger.info("Transformer (mélodies) + Patterns rythmiques appris")
    logger.info("=" * 60)
    
    # Charger le modèle
    model = load_model_auto('checkpoints/best_model.pt')
    
    # Analyser les rythmes de tous les morceaux
    logger.info("\n📊 Analyse des rythmes...")
    corpus_dir = Path('data_clean')
    all_rhythms = []
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        rhythms = analyze_rhythms_advanced(str(midi_path))
        if rhythms:
            all_rhythms.extend(rhythms)
            logger.info(f"  {midi_path.name}: {len(rhythms)} patterns")
    
    logger.info(f"\n✅ Bibliothèque rythmique: {len(all_rhythms)} patterns")
    
    # Statistiques
    duration_types = [r['duration'] for r in all_rhythms]
    from collections import Counter
    counts = Counter(duration_types)
    
    logger.info("\nDistribution des durées:")
    for dur, count in counts.most_common(15):
        pct = count / len(duration_types) * 100
        logger.info(f"  {dur:20s}: {count:4d} ({pct:5.1f}%)")
    
    # Générer pour plusieurs templates
    logger.info("\n" + "=" * 60)
    logger.info("GÉNÉRATION")
    logger.info("=" * 60)
    
    templates = sorted(list(corpus_dir.glob('*.mid')))[:5]  # 5 premiers
    
    all_tracks = []
    current_offset = 0
    tpb = 480
    
    for i, template_path in enumerate(templates, 1):
        logger.info(f"\n[{i}/{len(templates)}] {template_path.name}")
        
        try:
            notes, tpb = generate_hybrid(
                model, 
                str(template_path), 
                all_rhythms, 
                num_bars=12, 
                temperature=0.95  # Plus de diversité pour éviter les boucles
            )
            
            # Créer une piste
            track = symusic.Track(
                name=f"Hautbois {i}",
                program=68,
                is_drum=False
            )
            
            # Ajouter avec offset
            for note in notes:
                adjusted = symusic.Note(
                    time=note.time + current_offset,
                    duration=note.duration,
                    pitch=note.pitch,
                    velocity=note.velocity
                )
                track.notes.append(adjusted)
            
            all_tracks.append(track)
            current_offset += 12 * 4 * tpb
            
        except Exception as e:
            logger.error(f"  Erreur: {e}")
    
    # Assembler le fichier final
    final_score = symusic.Score()
    final_score.ticks_per_quarter = tpb
    
    # Fusionner toutes les pistes en une seule
    final_track = symusic.Track(
        name="Hautbois (Hybride)",
        program=68,
        is_drum=False
    )
    
    for track in all_tracks:
        for note in track.notes:
            final_track.notes.append(note)
    
    final_score.tracks.append(final_track)
    final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
    
    output_path = Path('out/hautbois_hybrid.mid')
    final_score.dump_midi(str(output_path))
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ Fichier créé: {output_path}")
    logger.info(f"🎵 {len(final_track.notes)} notes au total")
    logger.info(f"📏 {len(templates) * 12} mesures")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
