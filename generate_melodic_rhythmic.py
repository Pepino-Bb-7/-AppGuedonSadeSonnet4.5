#!/usr/bin/env python3
"""
Générateur qui apprend les patterns MÉLODICO-RYTHMIQUES complets.
Chaque note = (pitch, durée, intervalle) ensemble.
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
import random
from collections import Counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_melodic_rhythmic_patterns(midi_path: str, sequence_length: int = 30):
    """
    Extrait les patterns complets : séquences de notes avec leur rythme.
    
    Args:
        midi_path: Chemin du fichier MIDI
        sequence_length: Longueur des séquences à extraire
    
    Returns:
        Liste de patterns individuels ET séquences
    """
    score = symusic.Score(midi_path)
    tpb = score.ticks_per_quarter
    
    # Trouver la piste hautbois
    target_track = None
    for track in score.tracks:
        if any(p in track.name.lower() for p in ['oboe', 'hautbois', 'cor anglais']):
            target_track = track
            break
    
    if not target_track or len(target_track.notes) == 0:
        return [], []
    
    notes_sorted = sorted(target_track.notes, key=lambda n: n.time)
    
    # Patterns individuels (1 note)
    single_patterns = []
    
    for i in range(len(notes_sorted) - 1):
        note = notes_sorted[i]
        next_note = notes_sorted[i + 1]
        
        pattern = {
            'pitch': note.pitch,
            'duration_ticks': note.duration,
            'duration_beats': note.duration / tpb,
            'interval_ticks': next_note.time - note.time,
            'interval_beats': (next_note.time - note.time) / tpb,
            'velocity': note.velocity
        }
        
        single_patterns.append(pattern)
    
    # Dernière note
    if len(notes_sorted) > 0:
        last_note = notes_sorted[-1]
        single_patterns.append({
            'pitch': last_note.pitch,
            'duration_ticks': last_note.duration,
            'duration_beats': last_note.duration / tpb,
            'interval_ticks': 0,
            'interval_beats': 0,
            'velocity': last_note.velocity
        })
    
    # Séquences de notes (4 notes consécutives)
    sequences = []
    
    for i in range(len(single_patterns) - sequence_length + 1):
        sequence = {
            'notes': single_patterns[i:i + sequence_length],
            'start_pitch': single_patterns[i]['pitch'],
            'pitches': [p['pitch'] for p in single_patterns[i:i + sequence_length]],
            'contour': get_melodic_contour([p['pitch'] for p in single_patterns[i:i + sequence_length]])
        }
        sequences.append(sequence)
    
    return single_patterns, sequences


def get_melodic_contour(pitches: list) -> str:
    """
    Détermine le contour mélodique d'une séquence.
    Exemples: 'ascending', 'descending', 'arch', 'valley', 'stable'
    """
    if len(pitches) < 2:
        return 'stable'
    
    diffs = [pitches[i+1] - pitches[i] for i in range(len(pitches) - 1)]
    
    ups = sum(1 for d in diffs if d > 0)
    downs = sum(1 for d in diffs if d < 0)
    
    if ups > len(diffs) * 0.7:
        return 'ascending'
    elif downs > len(diffs) * 0.7:
        return 'descending'
    elif ups > 0 and downs > 0:
        # Arch ou valley
        mid = len(diffs) // 2
        if diffs[0] > 0 and diffs[-1] < 0:
            return 'arch'
        elif diffs[0] < 0 and diffs[-1] > 0:
            return 'valley'
        else:
            return 'wave'
    else:
        return 'stable'


def find_similar_patterns(target_pitch: int, pattern_library: list, num_candidates: int = 10):
    """
    Trouve les patterns similaires dans la bibliothèque.
    Privilégie les patterns avec des pitches proches.
    """
    # Calculer la distance de chaque pattern au pitch cible
    scored_patterns = []
    
    for pattern in pattern_library:
        # Distance de pitch (plus important)
        pitch_distance = abs(pattern['pitch'] - target_pitch)
        
        # Score : plus c'est proche, mieux c'est
        score = 1.0 / (1.0 + pitch_distance)
        
        scored_patterns.append((score, pattern))
    
    # Trier par score décroissant
    scored_patterns.sort(key=lambda x: x[0], reverse=True)
    
    # Prendre les meilleurs candidats
    top_patterns = [p for _, p in scored_patterns[:num_candidates]]
    
    return top_patterns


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


def remove_loops(pitches: list, max_repetitions: int = 2) -> list:
    """Supprime les boucles répétitives."""
    if len(pitches) < 6:
        return pitches
    
    cleaned = []
    i = 0
    
    while i < len(pitches):
        loop_found = False
        
        for loop_len in range(3, min(15, len(pitches) - i)):
            if i + loop_len * (max_repetitions + 1) > len(pitches):
                continue
            
            pattern = pitches[i:i + loop_len]
            repetitions = 1
            pos = i + loop_len
            
            while pos + loop_len <= len(pitches):
                if pitches[pos:pos + loop_len] == pattern:
                    repetitions += 1
                    pos += loop_len
                else:
                    break
            
            if repetitions > max_repetitions:
                for _ in range(max_repetitions):
                    cleaned.extend(pattern)
                i = pos
                loop_found = True
                break
        
        if not loop_found:
            cleaned.append(pitches[i])
            i += 1
    
    return cleaned


def find_similar_sequence(target_pitches: list, sequences: list, num_candidates: int = 5):
    """
    Trouve les séquences similaires dans la bibliothèque.
    Compare le contour mélodique et les pitches.
    """
    if len(target_pitches) < 30:
        return None
    
    target_contour = get_melodic_contour(target_pitches[:30])
    target_start = target_pitches[0]
    
    scored_sequences = []
    
    for seq in sequences:
        # Score basé sur le contour (très important)
        contour_match = 1.0 if seq['contour'] == target_contour else 0.3
        
        # Score basé sur le pitch de départ
        pitch_distance = abs(seq['start_pitch'] - target_start)
        pitch_score = 1.0 / (1.0 + pitch_distance)
        
        # Score combiné
        total_score = contour_match * 0.7 + pitch_score * 0.3
        
        scored_sequences.append((total_score, seq))
    
    # Trier et prendre les meilleurs
    scored_sequences.sort(key=lambda x: x[0], reverse=True)
    
    top_sequences = [s for _, s in scored_sequences[:num_candidates]]
    
    return top_sequences


def generate_with_melodic_rhythmic_patterns(model, template_path: str, pattern_library: list, 
                                           sequences: list, num_bars: int = 12, temperature: float = 0.85):
    """
    Génération en utilisant les SÉQUENCES mélodico-rythmiques complètes.
    Le Transformer suggère les pitches, puis on trouve les séquences correspondantes.
    """
    template = symusic.Score(template_path)
    tpb = template.ticks_per_quarter
    
    logger.info(f"Génération depuis {Path(template_path).name}")
    
    # 1. Générer les pitches avec le Transformer
    start_tokens = torch.tensor([[1]], dtype=torch.long)
    max_length = num_bars * 60
    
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
        if token == 2:
            break
        pitch = min_pitch + (token % (max_pitch - min_pitch + 1))
        pitches.append(pitch)
    
    # Supprimer les boucles
    pitches = remove_loops(pitches, max_repetitions=2)
    
    logger.info(f"  Pitches générés: {len(pitches)}")
    
    # 2. Utiliser des SÉQUENCES complètes (70% du temps) ou notes individuelles (30%)
    notes = []
    current_time = 0
    total_duration = num_bars * 4 * tpb
    
    pitch_idx = 0
    
    while current_time < total_duration and pitch_idx < len(pitches):
        # 90% du temps : utiliser une séquence complète de 30 notes (plus fidèle)
        if random.random() < 0.9 and pitch_idx + 30 <= len(pitches) and len(sequences) > 0:
            # Trouver une séquence similaire
            target_pitches = pitches[pitch_idx:pitch_idx + 30]
            similar_seqs = find_similar_sequence(target_pitches, sequences, num_candidates=10)
            
            if similar_seqs:
                # Choisir une séquence
                chosen_seq = random.choice(similar_seqs)
                
                # Utiliser les pitches du Transformer avec le rythme de la séquence
                for i, pattern in enumerate(chosen_seq['notes']):
                    if current_time >= total_duration or pitch_idx + i >= len(pitches):
                        break
                    
                    duration = pattern['duration_ticks']
                    interval = pattern['interval_ticks']
                    
                    # Limiter
                    duration = max(tpb // 8, min(duration, tpb * 3))
                    if interval > 4 * tpb:
                        interval = random.randint(tpb // 4, tpb)
                    
                    next_time = current_time + interval
                    
                    # STRICT : Ne jamais dépasser total_duration
                    if next_time > total_duration:
                        next_time = total_duration
                    
                    # Monophonie : limiter la durée
                    actual_duration = min(duration, next_time - current_time)
                    
                    # STRICT : La note ne doit jamais dépasser total_duration
                    if current_time + actual_duration > total_duration:
                        actual_duration = total_duration - current_time
                    
                    # Ne créer la note que si elle a une durée valide
                    if actual_duration > 0 and current_time < total_duration:
                        note = symusic.Note(
                            time=current_time,
                            duration=int(actual_duration),
                            pitch=pitches[pitch_idx + i],
                            velocity=pattern['velocity']
                        )
                        notes.append(note)
                    
                    current_time = next_time
                    
                    # Arrêter si on a atteint la fin
                    if current_time >= total_duration:
                        break
                
                pitch_idx += 30
                continue
        
        # 10% du temps : note individuelle
        if pitch_idx < len(pitches) and current_time < total_duration:
            pitch = pitches[pitch_idx]
            candidates = find_similar_patterns(pitch, pattern_library, num_candidates=20)
            
            if candidates:
                pattern = random.choice(candidates)
                
                duration = pattern['duration_ticks']
                interval = pattern['interval_ticks']
                
                duration = max(tpb // 8, min(duration, tpb * 3))
                if interval > 4 * tpb:
                    interval = random.randint(tpb // 4, tpb)
                
                next_time = current_time + interval
                
                # STRICT : Ne jamais dépasser total_duration
                if next_time > total_duration:
                    next_time = total_duration
                
                actual_duration = min(duration, next_time - current_time)
                
                # STRICT : La note ne doit jamais dépasser total_duration
                if current_time + actual_duration > total_duration:
                    actual_duration = total_duration - current_time
                
                # Ne créer la note que si elle a une durée valide
                if actual_duration > 0:
                    note = symusic.Note(
                        time=current_time,
                        duration=int(actual_duration),
                        pitch=pitch,
                        velocity=pattern['velocity']
                    )
                    notes.append(note)
                    current_time = next_time
            
            pitch_idx += 1
    
    logger.info(f"  Notes créées: {len(notes)}")
    
    return notes, tpb


def main():
    logger.info("=" * 60)
    logger.info("GÉNÉRATION MÉLODICO-RYTHMIQUE")
    logger.info("Patterns complets (pitch + durée + intervalle)")
    logger.info("=" * 60)
    
    # Charger le modèle
    model = load_model_auto('checkpoints/best_model.pt')
    
    # Extraire tous les patterns mélodico-rythmiques ET séquences
    logger.info("\n📊 Extraction des patterns...")
    corpus_dir = Path('data_clean')
    all_patterns = []
    all_sequences = []
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        patterns, sequences = extract_melodic_rhythmic_patterns(str(midi_path))
        if patterns:
            all_patterns.extend(patterns)
            all_sequences.extend(sequences)
            logger.info(f"  {midi_path.name}: {len(patterns)} patterns, {len(sequences)} séquences")
    
    logger.info(f"\n✅ Bibliothèque: {len(all_patterns)} patterns, {len(all_sequences)} séquences")
    
    # Statistiques
    pitch_counts = Counter([p['pitch'] for p in all_patterns])
    logger.info("\nPitches les plus fréquents:")
    for pitch, count in pitch_counts.most_common(10):
        pct = count / len(all_patterns) * 100
        logger.info(f"  Pitch {pitch:2d}: {count:4d} ({pct:5.1f}%)")
    
    # Générer
    logger.info("\n" + "=" * 60)
    logger.info("GÉNÉRATION")
    logger.info("=" * 60)
    
    templates = sorted(list(corpus_dir.glob('*.mid')))[:5]
    
    all_tracks = []
    current_offset = 0
    tpb = 480
    
    for i, template_path in enumerate(templates, 1):
        logger.info(f"\n[{i}/{len(templates)}] {template_path.name}")
        
        try:
            notes, tpb = generate_with_melodic_rhythmic_patterns(
                model,
                str(template_path),
                all_patterns,
                all_sequences,
                num_bars=12,
                temperature=0.95
            )
            
            track = symusic.Track(
                name=f"Hautbois {i}",
                program=68,
                is_drum=False
            )
            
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
    
    # Assembler
    final_score = symusic.Score()
    final_score.ticks_per_quarter = tpb
    
    final_track = symusic.Track(
        name="Hautbois (Mélodico-Rythmique)",
        program=68,
        is_drum=False
    )
    
    for track in all_tracks:
        for note in track.notes:
            final_track.notes.append(note)
    
    final_score.tracks.append(final_track)
    final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
    
    output_path = Path('out/hautbois_melodic_rhythmic.mid')
    final_score.dump_midi(str(output_path))
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ Fichier créé: {output_path}")
    logger.info(f"🎵 {len(final_track.notes)} notes au total")
    logger.info(f"📏 {len(templates) * 12} mesures")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
