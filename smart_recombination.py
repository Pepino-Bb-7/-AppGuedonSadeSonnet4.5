#!/usr/bin/env python3
"""
Recombinaison INTELLIGENTE simplifiée.
Le Transformer prédit les pitches → on trouve les fragments de 4 notes correspondants.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from transformer_model import TransformerDecoder
import torch
import symusic
import logging
import random
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_auto(checkpoint_path: str, device: str = 'cpu'):
    """Charge le modèle Transformer."""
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


def extract_fragments(midi_path: str, fragment_length: int = 4):
    """Extrait des fragments de 4 notes."""
    score = symusic.Score(midi_path)
    tpb = score.ticks_per_quarter
    
    target_track = None
    for track in score.tracks:
        if any(p in track.name.lower() for p in ['oboe', 'hautbois', 'cor anglais']):
            target_track = track
            break
    
    if not target_track or len(target_track.notes) == 0:
        return []
    
    notes_sorted = sorted(target_track.notes, key=lambda n: n.time)
    fragments = []
    
    for i in range(len(notes_sorted) - fragment_length + 1):
        fragment_notes = notes_sorted[i:i + fragment_length]
        
        start_time = fragment_notes[0].time
        end_time = max(n.time + n.duration for n in fragment_notes)
        duration_ticks = end_time - start_time
        duration_bars = duration_ticks / (tpb * 4)
        
        # Filtres
        if duration_bars > 3.0:
            continue
        
        max_interval = 0
        for j in range(len(fragment_notes) - 1):
            interval = fragment_notes[j+1].time - fragment_notes[j].time
            interval_beats = interval / tpb
            max_interval = max(max_interval, interval_beats)
        
        if max_interval > 4:
            continue
        
        fragment = {
            'source': Path(midi_path).stem,
            'notes': fragment_notes,
            'start_time': start_time,
            'duration_ticks': duration_ticks,
            'pitches': tuple([n.pitch for n in fragment_notes]),  # Tuple pour hashing
            'first_pitch': fragment_notes[0].pitch,
            'last_pitch': fragment_notes[-1].pitch,
            'tpb': tpb
        }
        
        fragments.append(fragment)
    
    return fragments


def find_matching_fragment(target_pitches: list, fragments: list):
    """
    Trouve le fragment qui correspond le mieux aux pitches prédits.
    
    Args:
        target_pitches: Liste de 4 pitches prédits par le Transformer
        fragments: Liste de fragments disponibles
    
    Returns:
        Fragment le plus proche
    """
    if len(target_pitches) < 4 or len(fragments) == 0:
        return random.choice(fragments)
    
    best_score = -1
    best_fragment = None
    candidates = []
    
    for fragment in fragments:
        # Calculer la distance entre les pitches prédits et ceux du fragment
        distance = 0
        for i in range(min(4, len(fragment['pitches']))):
            distance += abs(target_pitches[i] - fragment['pitches'][i])
        
        # Score inversé (plus la distance est petite, mieux c'est)
        score = 1.0 / (1.0 + distance)
        
        # Bonus pour la continuité mélodique (premier pitch proche du dernier prédit)
        if len(target_pitches) > 0:
            continuity = 1.0 / (1.0 + abs(fragment['first_pitch'] - target_pitches[0]))
            score += continuity * 0.3
        
        candidates.append((score, fragment))
    
    # Trier par score
    candidates.sort(key=lambda x: x[0], reverse=True)
    
    # Choisir parmi les top 5 avec probabilités
    top_candidates = candidates[:5]
    top_scores = [s for s, _ in top_candidates]
    
    total = sum(top_scores)
    if total > 0:
        probabilities = [s / total for s in top_scores]
    else:
        probabilities = [1.0 / len(top_candidates)] * len(top_candidates)
    
    chosen_idx = np.random.choice(len(top_candidates), p=probabilities)
    return top_candidates[chosen_idx][1]


def normalize_fragment(fragment: dict):
    """Normalise un fragment pour qu'il commence à time=0."""
    notes = fragment['notes']
    start_time = fragment['start_time']
    
    normalized = []
    for note in notes:
        normalized.append(symusic.Note(
            time=note.time - start_time,
            duration=note.duration,
            pitch=note.pitch,
            velocity=note.velocity
        ))
    
    return normalized


def build_smart_phrase(model, fragments: list, target_bars: float, tpb: int, temperature: float = 0.85):
    """
    Construit une phrase intelligemment :
    1. Le Transformer prédit les pitches
    2. On trouve les fragments de 4 notes correspondants
    """
    phrase_notes = []
    current_time = 0
    target_ticks = target_bars * 4 * tpb
    
    # Générer une séquence de pitches avec le Transformer
    start_tokens = torch.tensor([[1]], dtype=torch.long)  # BOS
    max_length = int(target_bars * 15)  # ~15 notes par mesure
    
    with torch.no_grad():
        generated = model.generate(
            start_tokens=start_tokens,
            context=None,
            max_length=max_length,
            temperature=temperature,
            top_p=0.9
        )
    
    tokens = generated[0].cpu().tolist()
    
    # Convertir tokens en pitches
    min_pitch, max_pitch = 60, 81
    predicted_pitches = []
    for token in tokens[1:]:  # Skip BOS
        if token == 2:  # EOS
            break
        pitch = min_pitch + (token % (max_pitch - min_pitch + 1))
        predicted_pitches.append(pitch)
    
    # Assembler des fragments de 4 notes basés sur les pitches prédits
    fragment_count = 0
    pitch_idx = 0
    
    while current_time < target_ticks and pitch_idx + 4 <= len(predicted_pitches) and fragment_count < 30:
        # Prendre 4 pitches prédits
        target_pitches = predicted_pitches[pitch_idx:pitch_idx + 4]
        
        # Trouver le fragment qui correspond le mieux
        chosen_fragment = find_matching_fragment(target_pitches, fragments)
        
        # Normaliser
        normalized = normalize_fragment(chosen_fragment)
        
        # Limiter à 4 notes
        if len(normalized) > 4:
            normalized = normalized[:4]
        
        # Ajouter les notes
        for note in normalized:
            new_note = symusic.Note(
                time=note.time + current_time,
                duration=note.duration,
                pitch=note.pitch,
                velocity=note.velocity
            )
            phrase_notes.append(new_note)
        
        # Avancer
        current_time += chosen_fragment['duration_ticks']
        
        # Micro-silence aléatoire
        micro_silence = random.choice([0, tpb // 4, tpb // 2])
        current_time += micro_silence
        
        pitch_idx += 4
        fragment_count += 1
    
    return phrase_notes, current_time


def main():
    logger.info("=" * 60)
    logger.info("RECOMBINAISON INTELLIGENTE")
    logger.info("Transformer prédit les pitches → Fragments correspondants")
    logger.info("=" * 60)
    
    # Charger le modèle
    model = load_model_auto('checkpoints/best_model.pt')
    
    # Extraire les fragments
    logger.info("\n📊 Extraction des fragments de 4 notes...")
    corpus_dir = Path('data_clean')
    all_fragments = []
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        fragments = extract_fragments(str(midi_path), fragment_length=4)
        if fragments:
            all_fragments.extend(fragments)
            logger.info(f"  {midi_path.name}: {len(fragments)} fragments")
    
    logger.info(f"\n✅ Bibliothèque: {len(all_fragments)} fragments")
    
    # Générer des variations
    logger.info("\n" + "=" * 60)
    logger.info("GÉNÉRATION INTELLIGENTE")
    logger.info("=" * 60)
    
    num_variations = 3
    tpb = 480
    
    for var_num in range(1, num_variations + 1):
        logger.info(f"\n🎵 Variation {var_num}/{num_variations}")
        
        final_score = symusic.Score()
        final_score.ticks_per_quarter = tpb
        
        final_track = symusic.Track(
            name="Hautbois (Smart)",
            program=68,
            is_drum=False
        )
        
        current_time = 0
        num_phrases = random.randint(4, 6)
        
        logger.info(f"  Construction de {num_phrases} phrases intelligentes...")
        
        for phrase_num in range(num_phrases):
            phrase_bars = random.uniform(6.0, 8.0)
            
            # Construire la phrase INTELLIGEMMENT
            phrase_notes, phrase_duration = build_smart_phrase(
                model, all_fragments, phrase_bars, tpb, temperature=0.85
            )
            
            actual_bars = phrase_duration / (tpb * 4)
            
            logger.info(f"    Phrase {phrase_num+1}: {len(phrase_notes)} notes, {actual_bars:.1f} mesures")
            
            # Ajouter les notes
            for note in phrase_notes:
                adjusted = symusic.Note(
                    time=note.time + current_time,
                    duration=note.duration,
                    pitch=note.pitch,
                    velocity=note.velocity
                )
                final_track.notes.append(adjusted)
            
            current_time += phrase_duration
            
            # Silence entre phrases
            if phrase_num < num_phrases - 1:
                silence_beats = random.randint(2, 4)
                current_time += silence_beats * tpb
                logger.info(f"      → Silence: {silence_beats} temps")
        
        final_score.tracks.append(final_track)
        final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
        
        total_bars = current_time / (tpb * 4)
        
        output_path = Path(f'out/hautbois_smart_var{var_num}.mid')
        final_score.dump_midi(str(output_path))
        
        logger.info(f"  ✅ Total: {len(final_track.notes)} notes, {total_bars:.1f} mesures")
        logger.info(f"  💾 Sauvegardé: {output_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ {num_variations} variations intelligentes créées !")
    logger.info("🧠 Transformer prédit les mélodies")
    logger.info("🎼 Fragments de 4 notes correspondent aux prédictions")
    logger.info("🎵 Phrases musicalement cohérentes")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
