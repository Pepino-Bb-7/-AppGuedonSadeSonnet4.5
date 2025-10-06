#!/usr/bin/env python3
"""
Recombinaison de VRAIS fragments de vos compositions.
Copie directement des séquences de 30 notes de vos morceaux.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import symusic
import logging
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_real_fragments(midi_path: str, fragment_length: int = 30, max_bars: float = 20.0):
    """
    Extrait des VRAIS fragments de vos compositions.
    Filtre les fragments trop longs (avec trop de silences).
    
    Args:
        midi_path: Chemin du fichier MIDI
        fragment_length: Nombre de notes par fragment
        max_bars: Durée maximale en mesures (filtre les fragments avec trop de silences)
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
        return []
    
    notes_sorted = sorted(target_track.notes, key=lambda n: n.time)
    
    # Extraire tous les fragments possibles
    fragments = []
    
    for i in range(len(notes_sorted) - fragment_length + 1):
        fragment_notes = notes_sorted[i:i + fragment_length]
        
        # Calculer la durée totale du fragment
        start_time = fragment_notes[0].time
        end_time = max(n.time + n.duration for n in fragment_notes)
        duration_ticks = end_time - start_time
        duration_bars = duration_ticks / (tpb * 4)
        
        # FILTRE : Ignorer les fragments trop longs (trop de silences)
        if duration_bars > max_bars:
            continue
        
        # Calculer la densité (notes par mesure)
        density = fragment_length / duration_bars if duration_bars > 0 else 0
        
        # FILTRE : Ignorer les fragments trop peu denses
        if density < 1.5:  # Au moins 1.5 notes par mesure
            continue
        
        # FILTRE : Vérifier les intervalles entre notes (pas de longs silences internes)
        max_interval = 0
        for i in range(len(fragment_notes) - 1):
            interval = fragment_notes[i+1].time - fragment_notes[i].time
            interval_beats = interval / tpb
            max_interval = max(max_interval, interval_beats)
        
        # FILTRE : Ignorer si un intervalle dépasse 8 temps (2 mesures)
        if max_interval > 8:
            continue
        
        fragment = {
            'source': Path(midi_path).stem,
            'notes': fragment_notes,
            'start_time': start_time,
            'duration_ticks': duration_ticks,
            'duration_bars': duration_bars,
            'num_notes': len(fragment_notes),
            'density': density,
            'tpb': tpb,
            # Caractéristiques mélodiques
            'pitches': [n.pitch for n in fragment_notes],
            'first_pitch': fragment_notes[0].pitch,
            'last_pitch': fragment_notes[-1].pitch,
            'pitch_range': max(n.pitch for n in fragment_notes) - min(n.pitch for n in fragment_notes),
            'avg_pitch': sum(n.pitch for n in fragment_notes) / len(fragment_notes)
        }
        
        fragments.append(fragment)
    
    return fragments


def normalize_fragment_timing(fragment: dict):
    """
    Normalise un fragment pour qu'il commence à time=0.
    Retourne une liste de notes normalisées.
    """
    notes = fragment['notes']
    start_time = fragment['start_time']
    
    normalized_notes = []
    
    for note in notes:
        normalized = symusic.Note(
            time=note.time - start_time,
            duration=note.duration,
            pitch=note.pitch,
            velocity=note.velocity
        )
        normalized_notes.append(normalized)
    
    return normalized_notes


def recombine_fragments(fragments: list, num_fragments: int = 5, target_bars: int = 60):
    """
    Recombine des fragments de vos compositions.
    
    Args:
        fragments: Liste de tous les fragments disponibles
        num_fragments: Nombre de fragments à assembler
        target_bars: Nombre de mesures cibles
    
    Returns:
        Score MIDI avec fragments assemblés
    """
    logger.info(f"Recombinaison de {num_fragments} fragments...")
    
    # Sélectionner des fragments aléatoirement
    selected = random.sample(fragments, min(num_fragments, len(fragments)))
    
    # Créer le score final
    final_score = symusic.Score()
    final_score.ticks_per_quarter = 480
    
    final_track = symusic.Track(
        name="Hautbois (Recombiné)",
        program=68,
        is_drum=False
    )
    
    current_time = 0
    tpb = 480
    
    for i, fragment in enumerate(selected):
        logger.info(f"  Fragment {i+1}: {fragment['source']} ({fragment['num_notes']} notes, {fragment['duration_bars']:.1f} mesures, densité={fragment['density']:.1f})")
        
        # Normaliser le fragment
        normalized_notes = normalize_fragment_timing(fragment)
        
        # Ajouter avec offset
        for note in normalized_notes:
            adjusted = symusic.Note(
                time=note.time + current_time,
                duration=note.duration,
                pitch=note.pitch,
                velocity=note.velocity
            )
            final_track.notes.append(adjusted)
        
        # Avancer l'offset avec le fragment
        current_time += fragment['duration_ticks']
        
        # Ajouter un silence de 2-4 temps entre les fragments (sauf après le dernier)
        if i < len(selected) - 1:
            silence_beats = random.randint(2, 4)
            silence_ticks = silence_beats * tpb
            current_time += silence_ticks
            logger.info(f"    → Silence: {silence_beats} temps")
    
    final_score.tracks.append(final_track)
    final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
    
    total_bars = current_time / (tpb * 4)
    logger.info(f"✅ Assemblage: {len(final_track.notes)} notes, {total_bars:.1f} mesures")
    
    return final_score


def main():
    logger.info("=" * 60)
    logger.info("RECOMBINAISON DE VOS FRAGMENTS ORIGINAUX")
    logger.info("Copie directe de séquences de 30 notes")
    logger.info("=" * 60)
    
    # Extraire tous les fragments
    logger.info("\n📊 Extraction des fragments...")
    corpus_dir = Path('data_clean')
    all_fragments = []
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        fragments = extract_real_fragments(str(midi_path), fragment_length=30)
        if fragments:
            all_fragments.extend(fragments)
            logger.info(f"  {midi_path.name}: {len(fragments)} fragments de 30 notes")
    
    logger.info(f"\n✅ Bibliothèque: {len(all_fragments)} fragments extraits")
    
    # Statistiques
    sources = [f['source'] for f in all_fragments]
    from collections import Counter
    source_counts = Counter(sources)
    
    logger.info("\nFragments par morceau:")
    for source, count in source_counts.most_common():
        logger.info(f"  {source:15s}: {count:3d} fragments")
    
    # Générer plusieurs variations
    logger.info("\n" + "=" * 60)
    logger.info("GÉNÉRATION DE VARIATIONS")
    logger.info("=" * 60)
    
    num_variations = 3
    
    for var_num in range(1, num_variations + 1):
        logger.info(f"\n🎵 Variation {var_num}/{num_variations}")
        
        # Recombiner 5 fragments aléatoires
        final_score = recombine_fragments(all_fragments, num_fragments=5)
        
        # Sauvegarder
        output_path = Path(f'out/hautbois_recombined_var{var_num}.mid')
        final_score.dump_midi(str(output_path))
        
        logger.info(f"💾 Sauvegardé: {output_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ {num_variations} variations créées dans out/")
    logger.info("🎼 Chaque variation = 5 fragments de 30 notes de vos morceaux")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
