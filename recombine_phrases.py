#!/usr/bin/env python3
"""
Recombinaison avec fragments de 6 notes assemblés en phrases de 6-8 mesures.
PRÉSERVE LA COHÉRENCE RYTHMIQUE : les rythmes sont issus du corpus, pas aléatoires.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import symusic
import logging
import random
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def has_repetitive_loop(notes: list, min_loop_length: int = 3, max_repetitions: int = 2) -> bool:
    """
    Détecte si une séquence de notes contient des boucles répétitives.
    
    Args:
        notes: Liste de notes
        min_loop_length: Longueur minimale d'une boucle (3 notes)
        max_repetitions: Nombre maximum de répétitions tolérées
    
    Returns:
        True si le fragment contient des boucles excessives
    """
    if len(notes) < min_loop_length * (max_repetitions + 1):
        return False
    
    # Extraire les pitches
    pitches = [n.pitch for n in notes]
    
    # Tester différentes longueurs de boucles
    for loop_len in range(min_loop_length, min(8, len(pitches) // 2)):
        for start in range(len(pitches) - loop_len * (max_repetitions + 1) + 1):
            pattern = pitches[start:start + loop_len]
            
            # Compter les répétitions consécutives
            repetitions = 1
            pos = start + loop_len
            
            while pos + loop_len <= len(pitches):
                if pitches[pos:pos + loop_len] == pattern:
                    repetitions += 1
                    pos += loop_len
                else:
                    break
            
            # Si trop de répétitions, rejeter le fragment
            if repetitions > max_repetitions:
                return True
    
    return False


def extract_small_fragments(midi_path: str, fragment_length: int = 6, max_bars: float = 2.5):
    """
    Extrait des fragments de 6 notes avec leur rythme ORIGINAL préservé.
    FILTRE les fragments contenant des boucles répétitives.
    
    Args:
        midi_path: Chemin du fichier MIDI
        fragment_length: Nombre de notes par fragment (6)
        max_bars: Durée maximale en mesures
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
    
    fragments = []
    rejected_loops = 0
    
    for i in range(len(notes_sorted) - fragment_length + 1):
        fragment_notes = notes_sorted[i:i + fragment_length]
        
        start_time = fragment_notes[0].time
        end_time = max(n.time + n.duration for n in fragment_notes)
        duration_ticks = end_time - start_time
        duration_bars = duration_ticks / (tpb * 4)
        
        # FILTRE : Durée max
        if duration_bars > max_bars:
            continue
        
        # FILTRE : Pas de longs silences internes (max 4 temps)
        max_interval = 0
        for j in range(len(fragment_notes) - 1):
            interval = fragment_notes[j+1].time - fragment_notes[j].time
            interval_beats = interval / tpb
            max_interval = max(max_interval, interval_beats)
        
        if max_interval > 4:
            continue
        
        # NOUVEAU FILTRE : Détecter les boucles répétitives
        if has_repetitive_loop(fragment_notes, min_loop_length=3, max_repetitions=2):
            rejected_loops += 1
            continue
        
        fragment = {
            'source': Path(midi_path).stem,
            'notes': fragment_notes,
            'start_time': start_time,
            'duration_ticks': duration_ticks,
            'duration_bars': duration_bars,
            'tpb': tpb
        }
        
        fragments.append(fragment)
    
    if rejected_loops > 0:
        logger.debug(f"  {Path(midi_path).name}: {rejected_loops} fragments rejetés (boucles)")
    
    return fragments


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


def build_phrase(fragments_by_source: dict, target_bars: float, tpb: int):
    """
    Construit une phrase de 6-8 mesures en assemblant des fragments de 6 notes.
    PRÉSERVE LE RYTHME ORIGINAL : pas de micro-silences aléatoires.
    ÉQUILIBRAGE : Sélection diversifiée entre toutes les sources.
    
    Args:
        fragments_by_source: Dictionnaire {source: [fragments]}
        target_bars: Nombre de mesures cibles (6-8)
        tpb: Ticks per quarter
    
    Returns:
        Liste de notes pour la phrase
    """
    phrase_notes = []
    current_time = 0
    target_ticks = target_bars * 4 * tpb
    
    fragment_count = 0
    last_source = None
    
    # Créer une liste des sources disponibles
    available_sources = [src for src, frags in fragments_by_source.items() if len(frags) > 0]
    
    if not available_sources:
        return phrase_notes, current_time
    
    while current_time < target_ticks and available_sources:
        # ÉQUILIBRAGE : Choisir une source différente de la précédente si possible
        if len(available_sources) > 1 and last_source in available_sources:
            # Exclure temporairement la dernière source pour forcer la diversité
            candidate_sources = [s for s in available_sources if s != last_source]
        else:
            candidate_sources = available_sources
        
        # Sélectionner une source aléatoirement parmi les candidates
        chosen_source = random.choice(candidate_sources)
        
        # Choisir un fragment aléatoire de cette source
        fragment = random.choice(fragments_by_source[chosen_source])
        
        # Normaliser
        normalized = normalize_fragment(fragment)
        
        # VÉRIFICATION : S'assurer qu'il y a bien 6 notes maximum
        if len(normalized) > 6:
            normalized = normalized[:6]
        
        # Ajouter les notes avec leur timing ORIGINAL préservé
        for note in normalized:
            new_note = symusic.Note(
                time=note.time + current_time,
                duration=note.duration,
                pitch=note.pitch,
                velocity=note.velocity
            )
            phrase_notes.append(new_note)
        
        # Avancer le temps EXACTEMENT avec la durée du fragment
        # PRÉSERVE LE RYTHME : pas de micro-silence aléatoire ajouté
        current_time += fragment['duration_ticks']
        
        # Mémoriser la source pour éviter les répétitions
        last_source = chosen_source
        
        fragment_count += 1
        
        # Limite de sécurité
        if fragment_count > 50:
            break
    
    return phrase_notes, current_time


def extract_phrase_silences(corpus_dir: Path, tpb: int = 480):
    """
    Analyse les silences entre phrases dans le corpus original.
    Retourne une distribution de silences réalistes.
    """
    silences = []
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        score = symusic.Score(str(midi_path))
        
        # Trouver la piste hautbois
        target_track = None
        for track in score.tracks:
            if any(p in track.name.lower() for p in ['oboe', 'hautbois', 'cor anglais']):
                target_track = track
                break
        
        if not target_track or len(target_track.notes) == 0:
            continue
        
        notes_sorted = sorted(target_track.notes, key=lambda n: n.time)
        
        # Détecter les silences significatifs (> 1 temps)
        for i in range(len(notes_sorted) - 1):
            gap = notes_sorted[i+1].time - (notes_sorted[i].time + notes_sorted[i].duration)
            gap_beats = gap / tpb
            
            # Silences entre 1 et 8 temps = probablement entre phrases
            if 1.0 <= gap_beats <= 8.0:
                silences.append(gap)
    
    return silences


def main():
    logger.info("=" * 60)
    logger.info("RECOMBINAISON EN PHRASES")
    logger.info("Fragments de 6 notes → Phrases de 6-8 mesures")
    logger.info("PRÉSERVE LA COHÉRENCE RYTHMIQUE DU CORPUS")
    logger.info("ÉQUILIBRAGE : Diversité entre toutes les sources")
    logger.info("=" * 60)
    
    # Extraire tous les fragments ORGANISÉS PAR SOURCE
    logger.info("\n📊 Extraction des fragments de 6 notes...")
    corpus_dir = Path('data_clean')
    fragments_by_source = {}
    total_fragments = 0
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        fragments = extract_small_fragments(str(midi_path), fragment_length=6)
        if fragments:
            source_name = midi_path.stem
            fragments_by_source[source_name] = fragments
            total_fragments += len(fragments)
            logger.info(f"  {midi_path.name}: {len(fragments)} fragments")
    
    logger.info(f"\n✅ Bibliothèque: {total_fragments} fragments de 6 notes")
    logger.info(f"   Répartis sur {len(fragments_by_source)} sources différentes")
    
    # Apprendre les silences entre phrases depuis le corpus
    logger.info("\n📊 Analyse des silences entre phrases...")
    phrase_silences = extract_phrase_silences(corpus_dir)
    
    if phrase_silences:
        silence_beats = [s / 480 for s in phrase_silences]
        logger.info(f"  {len(phrase_silences)} silences détectés")
        logger.info(f"  Moyenne: {np.mean(silence_beats):.1f} temps")
        logger.info(f"  Médiane: {np.median(silence_beats):.1f} temps")
    else:
        # Valeurs par défaut si aucun silence détecté
        phrase_silences = [480 * 2, 480 * 3, 480 * 4]  # 2, 3, 4 temps
        logger.info("  Utilisation de silences par défaut")
    
    # Générer plusieurs variations
    logger.info("\n" + "=" * 60)
    logger.info("GÉNÉRATION DE VARIATIONS")
    logger.info("=" * 60)
    
    num_variations = 3
    tpb = 480
    
    for var_num in range(1, num_variations + 1):
        logger.info(f"\n🎵 Variation {var_num}/{num_variations}")
        
        # Créer le score
        final_score = symusic.Score()
        final_score.ticks_per_quarter = tpb
        
        final_track = symusic.Track(
            name="Hautbois (Phrases)",
            program=68,
            is_drum=False
        )
        
        current_time = 0
        num_phrases = random.randint(4, 6)  # 4-6 phrases par variation
        
        logger.info(f"  Construction de {num_phrases} phrases...")
        
        for phrase_num in range(num_phrases):
            # Durée de la phrase : 6-8 mesures
            phrase_bars = random.uniform(6.0, 8.0)
            
            # Construire la phrase avec équilibrage des sources
            phrase_notes, phrase_duration = build_phrase(fragments_by_source, phrase_bars, tpb)
            
            actual_bars = phrase_duration / (tpb * 4)
            
            logger.info(f"    Phrase {phrase_num+1}: {len(phrase_notes)} notes, {actual_bars:.1f} mesures")
            
            # Ajouter les notes avec offset
            for note in phrase_notes:
                adjusted = symusic.Note(
                    time=note.time + current_time,
                    duration=note.duration,
                    pitch=note.pitch,
                    velocity=note.velocity
                )
                final_track.notes.append(adjusted)
            
            # Avancer le temps
            current_time += phrase_duration
            
            # Ajouter un silence entre les phrases (sauf après la dernière)
            # UTILISE LES SILENCES RÉELS DU CORPUS
            if phrase_num < num_phrases - 1:
                silence_ticks = random.choice(phrase_silences)
                silence_beats = silence_ticks / tpb
                current_time += silence_ticks
                logger.info(f"      → Silence: {silence_beats:.1f} temps (du corpus)")
        
        final_score.tracks.append(final_track)
        final_score.tempos.append(symusic.Tempo(time=0, qpm=120))
        
        total_bars = current_time / (tpb * 4)
        
        # Sauvegarder
        output_path = Path(f'out/hautbois_phrases_var{var_num}.mid')
        final_score.dump_midi(str(output_path))
        
        logger.info(f"  ✅ Total: {len(final_track.notes)} notes, {total_bars:.1f} mesures")
        logger.info(f"  💾 Sauvegardé: {output_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ {num_variations} variations créées dans out/")
    logger.info("🎼 Chaque variation = 4-6 phrases de 6-8 mesures")
    logger.info("🎵 Chaque phrase = assemblage de fragments de 6 notes")
    logger.info("⏱️  RYTHMES PRÉSERVÉS : issus du corpus original")
    logger.info("🎨 DIVERSITÉ : Sélection équilibrée entre toutes les sources")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
