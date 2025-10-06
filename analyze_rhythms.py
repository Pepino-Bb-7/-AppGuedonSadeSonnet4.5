#!/usr/bin/env python3
"""
Analyse les patterns rythmiques des morceaux originaux.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import symusic
import numpy as np
from collections import Counter
import json

def analyze_rhythm_patterns(midi_path: str, target_track_name: str = "oboe"):
    """Analyse les patterns rythmiques d'une piste."""
    score = symusic.Score(midi_path)
    tpb = score.ticks_per_quarter
    
    # Trouver la piste cible
    target_track = None
    for track in score.tracks:
        if any(pattern in track.name.lower() for pattern in ['oboe', 'hautbois', 'cor anglais']):
            target_track = track
            break
    
    if not target_track or len(target_track.notes) == 0:
        return None
    
    # Extraire les durées et intervalles
    durations = []
    intervals = []  # Temps entre notes
    
    notes_sorted = sorted(target_track.notes, key=lambda n: n.time)
    
    for i, note in enumerate(notes_sorted):
        # Durée de la note (quantifiée)
        duration_beats = note.duration / tpb
        durations.append(duration_beats)
        
        # Intervalle avec la note suivante
        if i < len(notes_sorted) - 1:
            interval = (notes_sorted[i+1].time - note.time) / tpb
            intervals.append(interval)
    
    return {
        'durations': durations,
        'intervals': intervals,
        'num_notes': len(notes_sorted)
    }


def quantize_duration(duration_beats: float) -> str:
    """Quantifie une durée en valeur rythmique standard."""
    # Valeurs rythmiques courantes
    rhythms = {
        0.125: '32nd',
        0.25: '16th',
        0.375: 'dotted-16th',
        0.5: '8th',
        0.75: 'dotted-8th',
        1.0: 'quarter',
        1.5: 'dotted-quarter',
        2.0: 'half',
        3.0: 'dotted-half',
        4.0: 'whole'
    }
    
    # Trouver la valeur la plus proche
    closest = min(rhythms.keys(), key=lambda x: abs(x - duration_beats))
    
    # Si trop loin, considérer comme "long"
    if abs(closest - duration_beats) > 0.3:
        return 'long' if duration_beats > 2 else 'short'
    
    return rhythms[closest]


def main():
    print("=" * 60)
    print("ANALYSE DES PATTERNS RYTHMIQUES")
    print("=" * 60)
    
    corpus_dir = Path('data_clean')
    midi_files = sorted(list(corpus_dir.glob('*.mid')))
    
    all_durations = []
    all_intervals = []
    
    for midi_path in midi_files:
        print(f"\n📁 {midi_path.name}")
        
        result = analyze_rhythm_patterns(str(midi_path))
        
        if result:
            print(f"  Notes: {result['num_notes']}")
            
            # Quantifier les durées
            quantized = [quantize_duration(d) for d in result['durations']]
            duration_counts = Counter(quantized)
            
            print(f"  Durées les plus fréquentes:")
            for rhythm, count in duration_counts.most_common(5):
                pct = count / len(quantized) * 100
                print(f"    {rhythm:15s}: {count:3d} ({pct:5.1f}%)")
            
            all_durations.extend(result['durations'])
            all_intervals.extend(result['intervals'])
    
    # Statistiques globales
    print("\n" + "=" * 60)
    print("STATISTIQUES GLOBALES")
    print("=" * 60)
    
    print(f"\nTotal notes analysées: {len(all_durations)}")
    
    # Durées quantifiées
    all_quantized = [quantize_duration(d) for d in all_durations]
    global_counts = Counter(all_quantized)
    
    print(f"\nDistribution des durées:")
    for rhythm, count in global_counts.most_common():
        pct = count / len(all_quantized) * 100
        print(f"  {rhythm:15s}: {count:4d} ({pct:5.1f}%)")
    
    # Intervalles (silences/legato)
    print(f"\nIntervalles entre notes:")
    print(f"  Moyenne: {np.mean(all_intervals):.3f} beats")
    print(f"  Médiane: {np.median(all_intervals):.3f} beats")
    print(f"  Min: {np.min(all_intervals):.3f} beats")
    print(f"  Max: {np.max(all_intervals):.3f} beats")
    
    # Patterns rythmiques (séquences de 3 durées)
    patterns = []
    for i in range(len(all_quantized) - 2):
        pattern = tuple(all_quantized[i:i+3])
        patterns.append(pattern)
    
    pattern_counts = Counter(patterns)
    
    print(f"\nPatterns rythmiques les plus fréquents (séquences de 3):")
    for pattern, count in pattern_counts.most_common(10):
        pct = count / len(patterns) * 100
        print(f"  {' → '.join(pattern):40s}: {count:3d} ({pct:5.1f}%)")
    
    # Sauvegarder les statistiques
    stats = {
        'duration_distribution': dict(global_counts),
        'common_patterns': [
            {'pattern': list(p), 'count': c} 
            for p, c in pattern_counts.most_common(20)
        ],
        'interval_stats': {
            'mean': float(np.mean(all_intervals)),
            'median': float(np.median(all_intervals)),
            'std': float(np.std(all_intervals))
        }
    }
    
    output_path = Path('analysis/rhythm_patterns.json')
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n💾 Statistiques sauvegardées: {output_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()
