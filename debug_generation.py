#!/usr/bin/env python3
"""Debug: Voir exactement ce qui est généré."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from tokenization import VoiceTokenizer
from transformer_model import TransformerDecoder
from generator import MIDIGenerator
import torch
import symusic

config = load_config('config.yaml')
tokenizer = VoiceTokenizer(config)

# Charger le modèle
checkpoint = torch.load('checkpoints/best_model.pt', map_location='cpu')
vocab_size = checkpoint['model_state_dict']['token_embedding.weight'].shape[0]
d_model = checkpoint['model_state_dict']['token_embedding.weight'].shape[1]
num_layers = max([int(k.split('.')[2]) for k in checkpoint['model_state_dict'].keys() if 'transformer_decoder.layers.' in k]) + 1

model = TransformerDecoder(vocab_size=vocab_size, d_model=d_model, nhead=8, num_layers=num_layers, dim_feedforward=d_model*4, dropout=0.1, max_seq_len=2048)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

generator = MIDIGenerator(config, tokenizer, model, 'cpu')

# Générer UN SEUL segment
template = symusic.Score('data_clean/C\'est.mid')
generated = generator.generate_from_template(template, 1, num_bars=12)

# Analyser les notes générées
track = generated.tracks[1]  # Piste hautbois
print(f"\n📊 Analyse de la génération:")
print(f"Nombre de notes: {len(track.notes)}")
print(f"TPB: {generated.ticks_per_quarter}")

if len(track.notes) > 0:
    times = [n.time for n in track.notes]
    durations = [n.duration for n in track.notes]
    
    print(f"\n⏱️ Temps des notes:")
    print(f"  Min: {min(times)} ticks")
    print(f"  Max: {max(times)} ticks")
    print(f"  Première note: {times[0]} ticks")
    print(f"  Dernière note: {times[-1]} ticks")
    
    print(f"\n🎵 Durées:")
    print(f"  Min: {min(durations)} ticks")
    print(f"  Max: {max(durations)} ticks")
    print(f"  Moyenne: {sum(durations)/len(durations):.1f} ticks")
    
    print(f"\n📝 Premières 10 notes:")
    for i, note in enumerate(track.notes[:10]):
        beat = note.time / generated.ticks_per_quarter
        print(f"  Note {i+1}: time={note.time} ({beat:.2f} beats), dur={note.duration}, pitch={note.pitch}")
    
    # Calculer la durée totale attendue
    expected_duration = 12 * 4 * generated.ticks_per_quarter  # 12 mesures * 4 beats
    actual_duration = max(times)
    
    print(f"\n📏 Durée:")
    print(f"  Attendue (12 mesures): {expected_duration} ticks ({expected_duration/generated.ticks_per_quarter} beats)")
    print(f"  Réelle: {actual_duration} ticks ({actual_duration/generated.ticks_per_quarter:.1f} beats)")
    
    if actual_duration < expected_duration / 2:
        print(f"\n⚠️ PROBLÈME: Les notes sont compressées à {actual_duration/expected_duration*100:.1f}% de la durée attendue!")

# Sauvegarder pour inspection
generated.dump_midi('out/debug_single_segment.mid')
print(f"\n💾 Fichier sauvegardé: out/debug_single_segment.mid")
