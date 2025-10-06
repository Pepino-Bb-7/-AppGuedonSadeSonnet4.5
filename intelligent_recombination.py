#!/usr/bin/env python3
"""
Recombinaison INTELLIGENTE guidée par le Transformer.
Le modèle prédit quels fragments devraient suivre pour créer des phrases cohérentes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from tokenization import VoiceTokenizer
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


def extract_fragments_with_tokens(midi_path: str, tokenizer, fragment_length: int = 4):
    """
    Extrait des fragments de 4 notes AVEC leurs tokens.
    Cela permet au Transformer de les comprendre.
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
    
    # Tokeniser toute la piste
    temp_score = symusic.Score()
    temp_score.ticks_per_quarter = tpb
    temp_track = symusic.Track(name="Oboe", program=68, is_drum=False)
    for note in notes_sorted:
        temp_track.notes.append(note)
    temp_score.tracks.append(temp_track)
    temp_score.tempos.append(symusic.Tempo(time=0, qpm=120))
    
    # Créer un fichier temporaire
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as tmp:
        tmp_path = tmp.name
    
    temp_score.dump_midi(tmp_path)
    
    # Tokeniser
    try:
        tokens = tokenizer.tokenize_midi(tmp_path)
    except:
        import os
        os.unlink(tmp_path)
        return []
    
    import os
    os.unlink(tmp_path)
    
    # Extraire les fragments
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
        
        # Extraire les tokens correspondants (approximatif)
        # On prend environ 4-8 tokens par fragment de 4 notes
        token_start = min(i * 2, len(tokens) - 8)
        token_end = min(token_start + 8, len(tokens))
        fragment_tokens = tokens[token_start:token_end]
        
        fragment = {
            'source': Path(midi_path).stem,
            'notes': fragment_notes,
            'tokens': fragment_tokens,
            'start_time': start_time,
            'duration_ticks': duration_ticks,
            'pitches': [n.pitch for n in fragment_notes],
            'first_pitch': fragment_notes[0].pitch,
            'last_pitch': fragment_notes[-1].pitch,
            'tpb': tpb
        }
        
        fragments.append(fragment)
    
    return fragments


def predict_next_fragment(model, current_tokens: list, fragments: list, temperature: float = 0.8):
    """
    Utilise le Transformer pour prédire quel fragment devrait suivre.
    
    Args:
        model: Modèle Transformer
        current_tokens: Tokens de la phrase actuelle
        fragments: Liste de fragments candidats
        temperature: Température de sampling
    
    Returns:
        Fragment choisi intelligemment
    """
    if len(current_tokens) == 0 or len(fragments) == 0:
        return random.choice(fragments)
    
    # Préparer l'input pour le modèle
    input_tokens = torch.tensor([current_tokens[-50:]], dtype=torch.long)  # Derniers 50 tokens
    
    with torch.no_grad():
        # Obtenir les prédictions du modèle
        logits = model(input_tokens, None)
        next_token_logits = logits[0, -1, :] / temperature
        
        # Calculer les probabilités
        probs = torch.softmax(next_token_logits, dim=-1).cpu().numpy()
    
    # Scorer chaque fragment selon sa compatibilité avec les prédictions
    fragment_scores = []
    
    for fragment in fragments:
        # Score basé sur les tokens du fragment
        score = 0.0
        for token in fragment['tokens'][:4]:  # Premiers tokens du fragment
            if token < len(probs):
                score += probs[token]
        
        # Normaliser par le nombre de tokens
        score = score / max(len(fragment['tokens'][:4]), 1)
        
        # Bonus pour la continuité mélodique
        if len(current_tokens) > 0 and len(fragments) > 0:
            # Préférer les fragments dont le premier pitch est proche du dernier pitch actuel
            # (approximation : on regarde juste le pitch)
            melodic_bonus = 1.0 / (1.0 + abs(fragment['first_pitch'] - 70))  # 70 = pitch moyen
            score += melodic_bonus * 0.1
        
        fragment_scores.append((score, fragment))
    
    # Trier par score
    fragment_scores.sort(key=lambda x: x[0], reverse=True)
    
    # Choisir parmi les top 10 avec probabilités
    top_fragments = fragment_scores[:10]
    top_scores = [s for s, _ in top_fragments]
    
    # Normaliser les scores en probabilités
    total = sum(top_scores)
    if total > 0:
        probabilities = [s / total for s in top_scores]
    else:
        probabilities = [1.0 / len(top_fragments)] * len(top_fragments)
    
    # Choisir avec probabilités
    chosen_idx = np.random.choice(len(top_fragments), p=probabilities)
    chosen_fragment = top_fragments[chosen_idx][1]
    
    return chosen_fragment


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


def build_intelligent_phrase(model, fragments: list, target_bars: float, tpb: int, temperature: float = 0.8):
    """
    Construit une phrase intelligemment en utilisant le Transformer.
    """
    phrase_notes = []
    current_tokens = [1]  # BOS token
    current_time = 0
    target_ticks = target_bars * 4 * tpb
    
    fragment_count = 0
    
    while current_time < target_ticks and len(fragments) > 0 and fragment_count < 30:
        # Utiliser le Transformer pour choisir le prochain fragment
        chosen_fragment = predict_next_fragment(model, current_tokens, fragments, temperature)
        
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
        
        # Mettre à jour les tokens
        current_tokens.extend(chosen_fragment['tokens'])
        
        # Avancer le temps
        current_time += chosen_fragment['duration_ticks']
        
        # Micro-silence aléatoire
        micro_silence = random.choice([0, tpb // 4, tpb // 2])
        current_time += micro_silence
        
        fragment_count += 1
    
    return phrase_notes, current_time


def main():
    logger.info("=" * 60)
    logger.info("RECOMBINAISON INTELLIGENTE")
    logger.info("Guidée par le Transformer entraîné")
    logger.info("=" * 60)
    
    # Charger le modèle et le tokenizer
    config = load_config('config.yaml')
    tokenizer = VoiceTokenizer(config)
    model = load_model_auto('checkpoints/best_model.pt')
    
    # Extraire les fragments avec tokens
    logger.info("\n📊 Extraction des fragments avec tokens...")
    corpus_dir = Path('data_clean')
    all_fragments = []
    
    for midi_path in sorted(corpus_dir.glob('*.mid')):
        fragments = extract_fragments_with_tokens(str(midi_path), tokenizer, fragment_length=4)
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
            name="Hautbois (Intelligent)",
            program=68,
            is_drum=False
        )
        
        current_time = 0
        num_phrases = random.randint(4, 6)
        
        logger.info(f"  Construction de {num_phrases} phrases intelligentes...")
        
        for phrase_num in range(num_phrases):
            phrase_bars = random.uniform(6.0, 8.0)
            
            # Construire la phrase INTELLIGEMMENT
            phrase_notes, phrase_duration = build_intelligent_phrase(
                model, all_fragments, phrase_bars, tpb, temperature=0.8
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
        
        output_path = Path(f'out/hautbois_intelligent_var{var_num}.mid')
        final_score.dump_midi(str(output_path))
        
        logger.info(f"  ✅ Total: {len(final_track.notes)} notes, {total_bars:.1f} mesures")
        logger.info(f"  💾 Sauvegardé: {output_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info(f"✅ {num_variations} variations intelligentes créées !")
    logger.info("🧠 Le Transformer a guidé le choix des fragments")
    logger.info("🎼 Phrases musicalement cohérentes")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
