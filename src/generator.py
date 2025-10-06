"""MIDI generation and inference module."""
import symusic
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
import json
import random
import numpy as np
import torch

from transformer_model import TransformerDecoder, ContextConditionedTransformer

logger = logging.getLogger(__name__)


class MIDIGenerator:
    """Handle MIDI generation based on context and constraints."""
    
    def __init__(self, config: Dict[str, Any], tokenizer=None, model=None, device='cpu'):
        """
        Initialize generator.
        
        Args:
            config: Configuration dictionary
            tokenizer: Optional tokenizer instance
            model: Optional trained Transformer model
            device: Device for model inference ('cpu' or 'cuda')
        """
        self.config = config
        self.inference_config = config.get('inference', {})
        self.target_voice = config.get('dataset', {}).get('target_voice', 'Hautbois')
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        
        # Move model to device if provided
        if self.model is not None:
            self.model = self.model.to(device)
            self.model.eval()
            self.use_model = True
            logger.info(f"Using Transformer model for generation on {device}")
        else:
            self.use_model = False
            logger.info("Using rule-based generation (no model provided)")
        
        # Sampling parameters
        self.temperature = self.inference_config.get('sampling', {}).get('temperature', 0.9)
        self.top_p = self.inference_config.get('sampling', {}).get('top_p', 0.9)
        self.max_bars = self.inference_config.get('max_bars', 12)
        
        # Instrument range
        instrument_ranges = config.get('dataset', {}).get('instrument_ranges', {})
        self.pitch_range = instrument_ranges.get(self.target_voice, [60, 81])
        
        logger.info(f"Initialized generator for {self.target_voice}")
    
    def generate_from_template(self, template_score: symusic.Score,
                               target_track_idx: int,
                               num_bars: int = None) -> symusic.Score:
        """
        Generate new content for target track based on template.
        
        Args:
            template_score: Template score with context tracks
            target_track_idx: Index of target track to regenerate
            num_bars: Number of bars to generate (None = auto-detect from template)
            
        Returns:
            New score with generated target track
        """
        # Clone the score
        new_score = self._clone_score(template_score)
        
        # Get time range
        tpb = new_score.ticks_per_quarter
        # Assume 4/4 time signature for simplicity
        ticks_per_bar = tpb * 4
        
        # Auto-detect number of bars if not specified
        if num_bars is None:
            # Calculate from the longest track in the template
            max_time = 0
            for track in template_score.tracks:
                if len(track.notes) > 0:
                    track_end = max(note.time + note.duration for note in track.notes)
                    max_time = max(max_time, track_end)
            
            num_bars = int(max_time / ticks_per_bar) + 1
            
            # Limit to max_bars from config to avoid exceeding model capacity
            max_allowed = self.max_bars
            if num_bars > max_allowed:
                logger.warning(f"Template has {num_bars} bars, limiting to {max_allowed} bars (model capacity)")
                num_bars = max_allowed
            else:
                logger.info(f"Auto-detected {num_bars} bars from template (max_time={max_time}, tpb={tpb})")
        
        end_time = num_bars * ticks_per_bar
        
        # Generate new notes for target track
        generated_notes = self._generate_notes(
            new_score,
            target_track_idx,
            0,
            end_time,
            tpb
        )
        
        # Replace notes in target track
        new_score.tracks[target_track_idx].notes = generated_notes
        
        logger.info(f"Generated {len(generated_notes)} notes for {num_bars} bars")
        return new_score
    
    def _clone_score(self, score: symusic.Score) -> symusic.Score:
        """Clone a symusic score."""
        # Create new score with same properties
        new_score = symusic.Score()
        new_score.ticks_per_quarter = score.ticks_per_quarter
        
        # Copy tracks
        for track in score.tracks:
            new_track = symusic.Track(
                name=track.name,
                program=track.program,
                is_drum=track.is_drum
            )
            # Copy notes
            for note in track.notes:
                new_track.notes.append(symusic.Note(
                    time=note.time,
                    duration=note.duration,
                    pitch=note.pitch,
                    velocity=note.velocity
                ))
            new_score.tracks.append(new_track)
        
        # Copy time signatures
        for ts in score.time_signatures:
            new_score.time_signatures.append(symusic.TimeSignature(
                time=ts.time,
                numerator=ts.numerator,
                denominator=ts.denominator
            ))
        
        # Copy tempos
        for tempo in score.tempos:
            new_score.tempos.append(symusic.Tempo(
                time=tempo.time,
                qpm=tempo.qpm
            ))
        
        return new_score
    def _generate_notes(self, score: symusic.Score,
                       target_track_idx: int,
                       start_time: int,
                       end_time: int,
                       tpb: int,
                       context: Optional[torch.Tensor] = None):
        """
        Generate notes for target track.
        
        Uses Transformer model if available, otherwise falls back to rule-based generation.
        
        Args:
            score: Score with context
            target_track_idx: Target track index
            start_time: Start time in ticks
            end_time: End time in ticks
            tpb: Ticks per beat
            context: Optional context tensor for model
            
        Returns:
            Generated note list
        """
        if self.use_model and self.tokenizer is not None:
            return self._generate_notes_with_model(
                score, target_track_idx, start_time, end_time, tpb, context
            )
        else:
            return self._generate_notes_rule_based(
                score, target_track_idx, start_time, end_time, tpb
            )
    
    def _generate_notes_with_model(
        self,
        score: symusic.Score,
        target_track_idx: int,
        start_time: int,
        end_time: int,
        tpb: int,
        context: Optional[torch.Tensor] = None
    ):
        """
        Generate notes using Transformer model.
        
        Args:
            score: Score with context
            target_track_idx: Target track index
            start_time: Start time in ticks
            end_time: End time in ticks
            tpb: Ticks per beat
            context: Optional context tensor
            
        Returns:
            Generated note list
        """
        # Start with BOS token or first bar token
        start_tokens = torch.tensor([[1]], dtype=torch.long).to(self.device)  # Assume 1 is BOS
        
        # Calculate max length based on bars
        num_bars = (end_time - start_time) // (tpb * 4)
        max_length = num_bars * 50  # Rough estimate: ~50 tokens per bar
        
        # Generate tokens
        with torch.no_grad():
            if hasattr(self.model, 'generate'):
                generated_tokens = self.model.generate(
                    start_tokens=start_tokens,
                    context=context,
                    max_length=max_length,
                    temperature=self.temperature,
                    top_p=self.top_p
                )
            else:
                # Use decoder's generate method
                generated_tokens = self.model.decoder.generate(
                    start_tokens=start_tokens,
                    context=context,
                    max_length=max_length,
                    temperature=self.temperature,
                    top_p=self.top_p
                )
        
        # Convert tokens to MIDI notes
        tokens_list = generated_tokens[0].cpu().tolist()
        notes = self._tokens_to_notes(tokens_list, start_time, end_time, tpb)
        
        logger.info(f"Generated {len(notes)} notes with Transformer model")
        return notes
    
    def _tokens_to_notes(
        self,
        tokens: List[int],
        start_time: int,
        end_time: int,
        tpb: int
    ):
        """
        Convert tokens to MIDI notes.
        
        Args:
            tokens: List of token IDs
            start_time: Start time in ticks
            end_time: End time in ticks
            tpb: Ticks per beat
            
        Returns:
            Note list
        """
        notes = []
        
        if self.tokenizer is None:
            logger.warning("No tokenizer available for token-to-note conversion")
            return notes
        
        try:
            # Convert tokens back to MIDI using miditok
            # Create temporary MIDI from tokens
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as tmp:
                tmp_path = tmp.name
            
            # Use miditok to convert tokens to MIDI
            self.tokenizer.tokens_to_midi([tokens], tmp_path)
            
            # Load the generated MIDI
            midi = symusic.Score(tmp_path)
            
            # Clean up temp file
            import os
            os.unlink(tmp_path)
            
            # Extract notes from generated MIDI
            if len(midi.tracks) > 0 and len(midi.tracks[0].notes) > 0:
                # miditok génère avec son propre TPB, on doit convertir au TPB du template
                miditok_tpb = midi.ticks_per_quarter
                target_tpb = tpb
                
                # Ratio de conversion TPB
                tpb_ratio = target_tpb / miditok_tpb if miditok_tpb > 0 else 1.0
                
                logger.info(f"Converting miditok TPB {miditok_tpb} → {target_tpb} (ratio={tpb_ratio:.2f})")
                
                for note in midi.tracks[0].notes:
                    # Convertir les temps et durées en gardant les proportions rythmiques
                    adjusted_note = symusic.Note(
                        time=int(note.time * tpb_ratio) + start_time,
                        duration=int(note.duration * tpb_ratio),
                        pitch=note.pitch,
                        velocity=note.velocity
                    )
                    notes.append(adjusted_note)
                
                logger.info(f"Successfully converted {len(notes)} notes from tokens")
        
        except Exception as e:
            logger.error(f"Failed to convert tokens to notes: {e}")
            # Fallback to rule-based
            logger.warning("Using rule-based fallback")
            return self._generate_notes_rule_based(
                None, 0, start_time, start_time + tpb * 48, tpb
            )
        
        return notes
    
    def _generate_notes_rule_based(
        self,
        score: Optional[symusic.Score],
        target_track_idx: int,
        start_time: int,
        end_time: int,
        tpb: int
    ):
        """
        Generate notes using rule-based approach (fallback).
        
        Args:
            score: Score with context (optional)
            target_track_idx: Target track index
            start_time: Start time in ticks
            end_time: End time in ticks
            tpb: Ticks per beat
            
        Returns:
            Generated note list
        """
        notes = []
        
        # Simple melodic generation based on context
        current_time = start_time
        min_pitch, max_pitch = self.pitch_range
        
        # Start with middle of range
        current_pitch = (min_pitch + max_pitch) // 2
        
        # Generate notes
        while current_time < end_time:
            # Random duration (quarter, eighth, half note)
            duration_choices = [tpb, tpb // 2, tpb * 2, tpb // 4]
            duration = random.choice(duration_choices)
            
            # Random pitch movement (step-wise motion preferred)
            pitch_change = random.choices(
                [-2, -1, 0, 1, 2, 3, -3],
                weights=[0.15, 0.25, 0.1, 0.25, 0.15, 0.05, 0.05]
            )[0]
            
            current_pitch = max(min_pitch, min(max_pitch, current_pitch + pitch_change))
            
            # Random velocity
            velocity = random.randint(60, 100)
            
            # Create note
            note = symusic.Note(
                time=current_time,
                duration=duration,
                pitch=current_pitch,
                velocity=velocity
            )
            notes.append(note)
            
            # Advance time
            current_time += duration
            
            # Occasional rest
            if random.random() < 0.2:
                current_time += tpb // 4
        
        logger.info(f"Generated {len(notes)} notes (rule-based)")
        return notes
    
    def generate_from_scratch(self, num_bars: int = 12,
                            time_signature: Tuple[int, int] = (4, 4),
                            tempo: int = 120) -> symusic.Score:
        """
        Generate a new score from scratch.
        
        Args:
            num_bars: Number of bars to generate
            time_signature: Time signature tuple (numerator, denominator)
            tempo: Tempo in BPM
            
        Returns:
            Generated score
        """
        # Create new score
        tpb = 480
        score = symusic.Score(ticks_per_quarter=tpb)
        
        # Add tempo
        score.tempos.append(symusic.Tempo(time=0, qpm=tempo))
        
        # Add time signature
        score.time_signatures.append(symusic.TimeSignature(
            time=0,
            numerator=time_signature[0],
            denominator=time_signature[1]
        ))
        
        # Create target track
        target_track = symusic.Track(
            name=self.target_voice,
            program=68,  # Oboe
            is_drum=False
        )
        
        # Generate notes
        ticks_per_bar = tpb * time_signature[0]
        end_time = num_bars * ticks_per_bar
        
        notes = self._generate_notes(score, 0, 0, end_time, tpb)
        target_track.notes = notes
        
        score.tracks.append(target_track)
        
        logger.info(f"Generated score from scratch: {num_bars} bars, {len(notes)} notes")
        return score
    
    def save_generated(self, score: symusic.Score, output_path: str,
                      metadata: Optional[Dict[str, Any]] = None):
        """
        Save generated MIDI file.
        
        Args:
            score: Generated score
            output_path: Output file path
            metadata: Optional metadata (saved in metadata/ folder, not in out/)
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Save MIDI in out/ folder
        score.dump_midi(str(output_file))
        
        # Save metadata in separate metadata/ folder (not in out/)
        if metadata:
            metadata_dir = Path('metadata')
            metadata_dir.mkdir(exist_ok=True)
            meta_file = metadata_dir / f"{output_file.stem}.json"
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Saved metadata to {meta_file}")
        
        logger.info(f"Saved generated MIDI to {output_path}")
    
    def generate_variations(self, template_path: str, 
                          num_variations: int = 3,
                          output_dir: str = "./out") -> List[str]:
        """
        Generate multiple variations from a template.
        
        Args:
            template_path: Path to template MIDI file
            num_variations: Number of variations to generate
            output_dir: Output directory
            
        Returns:
            List of output file paths
        """
        # Load template
        template = symusic.Score(template_path)
        
        # Find target track - handle multiple possible names
        target_patterns = [
            'hautbois',
            'hautbois/cor anglais',
            'hautbois_cor anglais',
            'oboe',
            'cor anglais'
        ]
        
        target_idx = None
        for idx, track in enumerate(template.tracks):
            track_name_lower = track.name.lower().strip()
            for pattern in target_patterns:
                if pattern in track_name_lower:
                    target_idx = idx
                    logger.info(f"Found target track '{track.name}' at index {idx}")
                    break
            if target_idx is not None:
                break
        
        if target_idx is None:
            logger.warning(f"Target voice not found in template. Using track 0")
            target_idx = 0
        
        # Generate variations
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        generated_files = []
        template_name = Path(template_path).stem
        
        for i in range(num_variations):
            # Set random seed for reproducibility
            random.seed(42 + i)
            np.random.seed(42 + i)
            
            # Generate (None = auto-detect length from template)
            generated = self.generate_from_template(
                template,
                target_idx,
                num_bars=None  # Auto-detect from template
            )
            
            # Save
            output_file = output_path / f"{template_name}_var{i+1}.mid"
            metadata = {
                'template': template_path,
                'variation': i + 1,
                'target_voice': self.target_voice,
                'num_bars': self.max_bars,
            }
            self.save_generated(generated, str(output_file), metadata)
            
            generated_files.append(str(output_file))
        
        logger.info(f"Generated {len(generated_files)} variations")
        return generated_files
    
    def batch_generate(self, input_dir: str, output_dir: str,
                      variations_per_file: int = 1) -> List[str]:
        """
        Batch generate from all files in input directory.
        
        Args:
            input_dir: Directory with template MIDI files
            output_dir: Output directory
            variations_per_file: Number of variations per template
            
        Returns:
            List of all generated file paths
        """
        input_path = Path(input_dir)
        midi_files = list(input_path.glob("*.mid")) + list(input_path.glob("*.midi"))
        
        all_generated = []
        
        logger.info(f"Batch generating from {len(midi_files)} templates")
        
        for midi_file in midi_files:
            try:
                generated = self.generate_variations(
                    str(midi_file),
                    variations_per_file,
                    output_dir
                )
                all_generated.extend(generated)
                
            except Exception as e:
                logger.error(f"Failed to generate from {midi_file}: {e}")
                continue
        
        logger.info(f"Batch generation complete: {len(all_generated)} files")
        return all_generated
