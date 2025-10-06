"""Multi-voice context summarization."""
import symusic
import partitura as pt
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import logging
import json
import numpy as np
from collections import Counter

logger = logging.getLogger(__name__)


class ContextSummarizer:
    """Create compact context summaries from non-target voices."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize context summarizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.context_config = config.get('context_summary', {})
        self.target_voice = config.get('dataset', {}).get('target_voice', 'Hautbois')
        self.features = self.context_config.get('features', {})
        
        # Register ranges for classification
        self.register_ranges = {
            'grave': (0, 60),
            'medium': (60, 72),
            'aigu': (72, 127)
        }
        
        logger.info("Initialized context summarizer")
    
    def extract_context_from_score(self, score: symusic.Score, 
                                   target_track_name: str,
                                   start_time: int = 0,
                                   end_time: Optional[int] = None) -> Dict[str, Any]:
        """
        Extract context summary from all non-target tracks.
        
        Args:
            score: symusic.Score object
            target_track_name: Name of target track to exclude
            start_time: Start time in ticks
            end_time: End time in ticks (None = end of score)
            
        Returns:
            Context summary dictionary
        """
        if end_time is None:
            end_time = max(
                max((note.time + note.duration for note in track.notes), default=0)
                for track in score.tracks
            )
        
        # Collect notes from non-target tracks
        context_notes = []
        for track in score.tracks:
            if target_track_name.lower() not in track.name.lower():
                for note in track.notes:
                    if start_time <= note.time < end_time:
                        context_notes.append({
                            'time': note.time,
                            'pitch': note.pitch,
                            'duration': note.duration,
                            'velocity': note.velocity,
                            'track': track.name
                        })
        
        # Create beat-level summary
        tpb = score.ticks_per_quarter
        num_beats = int((end_time - start_time) / tpb) + 1
        
        beat_summaries = []
        for beat_idx in range(num_beats):
            beat_start = start_time + beat_idx * tpb
            beat_end = beat_start + tpb
            
            beat_summary = self._summarize_beat(
                context_notes, 
                beat_start, 
                beat_end
            )
            beat_summaries.append(beat_summary)
        
        context = {
            'start_time': start_time,
            'end_time': end_time,
            'num_beats': num_beats,
            'beat_summaries': beat_summaries,
            'overall_stats': self._compute_overall_stats(context_notes)
        }
        
        return context
    
    def _summarize_beat(self, notes: List[Dict], 
                       beat_start: int, beat_end: int) -> Dict[str, Any]:
        """
        Summarize notes within a single beat.
        
        Args:
            notes: List of note dictionaries
            beat_start: Beat start time in ticks
            beat_end: Beat end time in ticks
            
        Returns:
            Beat summary dictionary
        """
        # Filter notes in this beat
        beat_notes = [n for n in notes if beat_start <= n['time'] < beat_end]
        
        summary = {
            'num_notes': len(beat_notes),
            'density': len(beat_notes),  # Simple density measure
        }
        
        if len(beat_notes) == 0:
            summary['register_profile'] = {'grave': 0, 'medium': 0, 'aigu': 0}
            summary['pitch_class_histogram'] = [0] * 12
            summary['has_long_sustains'] = False
            summary['avg_velocity'] = 0
            return summary
        
        # Register profile
        if self.features.get('register_profile', False):
            register_counts = {'grave': 0, 'medium': 0, 'aigu': 0}
            for note in beat_notes:
                for register, (low, high) in self.register_ranges.items():
                    if low <= note['pitch'] < high:
                        register_counts[register] += 1
                        break
            summary['register_profile'] = register_counts
        
        # Pitch class histogram
        if self.features.get('pitch_class_histogram', False):
            pc_counts = [0] * 12
            for note in beat_notes:
                pc = note['pitch'] % 12
                pc_counts[pc] += 1
            summary['pitch_class_histogram'] = pc_counts
        
        # Long sustains
        if self.features.get('long_sustains_flag', False):
            max_duration = max(n['duration'] for n in beat_notes)
            # Consider long if > 1 beat
            summary['has_long_sustains'] = max_duration > (beat_end - beat_start)
        
        # Average velocity (accent profile)
        if self.features.get('accent_profile', False):
            avg_vel = sum(n['velocity'] for n in beat_notes) / len(beat_notes)
            summary['avg_velocity'] = int(avg_vel)
        
        return summary
    
    def _compute_overall_stats(self, notes: List[Dict]) -> Dict[str, Any]:
        """
        Compute overall statistics for context.
        
        Args:
            notes: List of note dictionaries
            
        Returns:
            Statistics dictionary
        """
        if len(notes) == 0:
            return {
                'total_notes': 0,
                'avg_pitch': 0,
                'pitch_range': [0, 0],
                'avg_velocity': 0,
            }
        
        pitches = [n['pitch'] for n in notes]
        velocities = [n['velocity'] for n in notes]
        
        stats = {
            'total_notes': len(notes),
            'avg_pitch': float(np.mean(pitches)),
            'pitch_range': [int(min(pitches)), int(max(pitches))],
            'avg_velocity': float(np.mean(velocities)),
        }
        
        return stats
    
    def save_context(self, context: Dict[str, Any], output_path: str):
        """
        Save context summary to file.
        
        Args:
            context: Context summary dictionary
            output_path: Output file path
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(context, f, indent=2)
        
        logger.info(f"Saved context summary to {output_path}")
    
    def load_context(self, context_path: str) -> Dict[str, Any]:
        """
        Load context summary from file.
        
        Args:
            context_path: Path to context file
            
        Returns:
            Context summary dictionary
        """
        with open(context_path, 'r', encoding='utf-8') as f:
            context = json.load(f)
        
        return context
    
    def process_corpus(self, input_dir: str, output_dir: str,
                      analysis_dir: Optional[str] = None) -> List[str]:
        """
        Process corpus and create context summaries.
        
        Args:
            input_dir: Directory with normalized MIDI files
            output_dir: Directory for context files
            analysis_dir: Optional directory with analysis JSON files
            
        Returns:
            List of output context file paths
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        processed = []
        midi_files = list(input_path.glob("*.mid")) + list(input_path.glob("*.midi"))
        
        logger.info(f"Creating context summaries for {len(midi_files)} MIDI files")
        
        for midi_file in midi_files:
            try:
                # Load score
                score = symusic.Score(str(midi_file))
                
                # Extract context
                context = self.extract_context_from_score(
                    score, 
                    self.target_voice
                )
                
                # Save context
                output_file = output_path / f"{midi_file.stem}_context.json"
                self.save_context(context, str(output_file))
                
                processed.append(str(output_file))
                
            except Exception as e:
                logger.error(f"Failed to create context for {midi_file}: {e}")
                continue
        
        logger.info(f"Successfully created context for {len(processed)}/{len(midi_files)} files")
        return processed
    
    def context_to_embedding(self, context: Dict[str, Any]) -> np.ndarray:
        """
        Convert context summary to fixed-size embedding vector.
        
        Args:
            context: Context summary dictionary
            
        Returns:
            Numpy array embedding
        """
        # Flatten beat summaries into feature vector
        features = []
        
        for beat_summary in context['beat_summaries']:
            # Density
            features.append(beat_summary['num_notes'])
            
            # Register profile
            if 'register_profile' in beat_summary:
                features.extend([
                    beat_summary['register_profile']['grave'],
                    beat_summary['register_profile']['medium'],
                    beat_summary['register_profile']['aigu'],
                ])
            
            # Pitch class histogram (compressed)
            if 'pitch_class_histogram' in beat_summary:
                # Use only first 6 values for compression
                features.extend(beat_summary['pitch_class_histogram'][:6])
            
            # Long sustains flag
            if 'has_long_sustains' in beat_summary:
                features.append(1 if beat_summary['has_long_sustains'] else 0)
            
            # Velocity
            if 'avg_velocity' in beat_summary:
                features.append(beat_summary['avg_velocity'] / 127.0)
        
        return np.array(features, dtype=np.float32)
