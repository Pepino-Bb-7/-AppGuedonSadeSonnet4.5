"""MIDI ingestion and normalization using symusic."""
import symusic
from pathlib import Path
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class MIDIIngestion:
    """Handle MIDI file ingestion and normalization with symusic."""
    
    def __init__(self, base_tpb: int = 480):
        """
        Initialize MIDI ingestion.
        
        Args:
            base_tpb: Target ticks per beat for normalization
        """
        self.base_tpb = base_tpb
    
    def load_midi(self, filepath: str) -> symusic.Score:
        """
        Load MIDI file using symusic.
        
        Args:
            filepath: Path to MIDI file
            
        Returns:
            symusic.Score object
        """
        try:
            score = symusic.Score(filepath)
            logger.info(f"Loaded {filepath}: {len(score.tracks)} tracks, TPB={score.ticks_per_quarter}")
            return score
        except Exception as e:
            logger.error(f"Failed to load {filepath}: {e}")
            raise
    
    def normalize_score(self, score: symusic.Score) -> symusic.Score:
        """
        Normalize MIDI score: unify TPB, fix overlaps, remove duplicates.
        
        Args:
            score: Input symusic.Score
            
        Returns:
            Normalized symusic.Score
        """
        # Resample to target TPB
        if score.ticks_per_quarter != self.base_tpb:
            score = score.resample(self.base_tpb)
            logger.info(f"Resampled to TPB={self.base_tpb}")
        
        # Sort notes by time
        for track in score.tracks:
            track.notes.sort(key=lambda n: (n.time, n.pitch))
        
        # Remove overlapping notes and duplicates
        for track in score.tracks:
            cleaned_notes = self._remove_overlaps_and_duplicates(track.notes)
            track.notes = cleaned_notes
        
        logger.info(f"Normalized score: {len(score.tracks)} tracks")
        return score
    
    def _remove_overlaps_and_duplicates(self, notes):
        """
        Remove overlapping notes and duplicates on same pitch.
        
        Args:
            notes: List of notes
            
        Returns:
            Cleaned note list
        """
        if len(notes) == 0:
            return notes
        
        # Convert to list for processing
        notes_list = list(notes)
        
        # Group by pitch
        pitch_groups = {}
        for note in notes_list:
            if note.pitch not in pitch_groups:
                pitch_groups[note.pitch] = []
            pitch_groups[note.pitch].append(note)
        
        # Clean each pitch group
        cleaned = []
        for pitch, pitch_notes in pitch_groups.items():
            pitch_notes.sort(key=lambda n: n.time)
            
            current_end = -1
            for note in pitch_notes:
                # Skip if duplicate or overlapping
                if note.time < current_end:
                    # Overlapping - truncate previous or skip
                    continue
                
                cleaned.append(note)
                current_end = note.time + note.duration
        
        cleaned.sort(key=lambda n: (n.time, n.pitch))
        return cleaned
    
    def save_normalized(self, score: symusic.Score, output_path: str):
        """
        Save normalized MIDI file.
        
        Args:
            score: Normalized score
            output_path: Output file path
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        score.dump_midi(str(output_file))
        logger.info(f"Saved normalized MIDI to {output_path}")
    
    def process_corpus(self, input_dir: str, output_dir: str) -> List[Tuple[str, str]]:
        """
        Process entire corpus of MIDI files.
        
        Args:
            input_dir: Directory containing input MIDI files
            output_dir: Directory for normalized output
            
        Returns:
            List of (input_path, output_path) tuples
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        processed = []
        midi_files = list(input_path.glob("*.mid")) + list(input_path.glob("*.midi"))
        
        logger.info(f"Processing {len(midi_files)} MIDI files from {input_dir}")
        
        for midi_file in midi_files:
            try:
                # Load and normalize
                score = self.load_midi(str(midi_file))
                normalized = self.normalize_score(score)
                
                # Save with same name
                output_file = output_path / f"{midi_file.stem}.mid"
                self.save_normalized(normalized, str(output_file))
                
                processed.append((str(midi_file), str(output_file)))
                
            except Exception as e:
                logger.error(f"Failed to process {midi_file}: {e}")
                continue
        
        logger.info(f"Successfully processed {len(processed)}/{len(midi_files)} files")
        return processed
    
    def get_score_info(self, score: symusic.Score) -> dict:
        """
        Extract basic information from score.
        
        Args:
            score: symusic.Score object
            
        Returns:
            Dictionary with score metadata
        """
        info = {
            'tpb': score.ticks_per_quarter,
            'num_tracks': len(score.tracks),
            'track_names': [track.name for track in score.tracks],
            'total_notes': sum(len(track.notes) for track in score.tracks),
            'time_signatures': [(ts.time, ts.numerator, ts.denominator) 
                               for ts in score.time_signatures],
            'tempos': [(tempo.time, tempo.qpm) for tempo in score.tempos],
        }
        
        # Calculate duration
        if score.tracks:
            max_end = max(
                max((note.time + note.duration for note in track.notes), default=0)
                for track in score.tracks
            )
            info['duration_ticks'] = max_end
            info['duration_quarters'] = max_end / score.ticks_per_quarter
        
        return info
