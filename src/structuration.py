"""Score structuration using partitura: measures, voices, windowing."""
import partitura as pt
import symusic
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import logging
import json
import numpy as np

logger = logging.getLogger(__name__)


class ScoreStructuration:
    """Handle score structuration with partitura."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize score structuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.windowing_config = config.get('windowing', {})
        self.window_length = self.windowing_config.get('length_bars', 12)
        self.window_stride = self.windowing_config.get('stride_bars', 4)
        self.context_halo = self.windowing_config.get('context_halo_bars', 1)
        self.target_voice = config.get('dataset', {}).get('target_voice', 'Hautbois')
        self.track_order = config.get('dataset', {}).get('order_of_tracks', [])
    
    def load_score_partitura(self, filepath: str) -> pt.score.Part:
        """
        Load MIDI file with partitura.
        
        Args:
            filepath: Path to MIDI file
            
        Returns:
            partitura Part object
        """
        try:
            part = pt.load_score_midi(filepath)
            logger.info(f"Loaded with partitura: {filepath}")
            return part
        except Exception as e:
            logger.error(f"Failed to load with partitura {filepath}: {e}")
            raise
    
    def extract_measures(self, part: pt.score.Part) -> List[Dict[str, Any]]:
        """
        Extract measure information from part.
        
        Args:
            part: partitura Part object
            
        Returns:
            List of measure dictionaries
        """
        measures = []
        
        # Get time signatures and measure map
        time_sigs = part.time_signature_map
        
        # Iterate through measures
        for measure_num, measure in enumerate(part.iter_all(pt.score.Measure), start=1):
            measure_info = {
                'number': measure_num,
                'start_time': measure.start.t,
                'end_time': measure.end.t,
                'start_quarter': measure.start.t,
                'end_quarter': measure.end.t,
            }
            
            # Get time signature for this measure
            ts = time_sigs(measure.start.t)
            if ts:
                measure_info['time_signature'] = (ts[0], ts[1])
            
            measures.append(measure_info)
        
        logger.info(f"Extracted {len(measures)} measures")
        return measures
    
    def identify_voices(self, part: pt.score.Part) -> Dict[str, List]:
        """
        Identify and separate voices/tracks.
        
        Args:
            part: partitura Part object
            
        Returns:
            Dictionary mapping voice names to note lists
        """
        voices = {}
        
        # Get all notes
        notes = list(part.iter_all(pt.score.Note))
        
        # Group by track/staff if available
        # For now, simple implementation - can be enhanced
        voices['all'] = notes
        
        logger.info(f"Identified {len(voices)} voice groups with {len(notes)} total notes")
        return voices
    
    def create_windows(self, measures: List[Dict[str, Any]], 
                      part: pt.score.Part) -> List[Dict[str, Any]]:
        """
        Create sliding windows over measures.
        
        Args:
            measures: List of measure dictionaries
            part: partitura Part object
            
        Returns:
            List of window dictionaries
        """
        windows = []
        num_measures = len(measures)
        
        window_id = 0
        for start_idx in range(0, num_measures, self.window_stride):
            end_idx = min(start_idx + self.window_length, num_measures)
            
            if end_idx - start_idx < self.window_length // 2:
                # Skip if window too short
                break
            
            # Define window with halo
            halo_start_idx = max(0, start_idx - self.context_halo)
            halo_end_idx = min(num_measures, end_idx + self.context_halo)
            
            window = {
                'id': window_id,
                'start_measure': start_idx + 1,
                'end_measure': end_idx,
                'num_measures': end_idx - start_idx,
                'halo_start_measure': halo_start_idx + 1,
                'halo_end_measure': halo_end_idx,
                'start_time': measures[start_idx]['start_time'],
                'end_time': measures[end_idx - 1]['end_time'],
                'halo_start_time': measures[halo_start_idx]['start_time'],
                'halo_end_time': measures[halo_end_idx - 1]['end_time'],
            }
            
            # Extract notes in this window
            window_notes = self._extract_window_notes(
                part, 
                window['start_time'], 
                window['end_time']
            )
            window['num_notes'] = len(window_notes)
            
            windows.append(window)
            window_id += 1
        
        logger.info(f"Created {len(windows)} windows")
        return windows
    
    def _extract_window_notes(self, part: pt.score.Part, 
                             start_time: float, end_time: float) -> List:
        """
        Extract notes within time window.
        
        Args:
            part: partitura Part object
            start_time: Window start time
            end_time: Window end time
            
        Returns:
            List of notes in window
        """
        notes = []
        for note in part.iter_all(pt.score.Note):
            if start_time <= note.start.t < end_time:
                notes.append(note)
        return notes
    
    def analyze_score(self, filepath: str) -> Dict[str, Any]:
        """
        Complete analysis of a score.
        
        Args:
            filepath: Path to MIDI file
            
        Returns:
            Analysis dictionary
        """
        try:
            part = self.load_score_partitura(filepath)
            measures = self.extract_measures(part)
            voices = self.identify_voices(part)
            windows = self.create_windows(measures, part)
            
            analysis = {
                'filepath': filepath,
                'num_measures': len(measures),
                'measures': measures,
                'voices': {k: len(v) for k, v in voices.items()},
                'windows': windows,
                'num_windows': len(windows),
            }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Failed to analyze {filepath}: {e}")
            raise
    
    def save_analysis(self, analysis: Dict[str, Any], output_path: str):
        """
        Save analysis to JSON file.
        
        Args:
            analysis: Analysis dictionary
            output_path: Output file path
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved analysis to {output_path}")
    
    def process_corpus(self, input_dir: str, output_dir: str) -> List[str]:
        """
        Process entire corpus and create analyses.
        
        Args:
            input_dir: Directory with normalized MIDI files
            output_dir: Directory for analysis JSON files
            
        Returns:
            List of output file paths
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        processed = []
        midi_files = list(input_path.glob("*.mid")) + list(input_path.glob("*.midi"))
        
        logger.info(f"Analyzing {len(midi_files)} MIDI files")
        
        for midi_file in midi_files:
            try:
                analysis = self.analyze_score(str(midi_file))
                
                output_file = output_path / f"{midi_file.stem}_analysis.json"
                self.save_analysis(analysis, str(output_file))
                
                processed.append(str(output_file))
                
            except Exception as e:
                logger.error(f"Failed to analyze {midi_file}: {e}")
                continue
        
        logger.info(f"Successfully analyzed {len(processed)}/{len(midi_files)} files")
        return processed
