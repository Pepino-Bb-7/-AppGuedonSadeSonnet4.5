"""Tokenization using miditok for target voice."""
from miditok import REMI, TokenizerConfig
from miditok.pytorch_data import DatasetMIDI
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
import json
import symusic

logger = logging.getLogger(__name__)


class VoiceTokenizer:
    """Handle tokenization of target voice using miditok."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize tokenizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.tokenization_config = config.get('tokenization', {})
        self.target_voice = config.get('dataset', {}).get('target_voice', 'Hautbois')
        self.pitch_range = self.tokenization_config.get('pitch_range_enforce', {}).get('target', [60, 81])
        
        # Create miditok config
        self.tokenizer_config = self._create_tokenizer_config()
        self.tokenizer = REMI(self.tokenizer_config)
        
        logger.info(f"Initialized tokenizer for {self.target_voice}")
    
    def _create_tokenizer_config(self) -> TokenizerConfig:
        """
        Create miditok TokenizerConfig from app config.
        
        Returns:
            TokenizerConfig object
        """
        # Extract vocabulary settings
        vocab_config = self.tokenization_config.get('vocabulary', {})
        
        config = TokenizerConfig(
            pitch_range=tuple(self.pitch_range),
            beat_res={(0, 4): 8, (4, 12): 4},  # Resolution per beat range
            num_velocities=32,
            use_chords=False,
            use_rests=True,
            use_tempos=True,
            use_time_signatures=True,
            use_programs=False,
            num_tempos=32,
            tempo_range=(40, 250),
        )
        
        return config
    
    def tokenize_score(self, midi_path: str) -> List[List[int]]:
        """
        Tokenize a MIDI file.
        
        Args:
            midi_path: Path to MIDI file
            
        Returns:
            List of token sequences (one per track)
        """
        try:
            # Load with symusic first
            score = symusic.Score(midi_path)
            
            # Convert to miditok format and tokenize
            tokens = self.tokenizer(score)
            
            logger.info(f"Tokenized {midi_path}: {len(tokens)} token sequences")
            return tokens
            
        except Exception as e:
            logger.error(f"Failed to tokenize {midi_path}: {e}")
            raise
    
    def extract_target_voice_tokens(self, tokens: List[List[int]], 
                                   track_names: List[str]) -> Optional[List[int]]:
        """
        Extract tokens for target voice.
        
        Args:
            tokens: List of token sequences
            track_names: List of track names
            
        Returns:
            Token sequence for target voice, or None
        """
        # Find target voice track - handle multiple possible names
        target_patterns = [
            'hautbois',
            'hautbois/cor anglais',
            'hautbois_cor anglais',
            'oboe',
            'cor anglais'
        ]
        
        target_idx = None
        matched_name = None
        
        for idx, name in enumerate(track_names):
            name_lower = name.lower().strip()
            for pattern in target_patterns:
                if pattern in name_lower:
                    target_idx = idx
                    matched_name = name
                    break
            if target_idx is not None:
                break
        
        if target_idx is not None and target_idx < len(tokens):
            logger.info(f"Found target voice '{matched_name}' (track {target_idx})")
            # Convert TokSequence to list if needed
            target_tokens = tokens[target_idx]
            if hasattr(target_tokens, 'ids'):
                return target_tokens.ids  # miditok TokSequence
            elif hasattr(target_tokens, 'tokens'):
                return target_tokens.tokens
            else:
                return list(target_tokens)  # Already a list
        else:
            logger.warning(f"Target voice not found. Available tracks: {track_names}")
            return None
    
    def tokens_to_text(self, tokens: List[int]) -> str:
        """
        Convert tokens to human-readable text.
        
        Args:
            tokens: Token sequence
            
        Returns:
            Text representation
        """
        try:
            token_strings = [self.tokenizer.vocab[token] for token in tokens]
            return ' '.join(token_strings)
        except Exception as e:
            logger.error(f"Failed to convert tokens to text: {e}")
            return ""
    
    def save_tokens(self, tokens: List[int], output_path: str, 
                   metadata: Optional[Dict[str, Any]] = None):
        """
        Save tokens to file.
        
        Args:
            tokens: Token sequence
            output_path: Output file path
            metadata: Optional metadata dictionary
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'tokens': tokens,
            'num_tokens': len(tokens),
            'metadata': metadata or {}
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved {len(tokens)} tokens to {output_path}")
    
    def load_tokens(self, token_path: str) -> Tuple[List[int], Dict[str, Any]]:
        """
        Load tokens from file.
        
        Args:
            token_path: Path to token file
            
        Returns:
            Tuple of (tokens, metadata)
        """
        with open(token_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data['tokens'], data.get('metadata', {})
    
    def tokens_to_midi(self, tokens: List[int], output_path: str):
        """
        Convert tokens back to MIDI.
        
        Args:
            tokens: Token sequence
            output_path: Output MIDI file path
        """
        try:
            # Convert tokens to MIDI
            midi = self.tokenizer(tokens)
            
            # Save
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            midi.dump_midi(str(output_file))
            
            logger.info(f"Converted tokens to MIDI: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to convert tokens to MIDI: {e}")
            raise
    
    def process_corpus(self, input_dir: str, output_dir: str, 
                      analysis_dir: Optional[str] = None) -> List[str]:
        """
        Process corpus and create token files.
        
        Args:
            input_dir: Directory with normalized MIDI files
            output_dir: Directory for token files
            analysis_dir: Optional directory with analysis JSON files
            
        Returns:
            List of output token file paths
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        processed = []
        midi_files = list(input_path.glob("*.mid")) + list(input_path.glob("*.midi"))
        
        logger.info(f"Tokenizing {len(midi_files)} MIDI files")
        
        for midi_file in midi_files:
            try:
                # Load score to get track names
                score = symusic.Score(str(midi_file))
                track_names = [track.name for track in score.tracks]
                
                # Tokenize
                tokens = self.tokenize_score(str(midi_file))
                
                # Extract target voice
                target_tokens = self.extract_target_voice_tokens(tokens, track_names)
                
                if target_tokens:
                    # Save tokens
                    output_file = output_path / f"{midi_file.stem}_tokens.json"
                    metadata = {
                        'source_file': str(midi_file),
                        'target_voice': self.target_voice,
                        'track_names': track_names,
                    }
                    self.save_tokens(target_tokens, str(output_file), metadata)
                    processed.append(str(output_file))
                
            except Exception as e:
                logger.error(f"Failed to tokenize {midi_file}: {e}")
                continue
        
        logger.info(f"Successfully tokenized {len(processed)}/{len(midi_files)} files")
        return processed
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer.vocab)
    
    def get_vocab(self) -> Dict[int, str]:
        """Get vocabulary mapping."""
        return self.tokenizer.vocab
