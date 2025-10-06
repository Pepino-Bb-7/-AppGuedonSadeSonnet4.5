#!/usr/bin/env python3
"""
Generation script using trained Transformer model.
"""
import argparse
import logging
from pathlib import Path
import sys
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from transformer_model import ContextConditionedTransformer, TransformerDecoder
from tokenization import VoiceTokenizer
from generator import MIDIGenerator
from context import ContextSummarizer
import symusic

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_model_from_checkpoint(
    checkpoint_path: str,
    vocab_size: int,
    device: str = 'cpu',
    use_context: bool = False
) -> torch.nn.Module:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        vocab_size: Vocabulary size
        device: Device to load model on
        use_context: Whether model uses context conditioning
        
    Returns:
        Loaded model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config from checkpoint
    config = checkpoint.get('config', {})
    
    # Try to get model config from checkpoint, otherwise use defaults
    saved_config = checkpoint.get('config', {})
    
    # Extract model parameters (try from checkpoint or use defaults)
    d_model = 256  # Match training parameters
    num_layers = 4
    nhead = 8
    dim_feedforward = d_model * 4
    
    # Recreate model architecture
    if use_context:
        model = ContextConditionedTransformer(
            vocab_size=vocab_size,
            context_features=12,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            max_seq_len=2048
        )
    else:
        model = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            max_seq_len=2048
        )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    logger.info(f"Checkpoint val loss: {checkpoint.get('val_loss', 'unknown')}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Generate MIDI with trained Transformer')
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    
    parser.add_argument(
        '--template',
        type=str,
        default=None,
        help='Path to template MIDI file (optional)'
    )
    
    parser.add_argument(
        '--template-dir',
        type=str,
        default='data_clean',
        help='Directory with template MIDI files'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='out',
        help='Output directory for generated MIDI (default: out)'
    )
    
    parser.add_argument(
        '--num-variations',
        type=int,
        default=3,
        help='Number of variations to generate'
    )
    
    parser.add_argument(
        '--num-bars',
        type=int,
        default=12,
        help='Number of bars to generate'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.9,
        help='Sampling temperature'
    )
    
    parser.add_argument(
        '--top-p',
        type=float,
        default=0.9,
        help='Nucleus sampling parameter'
    )
    
    parser.add_argument(
        '--use-context',
        action='store_true',
        help='Use context conditioning'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device for inference'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Update inference config
    config['inference']['max_bars'] = args.num_bars
    config['inference']['sampling']['temperature'] = args.temperature
    config['inference']['sampling']['top_p'] = args.top_p
    
    # Initialize tokenizer
    tokenizer = VoiceTokenizer(config)
    vocab_size = tokenizer.get_vocab_size()
    logger.info(f"Vocabulary size: {vocab_size}")
    
    # Load model
    model = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        vocab_size=vocab_size,
        device=args.device,
        use_context=args.use_context
    )
    
    # Initialize generator with model
    generator = MIDIGenerator(
        config=config,
        tokenizer=tokenizer,
        model=model,
        device=args.device
    )
    
    # Generate
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if args.template:
        # Generate from single template
        logger.info(f"Generating {args.num_variations} variations from {args.template}")
        generated_files = generator.generate_variations(
            template_path=args.template,
            num_variations=args.num_variations,
            output_dir=str(output_path)
        )
    else:
        # Batch generate from template directory
        logger.info(f"Batch generating from {args.template_dir}")
        generated_files = generator.batch_generate(
            input_dir=args.template_dir,
            output_dir=str(output_path),
            variations_per_file=args.num_variations
        )
    
    logger.info(f"Generation complete! Generated {len(generated_files)} files:")
    for filepath in generated_files:
        logger.info(f"  - {filepath}")


if __name__ == '__main__':
    main()
