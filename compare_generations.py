#!/usr/bin/env python3
"""
Script to compare rule-based vs Transformer generations.
"""
import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from generator import MIDIGenerator
from tokenization import VoiceTokenizer
from transformer_model import TransformerDecoder
import torch

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_rule_based(config, template_path, output_dir, num_variations):
    """Generate with rule-based approach."""
    logger.info("=" * 60)
    logger.info("RULE-BASED GENERATION")
    logger.info("=" * 60)
    
    generator = MIDIGenerator(config=config)
    
    files = generator.generate_variations(
        template_path=template_path,
        num_variations=num_variations,
        output_dir=output_dir
    )
    
    logger.info(f"Generated {len(files)} rule-based variations")
    return files


def generate_with_model(config, model_path, template_path, output_dir, num_variations, device):
    """Generate with trained Transformer model."""
    logger.info("=" * 60)
    logger.info("TRANSFORMER GENERATION")
    logger.info("=" * 60)
    
    # Load tokenizer
    tokenizer = VoiceTokenizer(config)
    vocab_size = tokenizer.get_vocab_size()
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    
    model = TransformerDecoder(
        vocab_size=vocab_size,
        d_model=512,
        nhead=8,
        num_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        max_seq_len=2048
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"Loaded model from {model_path}")
    
    # Generate
    generator = MIDIGenerator(
        config=config,
        tokenizer=tokenizer,
        model=model,
        device=device
    )
    
    files = generator.generate_variations(
        template_path=template_path,
        num_variations=num_variations,
        output_dir=output_dir
    )
    
    logger.info(f"Generated {len(files)} Transformer variations")
    return files


def main():
    parser = argparse.ArgumentParser(
        description='Compare rule-based and Transformer generations'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Configuration file'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--template',
        type=str,
        required=True,
        help='Template MIDI file'
    )
    
    parser.add_argument(
        '--num-variations',
        type=int,
        default=3,
        help='Number of variations per method'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        help='Device for model inference'
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Create output directories in 'out' folder
    output_base = Path('out')
    output_base.mkdir(exist_ok=True)
    
    rule_based_dir = output_base / 'rule_based'
    transformer_dir = output_base / 'transformer'
    
    rule_based_dir.mkdir(exist_ok=True)
    transformer_dir.mkdir(exist_ok=True)
    
    # Generate with both methods
    logger.info(f"Comparing generations from template: {args.template}")
    logger.info(f"Generating {args.num_variations} variations with each method")
    
    # Rule-based
    rule_based_files = generate_rule_based(
        config=config,
        template_path=args.template,
        output_dir=str(rule_based_dir),
        num_variations=args.num_variations
    )
    
    # Transformer
    transformer_files = generate_with_model(
        config=config,
        model_path=args.checkpoint,
        template_path=args.template,
        output_dir=str(transformer_dir),
        num_variations=args.num_variations,
        device=args.device
    )
    
    # Summary
    logger.info("=" * 60)
    logger.info("COMPARISON COMPLETE")
    logger.info("=" * 60)
    logger.info(f"\nRule-based generations ({len(rule_based_files)} files):")
    for f in rule_based_files:
        logger.info(f"  - {f}")
    
    logger.info(f"\nTransformer generations ({len(transformer_files)} files):")
    for f in transformer_files:
        logger.info(f"  - {f}")
    
    logger.info(f"\nAll files saved to: {output_base}")
    logger.info("\nListen to both and compare:")
    logger.info("  - Rule-based: Simple melodic patterns")
    logger.info("  - Transformer: Learned from corpus style")


if __name__ == '__main__':
    main()
