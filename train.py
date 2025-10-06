#!/usr/bin/env python3
"""
Training script for Hautbois-Transformer model.
"""
import argparse
import logging
from pathlib import Path
import sys
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from transformer_model import ContextConditionedTransformer, TransformerDecoder, count_parameters
from trainer import TransformerTrainer, create_dataloaders
from tokenization import VoiceTokenizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train Hautbois-Transformer model')
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--token-dir',
        type=str,
        default='tokens/voice_hautbois',
        help='Directory with token files'
    )
    
    parser.add_argument(
        '--context-dir',
        type=str,
        default='tokens/context',
        help='Directory with context files'
    )
    
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoints',
        help='Directory to save checkpoints'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=1e-4,
        help='Learning rate'
    )
    
    parser.add_argument(
        '--d-model',
        type=int,
        default=512,
        help='Model dimension'
    )
    
    parser.add_argument(
        '--num-layers',
        type=int,
        default=6,
        help='Number of transformer layers'
    )
    
    parser.add_argument(
        '--num-heads',
        type=int,
        default=8,
        help='Number of attention heads'
    )
    
    parser.add_argument(
        '--use-context',
        action='store_true',
        help='Use context conditioning'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to train on (cuda or cpu)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Update config with command line args
    if 'training' not in config:
        config['training'] = {}
    config['training']['learning_rate'] = args.learning_rate
    
    # Initialize tokenizer to get vocab size
    tokenizer = VoiceTokenizer(config)
    vocab_size = tokenizer.get_vocab_size()
    logger.info(f"Vocabulary size: {vocab_size}")
    
    # Create model
    if args.use_context:
        # Context-conditioned model
        context_features = 12  # Adjust based on actual context features
        model = ContextConditionedTransformer(
            vocab_size=vocab_size,
            context_features=context_features,
            d_model=args.d_model,
            nhead=args.num_heads,
            num_layers=args.num_layers,
            dim_feedforward=args.d_model * 4,
            dropout=0.1,
            max_seq_len=2048
        )
        logger.info(f"Created ContextConditionedTransformer")
    else:
        # Standard decoder
        model = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=args.d_model,
            nhead=args.num_heads,
            num_layers=args.num_layers,
            dim_feedforward=args.d_model * 4,
            dropout=0.1,
            max_seq_len=2048
        )
        logger.info(f"Created TransformerDecoder")
    
    # Count parameters
    num_params = count_parameters(model)
    logger.info(f"Model has {num_params:,} trainable parameters")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        token_dir=args.token_dir,
        context_dir=args.context_dir if args.use_context else None,
        config=config,
        batch_size=args.batch_size,
        num_workers=4
    )
    
    # Initialize trainer
    trainer = TransformerTrainer(
        model=model,
        config=config,
        device=args.device
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from checkpoint: {args.resume}")
    
    # Train
    logger.info(f"Starting training on {args.device}")
    logger.info(f"Training for {args.epochs} epochs with batch size {args.batch_size}")
    
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_loss = trainer.validate(test_loader)
    logger.info(f"Test Loss: {test_loss:.4f}")
    
    logger.info("Training complete!")


if __name__ == '__main__':
    main()
