#!/usr/bin/env python3
"""
Hautbois-Transformer Main Application
Pipeline for MIDI processing, analysis, tokenization, and generation.
"""
import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config
from ingestion import MIDIIngestion
from structuration import ScoreStructuration
from tokenization import VoiceTokenizer
from context import ContextSummarizer
from generator import MIDIGenerator


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('hautbois_transformer.log')
    ]
)
logger = logging.getLogger(__name__)


def setup_directories(base_path: Path):
    """Create necessary directories."""
    dirs = [
        'data_clean',
        'analysis',
        'tokens/voice_hautbois',
        'tokens/context',
        'splits',
        'experiments',
        'out'
    ]
    
    for dir_name in dirs:
        dir_path = base_path / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")


def run_ingestion(config, corpus_dir, output_dir):
    """Run MIDI ingestion and normalization."""
    logger.info("=" * 60)
    logger.info("STAGE 1: INGESTION & NORMALIZATION")
    logger.info("=" * 60)
    
    base_tpb = config.get('quantization', {}).get('base_tpb', 480)
    ingestion = MIDIIngestion(base_tpb=base_tpb)
    
    processed = ingestion.process_corpus(corpus_dir, output_dir)
    
    logger.info(f"Ingestion complete: {len(processed)} files processed")
    return processed


def run_structuration(config, input_dir, output_dir):
    """Run score structuration and analysis."""
    logger.info("=" * 60)
    logger.info("STAGE 2: STRUCTURATION & ANALYSIS")
    logger.info("=" * 60)
    
    structuration = ScoreStructuration(config)
    processed = structuration.process_corpus(input_dir, output_dir)
    
    logger.info(f"Structuration complete: {len(processed)} files analyzed")
    return processed


def run_tokenization(config, input_dir, output_dir):
    """Run tokenization of target voice."""
    logger.info("=" * 60)
    logger.info("STAGE 3: TOKENIZATION")
    logger.info("=" * 60)
    
    tokenizer = VoiceTokenizer(config)
    processed = tokenizer.process_corpus(input_dir, output_dir)
    
    logger.info(f"Tokenization complete: {len(processed)} files tokenized")
    logger.info(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    return processed, tokenizer


def run_context_extraction(config, input_dir, output_dir):
    """Run context summarization."""
    logger.info("=" * 60)
    logger.info("STAGE 4: CONTEXT EXTRACTION")
    logger.info("=" * 60)
    
    context_summarizer = ContextSummarizer(config)
    processed = context_summarizer.process_corpus(input_dir, output_dir)
    
    logger.info(f"Context extraction complete: {len(processed)} files processed")
    return processed


def run_generation(config, template_dir, output_dir, num_variations=3):
    """Run MIDI generation."""
    logger.info("=" * 60)
    logger.info("STAGE 5: GENERATION")
    logger.info("=" * 60)
    
    generator = MIDIGenerator(config)
    
    # Generate variations from templates
    generated = generator.batch_generate(
        template_dir,
        output_dir,
        variations_per_file=num_variations
    )
    
    logger.info(f"Generation complete: {len(generated)} files generated")
    return generated


def run_full_pipeline(config_path: str, corpus_dir: str, base_dir: str):
    """Run the complete pipeline."""
    logger.info("Starting Hautbois-Transformer Pipeline")
    logger.info(f"Config: {config_path}")
    logger.info(f"Corpus: {corpus_dir}")
    logger.info(f"Base directory: {base_dir}")
    
    # Load configuration
    config = load_config(config_path)
    logger.info(f"Loaded configuration: {config['app']['name']} v{config['app']['version']}")
    
    # Setup directories
    base_path = Path(base_dir)
    setup_directories(base_path)
    
    # Stage 1: Ingestion
    ingestion_output = base_path / "data_clean"
    run_ingestion(config, corpus_dir, str(ingestion_output))
    
    # Stage 2: Structuration
    analysis_output = base_path / "analysis"
    run_structuration(config, str(ingestion_output), str(analysis_output))
    
    # Stage 3: Tokenization
    tokens_output = base_path / "tokens" / "voice_hautbois"
    run_tokenization(config, str(ingestion_output), str(tokens_output))
    
    # Stage 4: Context extraction
    context_output = base_path / "tokens" / "context"
    run_context_extraction(config, str(ingestion_output), str(context_output))
    
    # Stage 5: Generation
    generation_output = base_path / "out"
    run_generation(config, str(ingestion_output), str(generation_output), num_variations=2)
    
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Hautbois-Transformer: MIDI processing and generation pipeline'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--corpus',
        type=str,
        default='corpus midi',
        help='Path to corpus MIDI directory (default: corpus midi)'
    )
    
    parser.add_argument(
        '--base-dir',
        type=str,
        default='.',
        help='Base directory for output (default: current directory)'
    )
    
    parser.add_argument(
        '--stage',
        type=str,
        choices=['all', 'ingestion', 'structuration', 'tokenization', 'context', 'generation'],
        default='all',
        help='Pipeline stage to run (default: all)'
    )
    
    parser.add_argument(
        '--generate-only',
        action='store_true',
        help='Only run generation stage (requires previous stages completed)'
    )
    
    parser.add_argument(
        '--num-variations',
        type=int,
        default=2,
        help='Number of variations to generate per template (default: 2)'
    )
    
    args = parser.parse_args()
    
    try:
        config = load_config(args.config)
        base_path = Path(args.base_dir)
        
        if args.generate_only or args.stage == 'generation':
            # Run generation only
            logger.info("Running generation stage only")
            setup_directories(base_path)
            
            template_dir = base_path / "data_clean"
            output_dir = base_path / "out"
            
            run_generation(config, str(template_dir), str(output_dir), args.num_variations)
            
        elif args.stage == 'all':
            # Run full pipeline
            run_full_pipeline(args.config, args.corpus, args.base_dir)
            
        else:
            # Run specific stage
            setup_directories(base_path)
            
            if args.stage == 'ingestion':
                output_dir = base_path / "data_clean"
                run_ingestion(config, args.corpus, str(output_dir))
                
            elif args.stage == 'structuration':
                input_dir = base_path / "data_clean"
                output_dir = base_path / "analysis"
                run_structuration(config, str(input_dir), str(output_dir))
                
            elif args.stage == 'tokenization':
                input_dir = base_path / "data_clean"
                output_dir = base_path / "tokens" / "voice_hautbois"
                run_tokenization(config, str(input_dir), str(output_dir))
                
            elif args.stage == 'context':
                input_dir = base_path / "data_clean"
                output_dir = base_path / "tokens" / "context"
                run_context_extraction(config, str(input_dir), str(output_dir))
        
        logger.info("Execution completed successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
