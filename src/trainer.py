"""Training module for Transformer model."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging
import json
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class MIDITokenDataset(Dataset):
    """Dataset for MIDI tokens with context."""
    
    def __init__(
        self,
        token_files: List[str],
        context_files: Optional[List[str]] = None,
        max_seq_len: int = 512,
        context_embedding_fn=None
    ):
        """
        Initialize dataset.
        
        Args:
            token_files: List of token JSON file paths
            context_files: Optional list of context JSON file paths
            max_seq_len: Maximum sequence length
            context_embedding_fn: Function to convert context to embedding
        """
        self.token_files = token_files
        self.context_files = context_files
        self.max_seq_len = max_seq_len
        self.context_embedding_fn = context_embedding_fn
        
        # Load all data
        self.samples = []
        self._load_data()
        
        logger.info(f"Loaded {len(self.samples)} samples")
    
    def _load_data(self):
        """Load token and context data."""
        for idx, token_file in enumerate(self.token_files):
            try:
                # Load tokens
                with open(token_file, 'r') as f:
                    token_data = json.load(f)
                
                tokens = token_data['tokens']
                
                # Load context if available
                context = None
                if self.context_files and idx < len(self.context_files):
                    with open(self.context_files[idx], 'r') as f:
                        context_data = json.load(f)
                    
                    if self.context_embedding_fn:
                        context = self.context_embedding_fn(context_data)
                
                # Split into chunks if too long
                if len(tokens) > self.max_seq_len:
                    for i in range(0, len(tokens) - self.max_seq_len, self.max_seq_len // 2):
                        chunk = tokens[i:i + self.max_seq_len]
                        self.samples.append({
                            'tokens': chunk,
                            'context': context,
                            'source_file': token_file
                        })
                else:
                    self.samples.append({
                        'tokens': tokens,
                        'context': context,
                        'source_file': token_file
                    })
                    
            except Exception as e:
                logger.error(f"Failed to load {token_file}: {e}")
                continue
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        
        tokens = torch.tensor(sample['tokens'], dtype=torch.long)
        
        # Pad if necessary
        if len(tokens) < self.max_seq_len:
            padding = torch.zeros(self.max_seq_len - len(tokens), dtype=torch.long)
            tokens = torch.cat([tokens, padding])
        
        result = {'tokens': tokens}
        
        if sample['context'] is not None:
            result['context'] = torch.tensor(sample['context'], dtype=torch.float32)
        
        return result


class TransformerTrainer:
    """Trainer for Transformer model."""
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        device: str = 'cpu'
    ):
        """
        Initialize trainer.
        
        Args:
            model: Transformer model
            config: Configuration dictionary
            device: Device to train on ('cpu' or 'cuda')
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        training_config = config.get('training', {})
        
        # Optimizer
        self.learning_rate = training_config.get('learning_rate', 1e-4)
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # Assume 0 is padding
        
        # Training state
        self.epoch = 0
        self.best_loss = float('inf')
        
        logger.info(f"Initialized trainer on {device}")
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch in pbar:
            tokens = batch['tokens'].to(self.device)
            
            # Prepare input and target
            input_tokens = tokens[:, :-1]
            target_tokens = tokens[:, 1:]
            
            # Get context if available
            context = batch.get('context')
            if context is not None:
                context = context.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(input_tokens, context)
            
            # Compute loss
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                target_tokens.reshape(-1)
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in val_loader:
            tokens = batch['tokens'].to(self.device)
            
            input_tokens = tokens[:, :-1]
            target_tokens = tokens[:, 1:]
            
            context = batch.get('context')
            if context is not None:
                context = context.to(self.device)
            
            logits = self.model(input_tokens, context)
            
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                target_tokens.reshape(-1)
            )
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        checkpoint_dir: str
    ):
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            checkpoint_dir: Directory to save checkpoints
        """
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(1, num_epochs + 1):
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch(train_loader, epoch)
            logger.info(f"Epoch {epoch} - Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate(val_loader)
            logger.info(f"Epoch {epoch} - Val Loss: {val_loss:.4f}")
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Save checkpoint
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_checkpoint(
                    checkpoint_path / 'best_model.pt',
                    epoch,
                    train_loss,
                    val_loss
                )
                logger.info(f"Saved best model with val loss: {val_loss:.4f}")
            
            # Save regular checkpoint
            if epoch % 5 == 0:
                self.save_checkpoint(
                    checkpoint_path / f'checkpoint_epoch_{epoch}.pt',
                    epoch,
                    train_loss,
                    val_loss
                )
        
        logger.info("Training complete!")
    
    def save_checkpoint(
        self,
        filepath: Path,
        epoch: int,
        train_loss: float,
        val_loss: float
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_loss': self.best_loss,
            'config': self.config
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        
        logger.info(f"Loaded checkpoint from {filepath} (epoch {self.epoch})")


def create_dataloaders(
    token_dir: str,
    context_dir: Optional[str],
    config: Dict[str, Any],
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test dataloaders.
    
    Args:
        token_dir: Directory with token files
        context_dir: Directory with context files
        config: Configuration dictionary
        batch_size: Batch size
        num_workers: Number of data loading workers
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    token_path = Path(token_dir)
    token_files = sorted(list(token_path.glob("*_tokens.json")))
    
    context_files = None
    if context_dir:
        context_path = Path(context_dir)
        context_files = sorted(list(context_path.glob("*_context.json")))
    
    # Split data
    splits = config.get('training', {}).get('splits', {})
    train_ratio = splits.get('train_ratio', 0.8)
    val_ratio = splits.get('val_ratio', 0.1)
    
    num_files = len(token_files)
    train_end = int(num_files * train_ratio)
    val_end = int(num_files * (train_ratio + val_ratio))
    
    train_tokens = token_files[:train_end]
    val_tokens = token_files[train_end:val_end]
    test_tokens = token_files[val_end:]
    
    train_contexts = context_files[:train_end] if context_files else None
    val_contexts = context_files[train_end:val_end] if context_files else None
    test_contexts = context_files[val_end:] if context_files else None
    
    # Create datasets
    train_dataset = MIDITokenDataset(train_tokens, train_contexts)
    val_dataset = MIDITokenDataset(val_tokens, val_contexts)
    test_dataset = MIDITokenDataset(test_tokens, test_contexts)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    logger.info(f"Created dataloaders: train={len(train_dataset)}, "
               f"val={len(val_dataset)}, test={len(test_dataset)}")
    
    return train_loader, val_loader, test_loader
