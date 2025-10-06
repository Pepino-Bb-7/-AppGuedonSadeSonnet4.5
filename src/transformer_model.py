"""Transformer model for MIDI generation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerDecoder(nn.Module):
    """Transformer decoder for autoregressive MIDI generation."""
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 2048,
        context_dim: Optional[int] = None
    ):
        """
        Initialize transformer decoder.
        
        Args:
            vocab_size: Size of token vocabulary
            d_model: Dimension of model embeddings
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
            context_dim: Dimension of context conditioning (optional)
        """
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.context_dim = context_dim
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Context projection (if using context conditioning)
        if context_dim is not None:
            self.context_proj = nn.Linear(context_dim, d_model)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )
        
        # Output projection
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized TransformerDecoder: vocab={vocab_size}, d_model={d_model}, "
                   f"layers={num_layers}, heads={nhead}")
    
    def _init_weights(self):
        """Initialize weights."""
        initrange = 0.1
        self.token_embedding.weight.data.uniform_(-initrange, initrange)
        self.output_proj.bias.data.zero_()
        self.output_proj.weight.data.uniform_(-initrange, initrange)
    
    def generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """Generate causal mask for autoregressive generation."""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask
    
    def forward(
        self,
        tokens: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            tokens: Input token indices [batch_size, seq_len]
            context: Optional context embeddings [batch_size, context_len, context_dim]
            tgt_mask: Optional target mask [seq_len, seq_len]
            
        Returns:
            Logits [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = tokens.shape
        
        # Embed tokens
        x = self.token_embedding(tokens) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        # Create causal mask if not provided
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(seq_len).to(tokens.device)
        
        # Process context if provided
        if context is not None and self.context_dim is not None:
            # Project context to d_model
            memory = self.context_proj(context)
        else:
            # Use dummy memory if no context
            memory = torch.zeros(batch_size, 1, self.d_model).to(tokens.device)
        
        # Transformer decoder
        output = self.transformer_decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask
        )
        
        # Project to vocabulary
        logits = self.output_proj(output)
        
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        start_tokens: torch.Tensor,
        max_length: int,
        context: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively.
        
        Args:
            start_tokens: Starting tokens [batch_size, start_len]
            max_length: Maximum generation length
            context: Optional context [batch_size, context_len, context_dim]
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            eos_token_id: End-of-sequence token ID
            
        Returns:
            Generated tokens [batch_size, generated_len]
        """
        self.eval()
        
        batch_size = start_tokens.shape[0]
        device = start_tokens.device
        
        # Start with initial tokens
        generated = start_tokens.clone()
        
        for _ in range(max_length):
            # Forward pass
            logits = self.forward(generated, context)
            
            # Get logits for last position
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check for EOS token
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        
        return generated


class ContextConditionedTransformer(nn.Module):
    """Transformer with explicit context conditioning."""
    
    def __init__(
        self,
        vocab_size: int,
        context_features: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 2048
    ):
        """
        Initialize context-conditioned transformer.
        
        Args:
            vocab_size: Size of token vocabulary
            context_features: Number of context features per beat
            d_model: Dimension of model embeddings
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
            context_dim=context_features
        )
        
        logger.info(f"Initialized ContextConditionedTransformer with {context_features} context features")
    
    def forward(
        self,
        tokens: torch.Tensor,
        context: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with context.
        
        Args:
            tokens: Input tokens [batch_size, seq_len]
            context: Context features [batch_size, num_beats, context_features]
            
        Returns:
            Logits [batch_size, seq_len, vocab_size]
        """
        return self.decoder(tokens, context)
    
    def generate(
        self,
        start_tokens: torch.Tensor,
        context: torch.Tensor,
        max_length: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """
        Generate with context conditioning.
        
        Args:
            start_tokens: Starting tokens [batch_size, start_len]
            context: Context features [batch_size, num_beats, context_features]
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            
        Returns:
            Generated tokens [batch_size, generated_len]
        """
        return self.decoder.generate(
            start_tokens=start_tokens,
            max_length=max_length,
            context=context,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
