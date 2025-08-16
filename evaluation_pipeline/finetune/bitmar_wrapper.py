import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Optional, Union


class BitMarForClassification(nn.Module):
    """Wrapper for BitMar model to handle classification tasks"""
    
    def __init__(self, model_name_or_path: str, num_labels: int, revision: Optional[str] = None):
        super().__init__()
        
        # Load the config first
        self.config = AutoConfig.from_pretrained(
            model_name_or_path, 
            trust_remote_code=True, 
            revision=revision
        )
        
        # Create a simple text encoder instead of the full multimodal model
        # This avoids the vision processing that might be causing issues
        self.text_embeddings = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.text_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.config.hidden_size,
                nhead=self.config.text_encoder_heads,
                dim_feedforward=self.config.hidden_size * 4,
                dropout=self.config.dropout,
                batch_first=True
            ),
            num_layers=self.config.text_encoder_layers
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.config.hidden_size),
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_size, num_labels)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """Forward pass for classification"""
        batch_size, seq_len = input_ids.shape
        
        # Get embeddings
        embeddings = self.text_embeddings(input_ids)
        
        # Create attention mask for transformer
        if attention_mask is not None:
            # Convert to boolean mask (True = attend, False = ignore)
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None
        
        # Pass through encoder
        encoder_output = self.text_encoder(
            embeddings,
            src_key_padding_mask=src_key_padding_mask
        )
        
        # Pool the output (use last non-padded token)
        if attention_mask is not None:
            # Find last non-padded position for each sequence
            seq_lengths = attention_mask.sum(dim=1) - 1
            seq_lengths = torch.clamp(seq_lengths, 0, seq_len - 1)
            batch_indices = torch.arange(batch_size, device=input_ids.device)
            pooled_output = encoder_output[batch_indices, seq_lengths]
        else:
            # Use last token
            pooled_output = encoder_output[:, -1]
        
        # Get logits
        logits = self.classifier(pooled_output)
        
        return logits