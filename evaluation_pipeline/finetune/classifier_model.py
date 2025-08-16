from __future__ import annotations

import torch
import torch.nn as nn
from typing import TYPE_CHECKING, Any
from transformers import AutoModel, AutoConfig
from transformers.modeling_outputs import ModelOutput
from .bitmar_wrapper import BitMarForClassification

if TYPE_CHECKING:
    from argparse import Namespace


class ClassifierHead(nn.Module):

    def __init__(self: ClassifierHead, config: Namespace, hidden_size: int | None = None) -> None:
        """This is the class for the classification head when doing
        sentence/sequence classification. This uses a config object
        to create the classification head for a certain task with a
        given pre-trained model.

        Args:
            config(Namespace): Contains all the information to create
                the classification head, including the number of
                classes for the task.
            hidden_size(int | None): The hidden size of the
                pre-trained model. If it is None, it is assumed that
                the config object contains the hidden size.
        """
        super().__init__()
        hidden_size: int = hidden_size if hidden_size is not None else config.hidden_size
        
        # Add default values for missing config attributes
        classifier_layer_norm_eps = getattr(config, 'classifier_layer_norm_eps', 1e-5)
        classifier_dropout = getattr(config, 'classifier_dropout', 0.1)
        
        self.nonlinearity = nn.Sequential(
            nn.LayerNorm(hidden_size, classifier_layer_norm_eps, elementwise_affine=False),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size, classifier_layer_norm_eps, elementwise_affine=False),
            nn.Dropout(classifier_dropout),
            nn.Linear(hidden_size, config.num_labels)
        )

    def forward(self: ClassifierHead, encodings: torch.Tensor) -> torch.Tensor:
        """This function handles the forward call of the
        classification head. It takes the model encodings and
        gives the logits for each class.

        Args:
            encodings(torch.Tensor): A tensor containing a the
            model encodings of the data used to classify.

        Returns:
            torch.Tensor: The logits for each class based on
                the encodings of the model for a given input.

        Shapes:
            - encodings: :math:`(B, S, D)` or :math:`(B, D)`
        """
        return self.nonlinearity(encodings)


class ModelForSequenceClassification(nn.Module):

    def __init__(self: ModelForSequenceClassification, config: Namespace) -> None:
        """This is class create extends a pre-trained language model to
        classification tasks. This requires fine-tuning since the head
        is randomly generated. The model handles multiple output types
        of the pre-trained langauge model and whether to pass the first
        or last token to the classification head.

        Args:
            config(Namespace): Contains all the information to create
                the classification model, including the path to the
                pre-trained model and whether to pass the first or
                last token to the classification head.
        """
        super().__init__()
        
        # Check if this is a BitMar model
        model_config = AutoConfig.from_pretrained(
            config.model_name_or_path, 
            trust_remote_code=True, 
            revision=getattr(config, 'revision_name', None)
        )
        
        if model_config.model_type == "bitmar":
            # Use our custom wrapper for BitMar
            print("Using BitMar wrapper for classification")
            self.model = BitMarForClassification(
                config.model_name_or_path,
                config.num_labels,
                getattr(config, 'revision_name', None)
            )
            self.is_bitmar = True
        else:
            # Use standard AutoModel for other models
            self.transformer: nn.Module = AutoModel.from_pretrained(
                config.model_name_or_path, 
                trust_remote_code=True, 
                revision=getattr(config, 'revision_name', None)
            )
            
            # Add default values for missing config attributes
            self.enc_dec: bool = getattr(config, 'enc_dec', False)
            self.causal: bool = getattr(config, 'causal', True)
            self.take_final: bool = getattr(config, 'take_final', True)
            
            if self.enc_dec:
                self.decoder_start_token_id = model_config.decoder_start_token_id
                
            hidden_size = model_config.hidden_size
            self.classifier: nn.Module = ClassifierHead(config, hidden_size)
            self.is_bitmar = False

    def forward(self: ModelForSequenceClassification, input_data: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """This function handles the forward call of the model. It
        takes input data and mask and gives the logits for each class.
        """
        if self.is_bitmar:
            # Direct forward pass for BitMar wrapper
            return self.model(input_data, attention_mask)
        
        # Standard processing for other models
        if self.enc_dec:
            batch_size = attention_mask.size(0)
            decoder_input_ids = input_data.new_full((batch_size, 1), self.decoder_start_token_id)
            decoder_attention_mask = attention_mask.new_ones((batch_size, 1))
            output_transformer: Any = self.transformer(input_ids=input_data, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids, decoder_attention_mask=decoder_attention_mask)
        else:
            output_transformer = self.transformer(input_ids=input_data, attention_mask=attention_mask)
        
        # Handle different output types from other models
        encoding = self._extract_hidden_states(output_transformer)
        transformer_output = self._get_pooled_output(encoding, attention_mask)
        logits: torch.Tensor = self.classifier(transformer_output)
        return logits

    def _extract_hidden_states(self, output_transformer: Any) -> torch.Tensor:
        """Extract hidden states from various output formats"""
        if type(output_transformer) is tuple:
            encoding: torch.Tensor = output_transformer[0]
        elif isinstance(output_transformer, ModelOutput):
            if hasattr(output_transformer, "logits"):
                encoding = output_transformer.logits
            elif hasattr(output_transformer, "last_hidden_state"):
                encoding = output_transformer.last_hidden_state
            elif hasattr(output_transformer, "hidden_states"):
                encoding = output_transformer.hidden_states[-1]
            else:
                # For BitMar, try common attribute names
                for attr in ['text_output', 'decoder_output', 'embeddings']:
                    if hasattr(output_transformer, attr):
                        encoding = getattr(output_transformer, attr)
                        break
                else:
                    print(f"Unknown output format for BitMar model: {output_transformer}")
                    print(f"Available attributes: {[attr for attr in dir(output_transformer) if not attr.startswith('_')]}")
                    # Fallback: try to get the first tensor-like attribute
                    for attr in dir(output_transformer):
                        if not attr.startswith('_'):
                            val = getattr(output_transformer, attr)
                            if isinstance(val, torch.Tensor) and val.dim() >= 2:
                                encoding = val
                                print(f"Using fallback attribute: {attr}")
                                break
                    else:
                        raise ValueError("Could not extract hidden states from BitMar output")
        elif isinstance(output_transformer, torch.Tensor):
            encoding = output_transformer
        else:
            print(f"Add support for output type: {type(output_transformer)}!")
            exit()
        
        # Validate and fix tensor dimensions
        encoding = self._validate_and_fix_dimensions(encoding)
        return encoding

    def _validate_and_fix_dimensions(self, encoding: torch.Tensor) -> torch.Tensor:
        """Validate and fix tensor dimensions to ensure compatibility"""
        # Check if tensor has proper dimensions
        if encoding.dim() < 2:
            raise ValueError(f"Encoding tensor must have at least 2 dimensions, got {encoding.dim()}")
        
        # If tensor has more than 3 dimensions, flatten extra dimensions
        if encoding.dim() > 3:
            batch_size = encoding.size(0)
            seq_len = encoding.size(1)
            # Flatten all remaining dimensions
            encoding = encoding.view(batch_size, seq_len, -1)
            print(f"Warning: Flattened tensor from {encoding.dim()} to 3 dimensions")
        
        # Check if the last dimension matches expected hidden_size
        expected_hidden_size = self.classifier.nonlinearity[1].in_features  # Get from first Linear layer
        actual_hidden_size = encoding.size(-1)
        
        if actual_hidden_size != expected_hidden_size:
            print(f"Warning: Hidden size mismatch. Expected {expected_hidden_size}, got {actual_hidden_size}")
            # Add a projection layer if sizes don't match
            if not hasattr(self, '_size_projection'):
                self._size_projection = nn.Linear(actual_hidden_size, expected_hidden_size).to(encoding.device)
                print(f"Created projection layer: {actual_hidden_size} -> {expected_hidden_size}")
            encoding = self._size_projection(encoding)
        
        return encoding

    def _get_pooled_output(self, encoding: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Get the appropriate token representation for classification"""
        # Ensure encoding is 3D: (batch_size, seq_len, hidden_size)
        if encoding.dim() == 2:
            # If 2D, assume it's already pooled: (batch_size, hidden_size)
            return encoding
        elif encoding.dim() != 3:
            raise ValueError(f"Expected 2D or 3D encoding tensor, got {encoding.dim()}D")
        
        batch_size, seq_len, hidden_size = encoding.shape
        
        if self.take_final and not self.enc_dec and not self.causal:
            # Take the last token
            transformer_output: torch.Tensor = encoding[:, -1]
        elif self.take_final and not self.enc_dec:
            # Find the last non-padded token for each sequence
            if attention_mask is not None and attention_mask.dim() == 2:
                # Standard attention mask: (batch_size, seq_len)
                # Ensure attention_mask matches sequence length
                if attention_mask.size(1) != seq_len:
                    print(f"Warning: Attention mask seq_len ({attention_mask.size(1)}) != encoding seq_len ({seq_len})")
                    # Truncate or pad attention mask if needed
                    if attention_mask.size(1) > seq_len:
                        attention_mask = attention_mask[:, :seq_len]
                    else:
                        # Pad with zeros (treated as padding tokens)
                        pad_length = seq_len - attention_mask.size(1)
                        attention_mask = torch.cat([
                            attention_mask, 
                            torch.zeros(batch_size, pad_length, device=attention_mask.device, dtype=attention_mask.dtype)
                        ], dim=1)
                
                seq_lengths = attention_mask.sum(dim=1) - 1  # -1 for 0-indexing
                seq_lengths = torch.clamp(seq_lengths, 0, seq_len - 1)  # Ensure valid indices
                batch_indices = torch.arange(batch_size, device=encoding.device)
                transformer_output = encoding[batch_indices, seq_lengths]
            else:
                # Fallback to last position
                transformer_output = encoding[:, -1]
        else:
            # Take the first token ([CLS] token equivalent)
            transformer_output = encoding[:, 0]
        
        # Final validation
        if transformer_output.dim() != 2:
            raise ValueError(f"Pooled output should be 2D (batch_size, hidden_size), got {transformer_output.dim()}D")
        
        expected_hidden_size = self.classifier.nonlinearity[1].in_features
        if transformer_output.size(-1) != expected_hidden_size:
            raise ValueError(f"Final hidden size mismatch: expected {expected_hidden_size}, got {transformer_output.size(-1)}")
        
        return transformer_output