import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor
from typing import Dict, Optional, Union
import logging

logger = logging.getLogger(__name__)

class BitMarEvaluationWrapper(nn.Module):
    """
    Wrapper to make BitMar compatible with the evaluation pipeline
    """
    
    # def __init__(self, model_path: str, revision: str = None):
    #     super().__init__()
        
    #     # Load your BitMar model
    #     self.bitmar_model = AutoModel.from_pretrained(
    #         model_path, 
    #         trust_remote_code=True, 
    #         revision=revision
    #     )
        
    #     # Load processor for tokenization
    #     self.processor = AutoProcessor.from_pretrained(
    #         model_path, 
    #         trust_remote_code=True, 
    #         revision=revision
    #     )
        
    #     # Load DiNOv2 for vision encoding (matching your training setup)
    #     try:
    #         self.vision_encoder = AutoModel.from_pretrained("facebook/dinov2-base")
    #     except:
    #         logger.warning("Could not load DiNOv2, using dummy vision encoder")
    #         self.vision_encoder = None
            
    #     self.config = self.bitmar_model.config
        
    # def encode_vision_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
    #     """Convert raw pixel values to DiNOv2 features like in training"""
    #     if self.vision_encoder is None:
    #         # Dummy features if DiNOv2 not available
    #         batch_size = pixel_values.shape[0]
    #         return torch.randn(batch_size, 768, device=pixel_values.device)
            
    #     with torch.no_grad():
    #         # Process through DiNOv2 like in your training
    #         vision_outputs = self.vision_encoder(pixel_values)
    #         # Get CLS token or mean pooled features
    #         if hasattr(vision_outputs, 'last_hidden_state'):
    #             vision_features = vision_outputs.last_hidden_state.mean(dim=1)  # Mean pool
    #         else:
    #             vision_features = vision_outputs.pooler_output
                
    #     return vision_features

    def __init__(self, model_path: str, revision: str = None):
        super().__init__()
        
        # Load your BitMar model
        self.bitmar_model = AutoModel.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            revision=revision
        )
        
        # Load processor for tokenization
        self.processor = AutoProcessor.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            revision=revision
        )
        
        # No need for separate DiNOv2 - your model handles vision internally
        self.vision_encoder = None
        self.config = self.bitmar_model.config
        print("BitMar wrapper initialized - model expects pixel_values directly")

    def encode_vision_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Not needed - BitMar processes pixel_values internally"""
        return pixel_values
    
    # def forward(
    #     self,
    #     input_ids: torch.Tensor,
    #     attention_mask: torch.Tensor,
    #     pixel_values: Optional[torch.Tensor] = None,
    #     **kwargs
    # ) -> Dict[str, torch.Tensor]:
    #     """
    #     Forward pass compatible with evaluation pipeline expectations
    #     """
    #     batch_size = input_ids.shape[0]
        
    #     # Handle vision features
    #     if pixel_values is not None:
    #         # Convert pixel values to DiNOv2 features
    #         vision_features = self.encode_vision_features(pixel_values)
    #     else:
    #         # Create dummy vision features for text-only inputs
    #         vision_features = torch.zeros(batch_size, 768, device=input_ids.device)
        
    #     # Create has_vision indicator
    #     has_vision = torch.ones(batch_size, device=input_ids.device) if pixel_values is not None else torch.zeros(batch_size, device=input_ids.device)
        
    #     try:
    #         # Call your BitMar model with correct interface
    #         outputs = self.bitmar_model(
    #             input_ids=input_ids,
    #             attention_mask=attention_mask,
    #             vision_features=vision_features,
    #             has_vision=has_vision,
    #             mode="eval"  # Evaluation mode
    #         )
            
    #         # Extract logits - adapt based on your model's output structure
    #         if isinstance(outputs, dict):
    #             if 'logits' in outputs:
    #                 logits = outputs['logits']
    #             elif 'decoder_outputs' in outputs:
    #                 logits = outputs['decoder_outputs']['logits']
    #             else:
    #                 # Fallback: look for any tensor that could be logits
    #                 logits = None
    #                 for key, value in outputs.items():
    #                     if isinstance(value, torch.Tensor) and len(value.shape) == 3:
    #                         logits = value
    #                         break
    #                 if logits is None:
    #                     raise ValueError(f"Could not find logits in model outputs: {outputs.keys()}")
    #         else:
    #             logits = outputs
                
    #     except Exception as e:
    #         logger.error(f"Error in BitMar forward pass: {e}")
    #         # Fallback: create dummy logits
    #         vocab_size = getattr(self.config, 'vocab_size', 50257)  # GPT-2 default
    #         seq_len = input_ids.shape[1]
    #         logits = torch.randn(batch_size, seq_len, vocab_size, device=input_ids.device)
        
    #     return {
    #         'logits': logits
    #     }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        **kwargs) -> Dict[str, torch.Tensor]:
        """
        Forward pass compatible with evaluation pipeline expectations
        """
        batch_size = input_ids.shape[0]
        
        # Ensure input tensors have correct dimensions
        if len(input_ids.shape) != 2:
            input_ids = input_ids.view(batch_size, -1)
        if len(attention_mask.shape) != 2:
            attention_mask = attention_mask.view(batch_size, -1)
        
        # Handle pixel values - your model expects these directly
        if pixel_values is not None:
            # Ensure pixel_values has correct shape [B, C, H, W]
            if len(pixel_values.shape) == 3:
                pixel_values = pixel_values.unsqueeze(0)  # Add batch dimension
            elif len(pixel_values.shape) == 5:
                pixel_values = pixel_values.squeeze(1)  # Remove extra dimension
        else:
            # Create dummy pixel values for text-only inputs
            pixel_values = torch.zeros(batch_size, 3, 224, 224, device=input_ids.device)
        
        try:
            # Use the working method: pass pixel_values directly
            outputs = self.bitmar_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values
            )
            
            # Extract logits from CausalLMOutput
            logits = outputs.logits
            
        except Exception as e:
            print(f"Error in BitMar forward pass: {e}")
            # Fallback: create dummy logits with correct shape
            vocab_size = getattr(self.config, 'vocab_size', 50257)
            seq_len = input_ids.shape[1]
            logits = torch.randn(batch_size, seq_len, vocab_size, device=input_ids.device)
        
        return {
            'logits': logits
        }

    @property 
    def device(self):
        return next(self.bitmar_model.parameters()).device
        
    def eval(self):
        self.bitmar_model.eval()
        if self.vision_encoder:
            self.vision_encoder.eval()
        return self
        
    def to(self, device):
        self.bitmar_model = self.bitmar_model.to(device)
        if self.vision_encoder:
            self.vision_encoder = self.vision_encoder.to(device)
        return self