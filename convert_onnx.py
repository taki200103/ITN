import torch
import torch.onnx
import numpy as np
import os
from model import InvertTextNormalization, init_tokenizer

class PyTorchToONNXConverter:
    def __init__(self, pytorch_model_path, output_dir="onnx_models"):
        self.pytorch_model_path = pytorch_model_path
        self.output_dir = output_dir
        self.tokenizer = init_tokenizer()
        
        # Load PyTorch model
        print(f"Loading PyTorch model from: {pytorch_model_path}")
        self.pytorch_model = InvertTextNormalization.from_pretrained(pytorch_model_path)
        self.pytorch_model.eval()
        
        # Force use of standard attention instead of scaled_dot_product_attention
        # This helps with ONNX export compatibility
        if hasattr(self.pytorch_model.encoder, 'config'):
            if hasattr(self.pytorch_model.encoder.config, '_attn_implementation'):
                self.pytorch_model.encoder.config._attn_implementation = "eager"
        
        if hasattr(self.pytorch_model.decoder, 'config'):
            if hasattr(self.pytorch_model.decoder.config, '_attn_implementation'):
                self.pytorch_model.decoder.config._attn_implementation = "eager"
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Model loaded successfully!")
        print(f"Encoder hidden size: {self.pytorch_model.config.encoder.hidden_size}")
        print(f"Decoder hidden size: {self.pytorch_model.config.decoder.hidden_size}")
        print(f"Vocab size: {self.pytorch_model.config.decoder.vocab_size}")

    def convert_encoder(self):
        """Convert encoder to ONNX"""
        print("\nConverting Encoder to ONNX...")
        
        # Create dummy inputs for encoder
        batch_size = 1
        max_length = 32
        
        dummy_input_ids = torch.randint(0, self.tokenizer.vocab_size, (batch_size, max_length), dtype=torch.long)
        dummy_attention_mask = torch.ones((batch_size, max_length), dtype=torch.long)
        
        # Wrap encoder for ONNX export
        class EncoderWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.encoder = model.encoder
                self.spoken_tagging_classifier = model.spoken_tagging_classifier
                self.dropout = model.dropout
                
            def forward(self, input_ids, attention_mask):
                encoder_outputs = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # Get hidden states and spoken tagging logits
                hidden_states = encoder_outputs[0]  # [batch, seq_len, hidden_size]
                spoken_logits = self.spoken_tagging_classifier(self.dropout(hidden_states))
                
                return hidden_states, spoken_logits
        
        encoder_wrapper = EncoderWrapper(self.pytorch_model)
        encoder_wrapper.eval()
        
        # Export encoder to ONNX
        encoder_onnx_path = os.path.join(self.output_dir, "encoder.onnx")
        
        # Disable scaled_dot_product_attention for ONNX export
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            with torch.no_grad():
                torch.onnx.export(
                    encoder_wrapper,
                    (dummy_input_ids, dummy_attention_mask),
                    encoder_onnx_path,
                    export_params=True,
                    opset_version=17,
                    do_constant_folding=True,
                    input_names=['input_ids', 'attention_mask'],
                    output_names=['encoder_hidden_states', 'spoken_logits'],
                    dynamic_axes={
                        'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                        'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
                        'encoder_hidden_states': {0: 'batch_size', 1: 'sequence_length'},
                        'spoken_logits': {0: 'batch_size', 1: 'sequence_length'}
                    },
                    verbose=False
                )
        
        print(f"Encoder exported to: {encoder_onnx_path}")
        return encoder_onnx_path

    def convert_decoder(self):
        """Convert decoder to ONNX"""
        print("\nConverting Decoder to ONNX...")
        
        # Create dummy inputs for decoder
        batch_size = 1
        decoder_seq_len = 10
        encoder_seq_len = 15
        hidden_size = self.pytorch_model.config.encoder.hidden_size
        
        dummy_decoder_input_ids = torch.randint(0, self.tokenizer.vocab_size, (batch_size, decoder_seq_len), dtype=torch.long)
        dummy_decoder_attention_mask = torch.ones((batch_size, decoder_seq_len), dtype=torch.long)
        dummy_encoder_hidden_states = torch.randn((batch_size, encoder_seq_len, hidden_size))
        dummy_encoder_attention_mask = torch.ones((batch_size, encoder_seq_len), dtype=torch.long)
        
        # Wrap decoder for ONNX export
        class DecoderWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.decoder = model.decoder
                
            def forward(self, decoder_input_ids, decoder_attention_mask, encoder_hidden_states, encoder_attention_mask):
                decoder_outputs = self.decoder(
                    input_ids=decoder_input_ids,
                    attention_mask=decoder_attention_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    use_cache=False  # Disable cache for ONNX
                )
                
                return decoder_outputs.logits
        
        decoder_wrapper = DecoderWrapper(self.pytorch_model)
        decoder_wrapper.eval()
        
        # Export decoder to ONNX
        decoder_onnx_path = os.path.join(self.output_dir, "decoder.onnx")
        
        # Disable scaled_dot_product_attention for ONNX export
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            with torch.no_grad():
                torch.onnx.export(
                    decoder_wrapper,
                    (dummy_decoder_input_ids, dummy_decoder_attention_mask, 
                     dummy_encoder_hidden_states, dummy_encoder_attention_mask),
                    decoder_onnx_path,
                    export_params=True,
                    opset_version=14,
                    do_constant_folding=True,
                    input_names=['decoder_input_ids', 'decoder_attention_mask', 
                               'encoder_hidden_states', 'encoder_attention_mask'],
                    output_names=['logits'],
                    dynamic_axes={
                        'decoder_input_ids': {0: 'batch_size', 1: 'decoder_sequence_length'},
                        'decoder_attention_mask': {0: 'batch_size', 1: 'decoder_sequence_length'},
                        'encoder_hidden_states': {0: 'batch_size', 1: 'encoder_sequence_length'},
                        'encoder_attention_mask': {0: 'batch_size', 1: 'encoder_sequence_length'},
                        'logits': {0: 'batch_size', 1: 'decoder_sequence_length'}
                    },
                    verbose=False
                )
        
        print(f"Decoder exported to: {decoder_onnx_path}")
        return decoder_onnx_path



    def convert_all(self):
        """Convert entire model to ONNX"""
        print("Starting PyTorch to ONNX conversion...")
        print("="*60)
        
        # Convert encoder
        encoder_path = self.convert_encoder()
        
        # Convert decoder
        decoder_path = self.convert_decoder()
        
        print("\nConversion completed!")
        print(f"Encoder ONNX: {encoder_path}")
        print(f"Decoder ONNX: {decoder_path}")
        
        return encoder_path, decoder_path


if __name__ == "__main__":
    # Configure paths
    pytorch_model_path = r"D:\TTS2\check2"
    output_dir = "onnx_models"
    
    print("Setting up environment for ONNX export...")
    
    # Disable Flash Attention if available
    try:
        torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
        print("Disabled Flash Attention for ONNX compatibility")
    except:
        print("Flash Attention settings not available")
    
    # Set environment variable to force eager attention
    os.environ['TORCH_CUDNN_ATTENTION_ALLOW_TF32'] = '0'
    
    # Convert model
    converter = PyTorchToONNXConverter(pytorch_model_path, output_dir)
    encoder_path, decoder_path = converter.convert_all()
    
    print(f"\nConversion finished!")
    print(f"You can now use the ONNX models with the ONNXPipeline class.")