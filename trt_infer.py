import os
import tensorrt as trt
import numpy as np
import torch
from model import init_tokenizer


def _first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


class TensorRTPipeline:
    def __init__(self, encoder_engine_path=None, decoder_engine_path=None):
        # Find engines
        enc_path = _first_existing([
            encoder_engine_path,
            "tensorrt_models/encoder.engine",
            "tensorrt_models/encoder.trt"
        ])
        dec_path = _first_existing([
            decoder_engine_path,
            "tensorrt_models/decoder.engine", 
            "tensorrt_models/decoder.trt"
        ])
        
        if not enc_path or not dec_path:
            raise FileNotFoundError(f"Cannot find engines: enc={enc_path}, dec={dec_path}")

        self.tokenizer = init_tokenizer()
        self.device = torch.device("cuda")
        
        # Special tokens
        self.bos_id = getattr(self.tokenizer, "bos_token_id", 0)
        self.eos_id = getattr(self.tokenizer, "eos_token_id", 2) 
        self.pad_id = getattr(self.tokenizer, "pad_token_id", 1)

        # Load engines
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        
        with open(enc_path, "rb") as f:
            self.encoder = runtime.deserialize_cuda_engine(f.read())
        with open(dec_path, "rb") as f:
            self.decoder = runtime.deserialize_cuda_engine(f.read())

        self.encoder_ctx = self.encoder.create_execution_context()
        self.decoder_ctx = self.decoder.create_execution_context()
        
        # Create CUDA stream
        self.stream = torch.cuda.Stream()
        
        print(f"Loaded engines: {enc_path}, {dec_path}")

    def run_encoder(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.shape
        
        # Set shapes
        self.encoder_ctx.set_input_shape("input_ids", (batch_size, seq_len))
        self.encoder_ctx.set_input_shape("attention_mask", (batch_size, seq_len))
        
        # GPU tensors
        input_ids_gpu = torch.from_numpy(input_ids).cuda().contiguous()
        attention_mask_gpu = torch.from_numpy(attention_mask).cuda().contiguous()
        
        # Output tensors
        hidden_states = torch.empty((batch_size, seq_len, 768), dtype=torch.float32, device="cuda")
        spoken_logits = torch.empty((batch_size, seq_len, 3), dtype=torch.float32, device="cuda")
        
        # Bind tensors
        self.encoder_ctx.set_tensor_address("input_ids", input_ids_gpu.data_ptr())
        self.encoder_ctx.set_tensor_address("attention_mask", attention_mask_gpu.data_ptr())
        self.encoder_ctx.set_tensor_address("encoder_hidden_states", hidden_states.data_ptr())
        self.encoder_ctx.set_tensor_address("spoken_logits", spoken_logits.data_ptr())
        
        # Execute
        with torch.cuda.stream(self.stream):
            success = self.encoder_ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        
        if not success:
            raise RuntimeError("Encoder execution failed")
            
        return hidden_states.cpu().numpy(), spoken_logits.cpu().numpy()

    def run_decoder(self, decoder_input_ids, encoder_hidden_states, encoder_attention_mask):
        batch_size, dec_len = decoder_input_ids.shape
        enc_len = encoder_hidden_states.shape[1]
        
        # Set shapes  
        self.decoder_ctx.set_input_shape("decoder_input_ids", (batch_size, dec_len))
        self.decoder_ctx.set_input_shape("decoder_attention_mask", (batch_size, dec_len))
        self.decoder_ctx.set_input_shape("encoder_hidden_states", (batch_size, enc_len, 768))
        self.decoder_ctx.set_input_shape("encoder_attention_mask", (batch_size, enc_len))
        
        # GPU tensors
        dec_ids_gpu = torch.from_numpy(decoder_input_ids).cuda().contiguous()
        dec_mask_gpu = torch.ones_like(dec_ids_gpu)
        enc_hidden_gpu = torch.from_numpy(encoder_hidden_states).cuda().contiguous()
        enc_mask_gpu = torch.from_numpy(encoder_attention_mask).cuda().contiguous()
        
        # Output
        logits = torch.empty((batch_size, dec_len, 64001), dtype=torch.float32, device="cuda")
        
        # Bind
        self.decoder_ctx.set_tensor_address("decoder_input_ids", dec_ids_gpu.data_ptr())
        self.decoder_ctx.set_tensor_address("decoder_attention_mask", dec_mask_gpu.data_ptr())
        self.decoder_ctx.set_tensor_address("encoder_hidden_states", enc_hidden_gpu.data_ptr())
        self.decoder_ctx.set_tensor_address("encoder_attention_mask", enc_mask_gpu.data_ptr())
        self.decoder_ctx.set_tensor_address("logits", logits.data_ptr())
        
        # Execute
        with torch.cuda.stream(self.stream):
            success = self.decoder_ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        
        if not success:
            raise RuntimeError("Decoder execution failed")
            
        return logits.cpu().numpy()

    def generate_with_trt(self, encoder_hidden_states, encoder_attention_mask, max_length=10):
        """Generate with better control"""
        generated = [self.bos_id] if self.bos_id is not None else [0]
        
        for step in range(max_length):
            dec_input = np.array([generated], dtype=np.int64)
            logits = self.run_decoder(dec_input, encoder_hidden_states, encoder_attention_mask)
            
            next_token_logits = logits[0, -1, :].copy()
            
            # Light repetition penalty on recent tokens only
            if len(generated) > 2:
                for prev_token in generated[-2:]:  # Only last 2 tokens
                    if 0 <= prev_token < len(next_token_logits):
                        next_token_logits[prev_token] *= 0.95
            
            # Suppress problematic tokens
            if self.pad_id is not None:
                next_token_logits[self.pad_id] = -1e9
                
            # Suppress EOS only on first step
            if step == 0 and self.eos_id is not None:
                next_token_logits[self.eos_id] *= 0.5
                
            next_token = int(np.argmax(next_token_logits))
            
            # Stop on EOS
            if self.eos_id is not None and next_token == self.eos_id:
                break
                
            generated.append(next_token)
            
        result = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        
        # Clean up artifacts at end
        if result.endswith(' -'):
            result = result[:-2].strip()
        if result.endswith('-'):
            result = result[:-1].strip()
            
        return result

    def process_segment(self, segment_text):
        if not segment_text.strip():
            return segment_text
            
        try:
            inputs = self.tokenizer([segment_text], return_tensors="np", 
                                  padding=True, truncation=True, max_length=32)
            
            enc_states, _ = self.run_encoder(
                inputs["input_ids"].astype(np.int64),
                inputs["attention_mask"].astype(np.int64)
            )
            
            result = self.generate_with_trt(enc_states, inputs["attention_mask"].astype(np.int64))
            return result if result.strip() else segment_text
            
        except Exception as e:
            print(f"Segment error: {e}")
            return segment_text

    def infer(self, input_text):
        print(f"INPUT: {input_text}")
        
        inputs = self.tokenizer([input_text], return_tensors="np", max_length=64,
                               padding=True, truncation=True)
        
        try:
            _, spoken_logits = self.run_encoder(
                inputs["input_ids"].astype(np.int64),
                inputs["attention_mask"].astype(np.int64)
            )
            
            # Get predictions (skip special tokens)
            spoken_preds = np.argmax(spoken_logits, axis=-1)[0][1:-1]
            
        except Exception as e:
            print(f"Encoder error: {e}")
            return input_text
        
        # Process by BIO tags
        words = input_text.split()
        result_parts = []
        current_segment = ""
        
        for i, word in enumerate(words):
            if i >= len(spoken_preds):
                result_parts.append(word)
                continue
                
            pred = spoken_preds[i]
            
            if pred == 0:  # O
                if current_segment:
                    normalized = self.process_segment(current_segment.strip())
                    result_parts.append(normalized)
                    current_segment = ""
                result_parts.append(word)
                
            elif pred == 1:  # B
                if current_segment:
                    normalized = self.process_segment(current_segment.strip())
                    result_parts.append(normalized)
                current_segment = word
                
            else:  # I
                current_segment += " " + word if current_segment else word
        
        if current_segment:
            normalized = self.process_segment(current_segment.strip())
            result_parts.append(normalized)
        
        result = " ".join(result_parts)
        print(f"OUTPUT: {result}")
        return result


if __name__ == "__main__":
    pipeline = TensorRTPipeline()
    
    tests = [
        'Hoàng có số điện thoại là không ba tám sáu hai tám tám bảy tám tám',
        'ngày hai chín tháng sáu tôi phải đi học .',
        'vào lúc mười một rưỡi tôi phải đi ăn', 
        'chín rưỡi sáng',
        'hai mươi ba phút'
    ]
    
    for i, text in enumerate(tests, 1):
        print(f"\nTEST {i}:")
        print("="*50)
        pipeline.infer(text)