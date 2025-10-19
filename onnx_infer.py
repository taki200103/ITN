import onnxruntime as ort
import numpy as np
from model import init_tokenizer

class ONNXPipeline:
    """Pure ONNX pipeline without PyTorch dependencies"""
    
    def __init__(self, encoder_onnx_path, decoder_onnx_path):
        self.encoder_session = ort.InferenceSession(encoder_onnx_path)
        self.decoder_session = ort.InferenceSession(decoder_onnx_path)
        self.tokenizer = init_tokenizer()
        
        # Cache special tokens
        self.bos_id = self.tokenizer.bos_token_id
        self.eos_id = getattr(self.tokenizer, 'eos_token_id', None)
        self.pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        
        print(f"Loaded encoder: {encoder_onnx_path}")
        print(f"Loaded decoder: {decoder_onnx_path}")
        self._analyze_decoder_inputs()
        
    def _analyze_decoder_inputs(self):
        """Analyze decoder input requirements"""
        print("\nDECODER INPUT ANALYSIS:")
        decoder_inputs = [inp.name for inp in self.decoder_session.get_inputs()]
        decoder_outputs = [out.name for out in self.decoder_session.get_outputs()]
        
        print(f"Required inputs:  {decoder_inputs}")
        print(f"Available outputs: {decoder_outputs}")
        
        for inp in self.decoder_session.get_inputs():
            print(f"  {inp.name}: shape={inp.shape}, type={inp.type}")

    def _create_decoder_inputs(self, generated_tokens, encoder_hidden_states, encoder_attention_mask):
        """Create properly formatted decoder inputs"""
        # Create decoder_input_ids (what decoder expects)
        decoder_input_ids = np.array([generated_tokens], dtype=np.int64)
        
        # Prepare all required inputs based on ONNX signature
        decoder_inputs = [inp.name for inp in self.decoder_session.get_inputs()]
        
        onnx_inputs = {}
        
        # Map inputs correctly
        if "decoder_input_ids" in decoder_inputs:
            onnx_inputs["decoder_input_ids"] = decoder_input_ids
        elif "input_ids" in decoder_inputs:
            onnx_inputs["input_ids"] = decoder_input_ids
            
        if "encoder_hidden_states" in decoder_inputs:
            onnx_inputs["encoder_hidden_states"] = encoder_hidden_states
            
        if "encoder_attention_mask" in decoder_inputs:
            onnx_inputs["encoder_attention_mask"] = encoder_attention_mask
        elif "attention_mask" in decoder_inputs:
            onnx_inputs["attention_mask"] = encoder_attention_mask
            
        # Create decoder attention mask if needed
        if "decoder_attention_mask" in decoder_inputs:
            decoder_attention_mask = np.ones_like(decoder_input_ids, dtype=np.int64)
            onnx_inputs["decoder_attention_mask"] = decoder_attention_mask
            
        return onnx_inputs

    def generate_with_onnx(self, encoder_hidden_states, encoder_attention_mask, max_length=15):
        """Generate with ONNX decoder"""
        
        generated_tokens = [self.bos_id]
        
        for step in range(max_length):
            try:
                # Create properly formatted inputs
                onnx_inputs = self._create_decoder_inputs(
                    generated_tokens, 
                    encoder_hidden_states, 
                    encoder_attention_mask
                )
                
                print(f"  Step {step} inputs: {list(onnx_inputs.keys())}")
                
                # Run ONNX inference
                outputs = self.decoder_session.run(None, onnx_inputs)
                logits = outputs[0]
                
                # Get logits for the last token
                if len(logits.shape) == 3:  # [batch, seq, vocab]
                    next_token_logits = logits[0, -1, :]
                else:  # [batch, vocab] 
                    next_token_logits = logits[0, :]
                
                # Simple repetition penalty
                if len(generated_tokens) > 1:
                    for prev_token in generated_tokens[1:]:  # Skip BOS
                        if 0 <= prev_token < len(next_token_logits):
                            next_token_logits[prev_token] /= 1.5
                
                # Select next token
                next_token = int(np.argmax(next_token_logits))
                
                # Stopping criteria
                if (self.eos_id is not None and next_token == self.eos_id):
                    print(f"  EOS token at step {step}")
                    break
                if (self.pad_id is not None and next_token == self.pad_id):
                    print(f"  PAD token at step {step}")
                    break
                    
                # Prevent immediate repetition
                if len(generated_tokens) >= 2 and next_token == generated_tokens[-1]:
                    next_token_logits[next_token] = -1e9
                    next_token = int(np.argmax(next_token_logits))
                
                generated_tokens.append(next_token)
                print(f"  Step {step}: token={next_token}")
                
            except Exception as e:
                print(f"  Step {step} error: {e}")
                print(f"     Available inputs: {list(onnx_inputs.keys()) if 'onnx_inputs' in locals() else 'N/A'}")
                break
        
        result = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        print(f"  Generated: '{result}'")
        return result

    def process_segment(self, segment_text):
        """Process segment with ONNX"""
        if not segment_text.strip():
            return segment_text
            
        print(f"\nPROCESSING: '{segment_text}'")
        
        try:
            # Tokenize segment
            segment_inputs = self.tokenizer(
                [segment_text], 
                return_tensors="np", 
                padding=True, 
                truncation=True,
                max_length=32
            )
            
            # Encoder inference
            encoder_outputs = self.encoder_session.run(None, {
                "input_ids": segment_inputs['input_ids'].astype(np.int64),
                "attention_mask": segment_inputs['attention_mask'].astype(np.int64)
            })
            
            encoder_hidden_states = encoder_outputs[0]
            encoder_attention_mask = segment_inputs['attention_mask'].astype(np.int64)
            
            # Generate with ONNX decoder
            normalized_text = self.generate_with_onnx(
                encoder_hidden_states, 
                encoder_attention_mask,
                max_length=12
            )
            
            if not normalized_text.strip():
                print(f"  Empty result, using original")
                return segment_text
                
            return normalized_text
            
        except Exception as e:
            print(f"  Process error: {e}")
            return segment_text

    def infer(self, input_text):
        """ONNX inference pipeline"""
        print(f"\n{'='*60}")
        print(f"ONNX INFERENCE: {input_text}")
        
        # Get spoken tagging
        inputs = self.tokenizer([input_text], return_tensors="np", max_length=64, 
                               padding=True, truncation=True)
        
        try:
            encoder_outputs = self.encoder_session.run(None, {
                "input_ids": inputs['input_ids'].astype(np.int64),
                "attention_mask": inputs['attention_mask'].astype(np.int64)
            })
            
            _, spoken_logits = encoder_outputs
            spoken_predictions = np.argmax(spoken_logits, axis=-1)[0][1:-1]
            
        except Exception as e:
            print(f"Encoder error: {e}")
            return input_text
        
        # Process segments
        words = input_text.split()
        result_parts = []
        current_segment = ""
        
        for i, word in enumerate(words):
            if i >= len(spoken_predictions):
                result_parts.append(word)
                continue
                
            pred = spoken_predictions[i]
            
            if pred == 0:  # O - no normalization
                if current_segment:
                    normalized = self.process_segment(current_segment.strip())
                    result_parts.append(normalized)
                    current_segment = ""
                result_parts.append(word)
                
            elif pred == 1:  # B - start segment
                if current_segment:
                    normalized = self.process_segment(current_segment.strip())
                    result_parts.append(normalized)
                current_segment = word
                
            else:  # I - continue segment
                current_segment += " " + word if current_segment else word
        
        # Final segment
        if current_segment:
            normalized = self.process_segment(current_segment.strip())
            result_parts.append(normalized)
        
        final_result = " ".join(result_parts)
        print(f"FINAL RESULT: {final_result}")
        return final_result


if __name__ == "__main__":
    pipeline = ONNXPipeline(
        encoder_onnx_path="onnx_models/encoder.onnx",
        decoder_onnx_path="onnx_models/decoder.onnx"
    )
    
    test_cases = [
        'Hoàng có số điện thoại là không ba tám sáu hai tám tám bảy tám tám',
        'ngày hai chín tháng sáu tôi phải đi học .',
        'vào lúc mười một rưỡi tôi phải đi ăn',
        'chín rưỡi sáng'
    ]
    
    print("TESTING ONNX PIPELINE:")
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTEST {i}:")
        print("="*60)
        result = pipeline.infer(test_case)
    
    print("\nTesting completed!")