import tensorrt as trt
import os, json
import onnx
from pathlib import Path


class ONNXToTensorRTConverter:
    def __init__(self, onnx_models_dir="onnx_models", trt_models_dir="tensorrt_models"):
        self.onnx_models_dir = onnx_models_dir
        self.trt_models_dir = trt_models_dir
        os.makedirs(trt_models_dir, exist_ok=True)
        self.logger = trt.Logger(trt.Logger.WARNING)
        print(f"TensorRT version: {trt.__version__}")
        
        # Get model info from ONNX files
        self.encoder_info = self._get_onnx_info(os.path.join(onnx_models_dir, "encoder.onnx"))
        self.decoder_info = self._get_onnx_info(os.path.join(onnx_models_dir, "decoder.onnx"))

    def _get_onnx_info(self, onnx_path):
        """Extract tensor information from ONNX model"""
        if not os.path.exists(onnx_path):
            print(f"Warning: {onnx_path} not found")
            return {}
            
        try:
            model = onnx.load(onnx_path)
            info = {}
            
            # Get input/output shapes and names
            for input in model.graph.input:
                info[input.name] = {
                    'shape': [dim.dim_value if dim.dim_value > 0 else -1 for dim in input.type.tensor_type.shape.dim],
                    'dtype': input.type.tensor_type.elem_type
                }
            
            for output in model.graph.output:
                info[output.name] = {
                    'shape': [dim.dim_value if dim.dim_value > 0 else -1 for dim in output.type.tensor_type.shape.dim],
                    'dtype': output.type.tensor_type.elem_type
                }
                
            return info
        except Exception as e:
            print(f"Error reading ONNX model {onnx_path}: {e}")
            return {}

    def build_engine(self, onnx_path, engine_path,
                     max_batch_size=1, max_seq_length=128,
                     fp16=True, int8=False):
        print(f"\nBuilding TensorRT engine from: {onnx_path}")
        print(f"  → Saving to: {engine_path}")

        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self.logger)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                print("ERROR: Failed to parse ONNX model")
                for i in range(parser.num_errors):
                    print(parser.get_error(i))
                return None

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)

        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("✓ FP16 enabled")
        if int8 and builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            print("✓ INT8 enabled (need calibration)")

        profile = builder.create_optimization_profile()
        model_name = Path(onnx_path).stem
        
        # Get hidden size from ONNX model info
        if model_name == "encoder":
            encoder_info = self.encoder_info
            hidden_size = 768  # Default fallback
            if "encoder_hidden_states" in encoder_info:
                hidden_size = encoder_info["encoder_hidden_states"]["shape"][-1]
            
            print(f"  → Encoder hidden size: {hidden_size}")
            
            profile.set_shape("input_ids",
                              (1, 1),
                              (max_batch_size, max_seq_length // 2),
                              (max_batch_size, max_seq_length))
            profile.set_shape("attention_mask",
                              (1, 1),
                              (max_batch_size, max_seq_length // 2),
                              (max_batch_size, max_seq_length))
                              
        elif model_name == "decoder":
            decoder_info = self.decoder_info
            hidden_size = 768  # Default fallback
            if "encoder_hidden_states" in decoder_info:
                hidden_size = decoder_info["encoder_hidden_states"]["shape"][-1]
            
            print(f"  → Decoder hidden size: {hidden_size}")
            
            profile.set_shape("decoder_input_ids",
                              (1, 1),
                              (max_batch_size, max_seq_length // 4),
                              (max_batch_size, max_seq_length // 2))
            profile.set_shape("decoder_attention_mask",
                              (1, 1),
                              (max_batch_size, max_seq_length // 4),
                              (max_batch_size, max_seq_length // 2))
            profile.set_shape("encoder_hidden_states",
                              (1, 1, hidden_size),
                              (max_batch_size, max_seq_length // 2, hidden_size),
                              (max_batch_size, max_seq_length, hidden_size))
            profile.set_shape("encoder_attention_mask",
                              (1, 1),
                              (max_batch_size, max_seq_length // 2),
                              (max_batch_size, max_seq_length))

        config.add_optimization_profile(profile)

        print("→ Building serialized network (may take a while)...")
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            print("ERROR: build failed")
            return None

        with open(engine_path, "wb") as f:
            f.write(plan)
        print(f"✓ Engine saved: {engine_path}")
        return engine_path

    def convert_all(self, max_batch_size=1, max_seq_length=128,
                    fp16=True, int8=False):
        print("\nStarting ONNX → TensorRT conversion...")
        print("=" * 60)
        
        # Print ONNX model info
        if self.encoder_info:
            print("Encoder ONNX info:")
            for name, info in self.encoder_info.items():
                print(f"  {name}: {info['shape']}")
        
        if self.decoder_info:
            print("Decoder ONNX info:")
            for name, info in self.decoder_info.items():
                print(f"  {name}: {info['shape']}")

        enc_engine = self.build_engine(
            os.path.join(self.onnx_models_dir, "encoder.onnx"),
            os.path.join(self.trt_models_dir, "encoder.engine"),
            max_batch_size, max_seq_length, fp16, int8
        )
        dec_engine = self.build_engine(
            os.path.join(self.onnx_models_dir, "decoder.onnx"),
            os.path.join(self.trt_models_dir, "decoder.engine"),
            max_batch_size, max_seq_length, fp16, int8
        )

        if enc_engine and dec_engine:
            cfg = {
                "max_batch_size": max_batch_size,
                "max_seq_length": max_seq_length,
                "fp16": fp16,
                "int8": int8,
                "encoder_engine": enc_engine,
                "decoder_engine": dec_engine,
                "encoder_info": self.encoder_info,
                "decoder_info": self.decoder_info
            }
            with open(os.path.join(self.trt_models_dir, "config.json"), "w") as f:
                json.dump(cfg, f, indent=2)
            print("\n✅ Conversion completed successfully!")
            return enc_engine, dec_engine
        else:
            print("\n❌ Conversion failed")
            return None, None


if __name__ == "__main__":
    converter = ONNXToTensorRTConverter()
    converter.convert_all(max_batch_size=1, max_seq_length=64, fp16=True, int8=False)
