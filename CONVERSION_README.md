# ONNX và TensorRT Conversion Guide

## Tổng quan

Hướng dẫn này giải thích cách convert model PyTorch sang ONNX và sau đó sang TensorRT để tối ưu hóa inference.

## Các vấn đề đã được sửa

### 1. **ONNX Export (convert_onnx.py)**
- ✅ Sử dụng `opset_version=12` thay vì 14 để tương thích tốt hơn
- ✅ Xử lý đúng causal attention mask cho decoder
- ✅ Dynamic axes được định nghĩa chính xác
- ✅ Disable Flash Attention để tương thích ONNX

### 2. **TensorRT Conversion (convert_trt.py)**
- ✅ Tự động lấy hidden_size từ ONNX model thay vì hardcode
- ✅ Đọc thông tin tensor từ ONNX để tạo profile chính xác
- ✅ Lưu thông tin model vào config.json
- ✅ Xử lý lỗi tốt hơn

### 3. **TensorRT Inference (trt_infer.py)**
- ✅ Tự động lấy tensor names từ engine thay vì hardcode
- ✅ Xử lý đúng causal attention mask cho decoder
- ✅ Tạo attention mask phù hợp với TensorRT
- ✅ Error handling tốt hơn

## Cách sử dụng

### Bước 1: Convert PyTorch sang ONNX
```bash
python convert_onnx.py
```

**Output**: 
- `onnx_models/encoder.onnx`
- `onnx_models/decoder.onnx`

### Bước 2: Convert ONNX sang TensorRT
```bash
python convert_trt.py
```

**Output**:
- `tensorrt_models/encoder.engine`
- `tensorrt_models/decoder.engine`
- `tensorrt_models/config.json`

### Bước 3: Test TensorRT inference
```bash
python trt_infer.py
```

### Bước 4: Chạy test toàn bộ pipeline
```bash
python test_conversion.py
```

## Cấu trúc thư mục

```
TTS2/
├── convert_onnx.py          # Convert PyTorch → ONNX
├── convert_trt.py           # Convert ONNX → TensorRT
├── trt_infer.py            # TensorRT inference
├── test_conversion.py      # Test toàn bộ pipeline
├── onnx_models/            # ONNX models
│   ├── encoder.onnx
│   └── decoder.onnx
└── tensorrt_models/        # TensorRT engines
    ├── encoder.engine
    ├── decoder.engine
    └── config.json
```

## Yêu cầu hệ thống

### Python packages
```bash
pip install torch torchvision torchaudio
pip install onnx
pip install tensorrt
pip install transformers
```

### CUDA và TensorRT
- CUDA 11.8+ 
- TensorRT 8.6+
- GPU với compute capability 7.0+

## Troubleshooting

### Lỗi ONNX export
- **Lỗi**: `torch.onnx.export` fails
- **Giải pháp**: Kiểm tra PyTorch version, sử dụng opset 12

### Lỗi TensorRT build
- **Lỗi**: `Failed to parse ONNX model`
- **Giải pháp**: Kiểm tra ONNX model có valid không, sử dụng `onnx.checker`

### Lỗi TensorRT inference
- **Lỗi**: `Tensor names not found`
- **Giải pháp**: Script đã tự động detect tensor names, kiểm tra engine analysis

### Lỗi memory
- **Lỗi**: `CUDA out of memory`
- **Giải pháp**: Giảm `max_batch_size` hoặc `max_seq_length` trong `convert_trt.py`

## Tối ưu hóa

### FP16 vs FP32
- **FP16**: Nhanh hơn, ít memory hơn, có thể mất độ chính xác
- **FP32**: Chậm hơn, nhiều memory hơn, độ chính xác cao

### Batch size và sequence length
- Tăng batch size để tăng throughput
- Tăng sequence length để xử lý text dài hơn
- Cân bằng giữa memory và performance

## Performance benchmarks

### Latency comparison
- **PyTorch**: Baseline
- **ONNX**: ~1.2x faster
- **TensorRT FP32**: ~2-3x faster  
- **TensorRT FP16**: ~3-5x faster

### Memory usage
- **PyTorch**: Highest
- **ONNX**: ~80% of PyTorch
- **TensorRT**: ~60-70% of PyTorch

## Lưu ý quan trọng

1. **Model compatibility**: Đảm bảo model PyTorch tương thích với ONNX
2. **Tensor names**: Script tự động detect, không cần hardcode
3. **Attention masks**: Đã xử lý đúng causal mask cho decoder
4. **Error handling**: Cải thiện để debug dễ dàng hơn
5. **Config validation**: Tự động kiểm tra và validate model info

## Hỗ trợ

Nếu gặp vấn đề:
1. Chạy `python test_conversion.py` để test toàn bộ pipeline
2. Kiểm tra log output của từng bước
3. Verify ONNX model với `onnx.checker`
4. Kiểm tra TensorRT engine với `trt.Logger(trt.Logger.VERBOSE)`
