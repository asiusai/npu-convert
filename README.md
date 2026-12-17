# npu-convert

Convert, calibrate, quantize, and score openpilot models (`big.safetensors` and `monitoring.safetensors`) for the Asius Hexagon DSP NPU.

## Big driving model (`big.safetensors`)

Run in a working directory that contains `big_driving_tinygrad.pkl`, `big_driving_supercombo.onnx` (structure template from openpilot commit `6107da1cd`), and `calibration/` + `test/` window directories from `export_images.py`:

```bash
python big/extract.py big_driving_tinygrad.pkl big_driving_supercombo.onnx weights.pt
python big/ranges.py
python big/policy.py cuda:0
python big/vision.py cuda:0
python big/heads.py cuda:0
python big/export.py big_driving_tinygrad.pkl ../openpilot/openpilot/selfdrive/npu/models
```

Optional validation:

```bash
python big/reference.py DRIVE.npz reference.npz
python big/score.py OUTPUTS_DIR DRIVE.npz...
```

## Driver monitoring model (`monitoring.safetensors`)

```bash
python export_images.py monitoring monitoring-images/ SEGMENT...
python calibrate.py dmonitoring_model.onnx monitoring_calibration.npz monitoring-images/*.npy
python compile_npu.py dmonitoring_model.onnx monitoring_calibration.npz ../openpilot/openpilot/selfdrive/npu/models
```

## Files

- `layout.py`: safetensors reader/writer and Hexagon DSP tile packer.
- `compile_npu.py`: ONNX parser, GELU tables, `monitoring.safetensors` exporter, and shared `publish()` helper.
- `calibrate.py`: calibration range and bias-correction builder for `monitoring.safetensors`.
- `export_images.py`: extracts warped driving windows, drives, and driver-camera frames from recorded segments (runs in openpilot's Python environment).
- `big/`: PyTorch GPU pipeline for the big driving model (ConvNeXt vision encoder with dense scale search, DSP-scale refinement, and per-row CV ridge compensation; temporal policy transformers with `pz=1.0`, multi-window peaks, residual compensation, and final-token bias correction; sequential output-head quantization with cyclic coordinate descent).
