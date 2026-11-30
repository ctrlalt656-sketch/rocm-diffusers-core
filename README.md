# ROCm-Diffusers: High-Throughput Latent Diffusion & UNet/DiT Pipeline

Distributed Latent Diffusion & Video Generation Pipeline Optimized for AMD ROCm 6.x and PyTorch HIP

## Architecture Overview
Memory-efficient cross-attention dispatch and FP16/BF16 autocast pipeline for generative image and video on AMD Instinct.

## AMD ROCm Hardware Integration
Engineered specifically to maximize compute throughput on AMD Instinct (MI210, MI250, MI300X) and Radeon GPUs utilizing PyTorch HIP:
- Native FP16 / BF16 mixed-precision pipeline
- Optimized memory transfer bypassing CPU host overhead
- Containerized deployment ready for ROCm 6.x

## Quick Start
```bash
git clone https://github.com/ctrlalt656-sketch/rocm-diffusers-core.git
cd rocm-diffusers-core
pip install -r requirements.txt
python benchmark.py
```

## Docker Execution
```bash
docker build -t rocm-diffusers-core .
docker run --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined rocm-diffusers-core
```

## License
MIT License. Maintained by ctrlalt656-sketch.
