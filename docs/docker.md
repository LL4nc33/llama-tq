# Docker

## Published images

This fork publishes CPU images for `linux/amd64`:

| Image | Contents |
| --- | --- |
| `ghcr.io/ll4nc33/llama-tq:server` | `llama-server` |
| `ghcr.io/ll4nc33/llama-tq:light` | `llama-cli` and `llama-completion` |
| `ghcr.io/ll4nc33/llama-tq:full` | all tools plus the Python scripts to convert and quantize models |

```bash
docker run -v /path/to/models:/models -p 8080:8080 ghcr.io/ll4nc33/llama-tq:server \
  -m /models/model.gguf --host 0.0.0.0 --port 8080
```

The TurboQuant KV types need a GPU backend, CUDA or Vulkan: build a CUDA or Vulkan image locally (below) or use the
[release archive](https://github.com/LL4nc33/llama-tq/releases) for your GPU generation. The images of upstream
llama.cpp (`ghcr.io/ggml-org/llama.cpp`) do not contain the changes of this fork.

## CUDA image, built locally

Needs the [NVIDIA container toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) on the host.

```bash
# 75 Turing, 86 Ampere, 89 Ada, 120 Blackwell; several as "86;89"
docker build -t llama-tq:server-cuda --target server --build-arg CUDA_DOCKER_ARCH=86 -f .devops/cuda.Dockerfile .

# Blackwell: CUDA 12.8 works, 12.9 as for the release archive
docker build -t llama-tq:server-cuda --target server --build-arg CUDA_DOCKER_ARCH=120 \
  --build-arg CUDA_VERSION=12.9.1 -f .devops/cuda.Dockerfile .

docker run --gpus all -v /path/to/models:/models -p 8080:8080 llama-tq:server-cuda \
  -m /models/model.gguf -ngl 99 -fa on -ctk q8_0 -ctv vtq4_1 --host 0.0.0.0 --port 8080
```

Build arguments: `CUDA_VERSION` (default `12.8.1`, also for Blackwell, see [build.md](build.md#build-llama-tq-locally)),
`CUDA_DOCKER_ARCH` (default: all architectures of the CMake build, which takes much longer). The targets `full`, `light` and `server` match the published images.

The Vulkan Dockerfile in [.devops/](../.devops/) builds this fork with the TurboQuant KV types. The other backends (ROCm,
MUSA, SYCL, OpenVINO) have Dockerfiles as in upstream; they are built and used the same way, contain no TurboQuant KV
types and are not tested with this fork.
