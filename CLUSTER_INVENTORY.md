# Axyndra Authorized Cluster Inventory

Verified live read-only hardware inventory (`$0.00` cloud spend). **Zero passwords, tokens, or private key material are stored in this file.**

| Host / Node | Connection (non-secret alias / method) | OS / Arch | GPU & VRAM | Python Environment | Protected / Hands-Off Services | Role (Path A / Path B) |
|---|---|---|---|---|---|---|
| **Local Workstation** | Local shell (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1`) | Windows (`AMD64`) | **RTX 4090** (`24 GiB`, Ada, index `1`; **exclude** laptop RTX 4060 index `0`) | `c:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\cuda-venv\Scripts\python.exe` | Laptop RTX 4060 (`index 0`) | Primary `4B`/`14B` RLVR, Long-CoT SFT, `axyndra-serve` & RAG benchmarks |
| **DGX Spark (`GB10`)** | `ssh spark` (`100.93.51.94`, `device=1`, `--memory=88g --memory-swap=88g`, omit `expandable_segments`) | Linux (`aarch64`) | **NVIDIA GB10** (`121.7 GiB` unified Blackwell) | Docker `nvcr.io/nvidia/pytorch:26.07-py3` | `spark-lan-api`, `spark-qwen27-lan` | `35B+` eval/confirm, teacher Long-CoT generation, rejection sampling |
| **DGX Spark (`3090`)** | `ssh spark` (`100.93.51.94`, `device=0`, `expandable_segments:True`) | Linux (`aarch64`) | **RTX 3090** (`24 GiB`, Ampere) | Docker `nvcr.io/nvidia/pytorch:26.07-py3` | `spark-lan-api`, `spark-qwen27-lan` | Parallel `14B` NF4 RLVR, fast Triton-enabled frontier eval |
| **DesktopBig** | `ssh desktopbig-rvtv` (`100.100.46.67`) | Windows (`AMD64`) | **RTX 5070** (`12,227 MiB`, Blackwell) | `$HOME\axyndra-track3\.venv\Scripts\python.exe` (`PyTorch 2.10.0+cu128`, `transformers`, `datasets`, `accelerate`, `scipy`, `sympy`) | Any pre-existing `STOP`/`HOLD` markers | `4B` BF16 checkpoint scaling evals, ablation controls, `axyndra-ttt` search |
| **PrintRoom** | `ssh -F ~/.ssh/astra-printroom/config astra-printroom` | Windows (`AMD64`) | **RTX 3060 Laptop GPU** (`6,144 MiB`, Ampere) | `$HOME\AxyndraLab\env\Scripts\python.exe` (`PyTorch 2.7.1+cu118`, `sympy`) | Any pre-existing `AxyndraLab` locks | Verifier workers, CPU/RAG indexing, lightweight `<=3B`/quantized evals |
| **Jetson Orin Nano Super** | `ssh -i ~/.ssh/gpu_server robot@100.71.146.127` | Linux (`aarch64`) | **Orin (nvgpu)** (`7.4 GiB` unified, `~2.5 GiB` free; `118 GiB` free NVMe) | `/usr/bin/python3`, `docker`, compiled Orin CUDA `llama-server` | `hermes-agent`, `clawmem` (`port 8088`), `sdrtrunk` units | Edge `tx_memory` / `axyndra-infer` latency validation & tiny CPU workers |

## Cluster Hygiene Rules
1. Always assert GPU model name at script start (`assert_gpu_name`). Never allocate laptop RTX 4060 (`index 0`).
2. Never stop, restart, or starve protected Spark (`spark-lan-api`, `spark-qwen27-lan`) or Jetson (`hermes-agent`, `clawmem`, `sdrtrunk`) services.
3. Preserve exact `manifest_sha256` zero-leakage guarantees across every node (`0` confirmation tuning).
4. Respect remote disk space and clean up temporary staging folders when done.
