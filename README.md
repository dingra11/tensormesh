# TensorMesh
Local multi-process data-parallel training research prototype. A real ring collective synchronizes gradients for a small linear regression workload. CPU backend is tested; optional CUDA backend is experimental and host-staged.

## Quick start (macOS / Linux)
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m uvicorn app:app --port 8080
```
Open http://localhost:8080. Or `docker compose up --build` for CPU mode. Launch 3 workers, 20 steps and view the actual loss curve. Resume uses weights from the latest checkpoint, not exact training state.

## Architecture
```mermaid
flowchart LR
 UI --> API --> Coordinator
 Coordinator --> W0[Worker 0]
 Coordinator --> W1[Worker 1]
 Coordinator --> W2[Worker 2]
 W0 -->|Queue| W1 -->|Queue| W2 -->|Queue| W0
 W0 --> Telemetry
 W1 --> Telemetry
 W2 --> Telemetry
 Telemetry --> Checkpoint
 Telemetry --> UI
```
`engine.py`: spawn workers with deterministic data shards, calculate local gradients, circulate each original gradient through the ring, average, update replicated weights, verify replicas match and aggregate telemetry. This is full-vector circulation, not bandwidth-optimal segmented reduce-scatter/all-gather. Coordinator detects worker errors/timeouts and terminates children. `app.py`: single active job, input validation, background coordinator, atomic checkpoint replacement. `web/`: experiment studio, live loss and timing. `test_engine.py`: convergence, replica consistency (checked in engine), single worker, injected failure and validation.

## CUDA experiment
On a Linux NVIDIA machine install a CuPy wheel compatible with the CUDA driver/toolkit, set ENABLE_CUDA=1, and choose cuda in UI. Worker rank maps to a separate device; requires at least as many devices as workers. Gradients traverse host queues; no NCCL, custom CUDA kernels, cross-machine networking, model parallelism or mixed precision. GPU path is not validated. This is not a replacement for PyTorch Distributed. Roadmap: GPU-resident collectives, segmented ring, true multi-node transport, scheduler and reproducible baseline tests.

## Test
`OPENBLAS_NUM_THREADS=1 python -m pytest -q`. API GET `/api/status`, POST `/api/train` with `{"workers":3,"steps":20,"backend":"cpu","resume":false}`. No authentication; use localhost, single uvicorn worker. Checkpoint is a weights-only recovery aid, not automatic worker restart.
