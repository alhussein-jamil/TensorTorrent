<p align="center">
  <img src="docs/figures/logo-banner.png" width="560" alt="TensorTorrent">
  <br><strong>Run PyTorch models larger than GPU memory.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-prefetch-works">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/guides/large-models.md">Large models</a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

**Keep your PyTorch module. Give it a memory budget.** TensorTorrent profiles one machine, simulates execution plans in Rust, then runs the model with PyTorch. It can keep frequently used weights on the GPU, stream others from RAM or disk, and choose CPU execution when transfers cost too much.

On an 8 GB laptop GPU, we ran **8.25 GiB of FP32 weights** with a **1 GiB device budget**. Peak PyTorch GPU allocation reached **515 MiB**. [See the workload and limits](#benchmarks).

## Install

Linux · Python 3.10–3.13 · PyTorch 2.4+ · [CI](https://github.com/alhussein-jamil/TensorTorrent/actions/workflows/ci.yml) · [PyPI](https://pypi.org/project/tensortorrent/)

Install PyTorch for your accelerator first. For the published release, run `python -m pip install tensortorrent`. For the streaming and tracing examples below, use this checkout with [Rust and uv installed](docs/getting-started/installation.md).

```bash
git clone https://github.com/alhussein-jamil/TensorTorrent.git
cd TensorTorrent
make sync
source .venv/bin/activate
tensortorrent doctor
```

## Quick start

Try streaming on a small model first. Eight linear layers hold 32 MiB of weights. A 12 MiB RAM budget forces the parameter store to fetch weights from a local file. This example also runs on CPU.

```python
import torch
from torch import nn
import tensortorrent as tt

model = nn.Sequential(*(nn.Linear(1024, 1024, bias=False) for _ in range(8))).eval()
x = torch.randn(16, 1024)
with torch.no_grad():
    expected = model(x)

config = tt.CompileConfig(ram_budget_bytes=12 << 20, use_torch_compile=False)
with tt.compile(model, (x,), config=config, trace_path="forward.json") as compiled:
    actual = compiled(x)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
    print(compiled.explain())
    print(compiled.profile().get("storage"))
```

Open `forward.json` in a Chrome trace viewer. Look for operator durations and, with CUDA profiling enabled, memory copies and kernels on separate streams. Tracing runs one extra forward and records model metadata. Omit `trace_path` for normal execution.

For your own model, start with representative inputs and set `vram_budget_bytes` to leave space for other GPU users. If the weights fit in host memory, omit `ram_budget_bytes`. [Choose budgets and inspect the plan →](docs/guides/large-models.md)

## How prefetch works

While the GPU runs region A, a copy stream can move B into VRAM and a storage worker can read C into RAM. The exported graph tells the scheduler which weights come next.

![Timeline showing reads, host-to-device copies and GPU compute overlapping across three regions](docs/figures/overlap.svg)

Lookahead needs space for more than one region. TensorTorrent compares schedules against available memory and measured transfer costs. Longer kernels can hide more of the next copy. When a copy outlasts the available compute, the GPU still waits.

## Benchmarks

**Does overlap save time?** On an RTX 3070 Ti Laptop GPU with PyTorch 2.15, we compared the same ten-layer FP32 network with prefetch disabled and one region ahead. The model held 160 MiB of weights with a 128 MiB device budget.

| Weight source | Prefetch off | One ahead | Copy time overlapping GPU kernels, one ahead |
| --- | ---: | ---: | ---: |
| RAM | 21.29 ms | 19.42 ms | 39.1% |
| Disk-backed pack · 56 MiB RAM budget | 74.63 ms | 66.90 ms | 19.9% |

Each latency is the median of seven warm forwards. Overlap comes from a separate CUDA trace. The OS can cache pack reads. Overlap measures simultaneous activity, so a 39% overlap does **not** imply a 39% speedup.

Run the [benchmark](benchmarks/micro/transfer_overlap.py) from a source checkout with CUDA and CUPTI.

```bash
OMP_NUM_THREADS=3 python -m benchmarks.micro.transfer_overlap
```

**Can a model exceed physical VRAM?** A separate capacity test used 33 biased `nn.Linear(8192, 8192)` layers, FP32 inputs of shape `(16, 8192)`, a 900 MiB RAM budget and a 1 GiB VRAM budget. With `devices="cuda"` and `use_torch_compile=False`, one warm forward including output transfer took **5.18 s**. Output matched CPU eager within `rtol=1e-4`, `atol=1e-5`. The 515 MiB peak measures allocations tracked by PyTorch. CUDA context, allocator reserves and other processes can increase total VRAM use.

[Benchmark methodology](docs/product/benchmarks.md) · [Earlier comparisons, raw results and failures](benchmarks/evidence/)

## When to use

Use TensorTorrent for single-host workloads where placement or memory pressure matters. For a model that fits comfortably, benchmark eager PyTorch first.

- Streaming requires a graph PyTorch can export. Each scheduled region, its activations and staging buffers must fit.
- The RAM budget limits resident weights in the streaming store. Initial loading, the original module, export and OS file caching can consume additional RAM.
- **Alpha.** Validate your own shapes, numerical tolerances and hardware before deployment. Run `tensortorrent validate-hardware --output artifacts/validation_report.json`.

## Docs

- [Save and reload models](docs/getting-started/quickstart.md) · [Configuration](docs/reference/configuration.md) · [FAQ](docs/reference/faq.md)
- [Architecture](docs/architecture/architecture.md) · [Planner](docs/architecture/planner.md) · [Runtime](docs/architecture/runtime.md)
- [Product scope](docs/product/PRODUCT.md) · [Resource budgets](docs/product/resource_budgets.md) · [Deployment](docs/product/deployment.md)

## License

[Apache License 2.0](LICENSE)
