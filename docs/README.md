# TensorTorrent documentation

[![TensorTorrent](figures/logo-banner.png)](../README.md)

Start with the [runnable streaming example](../README.md#quick-start). For a model larger than GPU memory, [set budgets and measure transfer overlap](guides/large-models.md).

[Install](getting-started/installation.md) · [Quickstart](getting-started/quickstart.md) · [Architecture](architecture/architecture.md) · [FAQ](reference/faq.md) · [README](../README.md)

## Start here

| Document | Use it for |
| --- | --- |
| [Installation](getting-started/installation.md) | wheels or source build |
| [Quickstart](getting-started/quickstart.md) | compile, inspect, save, reload |
| [Configuration](reference/configuration.md) | `CompileConfig` knobs |
| [FAQ](reference/faq.md) | common failure modes |

## Architecture

| Document | Scope |
| --- | --- |
| [Architecture](architecture/architecture.md) | portable vs specialize pipeline |
| [Planner](architecture/planner.md) | search, top-K, DES |
| [Runtime](architecture/runtime.md) | schedule, residency, capacity leases, cancel |
| [Heterogeneous hardware](architecture/heterogeneous_hardware.md) | resource graph |
| [Backends](architecture/backends.md) | built-in and plugins |

## Guides

| Document | Scope |
| --- | --- |
| [Large models](guides/large-models.md) | budgets, streaming, hoist, spill |
| [Training](guides/training.md) | opt-in autograd path |
| [Deployment](product/deployment.md) | serving, cancel, validation |
| [Resource budgets](product/resource_budgets.md) | cgroups, headroom, shared capacity |

## Project

| Document | Scope |
| --- | --- |
| [Product scope](product/PRODUCT.md) | in/out of scope, support levels |
| [Benchmarks](../benchmarks/evidence/) | Measured capacity report |
| [Benchmark methodology](product/benchmarks.md) | how benches are timed |
| [Anti-patterns](reference/anti_patterns.md) | contributor invariants |
| [Contributing](../CONTRIBUTING.md) | local checks and PRs |
| [Releasing](RELEASING.md) | version and publish |
| [Figures](figures/README.md) | diagram assets |
