# Canopy Lite

**Local LLM inference for laptops.** By [OpenFolie](https://openfolie.org).

[![Rust](https://img.shields.io/badge/Rust-8D482C?style=flat-square)](Cargo.toml)
[![GGUF](https://img.shields.io/badge/GGUF-31704B?style=flat-square)](docs/src/models.md)
[![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-455A64?style=flat-square)](LICENSE)

Canopy Lite is a Rust inference engine for running GGUF language models on
machines with limited RAM, mixed CPU cores, and integrated graphics. It focuses
on inference speed and model compatibility on everyday hardware and builds on
[Kinetic by Velocity](https://github.com/Veloresearch/kinetic).

## Quick start

Install Git, Rust through [rustup](https://rustup.rs/), and a C toolchain.
The workspace selects its Rust version from
[rust-toolchain.toml](rust-toolchain.toml). The commands below build the CPU
version and set up `cy` as a shell alias. Keep using the same interactive
shell from the repository root.

```sh
git clone https://github.com/openfolie/canopy-lite.git
cd canopy-lite
cargo build --locked --release -p kinetic-cli --no-default-features
alias cy='./target/release/kinetic'
```

Start with a single-file GGUF for a supported model, or download
[Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf)
(491 MB). Set `MODEL` to the file's path.

```sh
MODEL=./qwen2.5-0.5b-instruct-q4_k_m.gguf
cy info "$MODEL"
cy run "$MODEL" --device cpu -c 2048 -n 64 \
  "Why does the Moon have phases? Answer in two sentences."
```

For an interactive session, use `cy chat "$MODEL" --device cpu -c 2048`.
The context limit covers the prompt and generated tokens.

## Use a GPU or connect an app

### Vulkan

For a compatible Vulkan driver and model, build with the Vulkan feature and
select it explicitly.

```sh
cargo build --locked --release -p kinetic-cli --no-default-features --features vulkan
cy chat "$MODEL" --device vulkan -c 2048
```

An integrated GPU shares system memory with the CPU. Allow room for model
buffers and the context cache when choosing a model and context length.

### Local API

To use a local client that speaks the OpenAI API, start the server and set the
client's base URL to `http://127.0.0.1:8080/v1`.

```sh
cy serve "$MODEL" --device cpu --host 127.0.0.1 -c 2048 --parallel 1
```

From another terminal, check that the server is ready:

```sh
curl -fsS http://127.0.0.1:8080/v1/health
```

See the [command reference](docs/src/cli.md),
[device options](docs/src/devices.md), and [server API](docs/src/server.md) for
details.

## Compatibility

Canopy Lite is in early development. Supported GGUF families include Qwen2.5,
Qwen3, Qwen3.5, Gemma 3, and Llama-family models. Support depends on the model
architecture, tensor formats, and selected CPU, Vulkan, or CUDA backend. Use
`cy info` to inspect a file before loading it. [Models and formats](docs/src/models.md)

## How inference runs

```mermaid
flowchart LR
    Input["Terminal or local HTTP request"] --> Engine["Inference engine"]
    GGUF["Local GGUF file"] --> Loader["Load model and map weights"]
    Loader --> Engine
    Engine --> Backend["CPU, Vulkan, or CUDA"]
    Backend --> Output["Sample and stream tokens"]
```

The CLI and server share the inference engine. The model loader reads GGUF
metadata and selects the architecture. The configured backend processes the
prompt and generates logits for sampling while keeping the sequence state
between tokens. [Model loader](crates/kinetic-models/src/lib.rs),
[engine and backends](crates/kinetic-server/src/lib.rs)

## Reference benchmarks

The first baseline used Qwen2.5-0.5B-Instruct Q4_K_M with warm model pages on a
Debian laptop with an Intel Core i7-1255U, about 15 GiB of usable RAM, and Intel
integrated graphics. The CPU comparison pinned both engines to the same two
performance cores.

| Workload | Canopy Lite | llama.cpp |
| --- | ---: | ---: |
| Prefill, 512 input tokens | 85.67 tok/s | 65.10 tok/s |
| Decode, 128 matched input tokens | 22.89 tok/s | 26.45 tok/s |

Rates are medians across five prefill runs and three paired decode runs. The
decode comparison replays the same token IDs because greedy outputs diverged.
These figures cover the tested model and configuration. The baseline also
records cold starts, inter-token latency, memory, and Vulkan output differences.
[Hardware profile](docs/research/hardware-profile.md),
[benchmark results](docs/research/experiments/EXP-002/results.md)

The CPU follow-up profiled quantised matrix kernels and measured how weight
reuse affects decode. Qwen4-35B-A3B is a longer-term research target for
running sparse mixture-of-experts models whose weights exceed physical memory.
[CPU profiling results](docs/research/experiments/EXP-003/results.md),
[findings discussion](https://github.com/openfolie/canopy-lite/discussions/1)

## Contributing

Contributions are welcome through
[pull requests](https://github.com/openfolie/canopy-lite/pulls). For
compatibility fixes or performance results, include your hardware, OS, model
and quantisation, backend, and the command you ran. For performance reports,
include repeated measurements and indicate whether the model was already warm
in the file cache.

To check model loading against the bundled GGUF header fixtures:

```sh
cargo test --locked --release -p kinetic-models --test headers
```

See [Contributing](CONTRIBUTING.md) and [Building from source](docs/src/building.md).

## License

Canopy Lite is licensed under the [Apache License 2.0](LICENSE).
[NOTICE](NOTICE) credits OpenFolie for the fork, Velocity for Kinetic, and
the authors of the included third-party material.
