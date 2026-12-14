# Canopy Lite

**Local LLM inference for laptops.** By [OpenFolie](https://openfolie.org).

Canopy Lite is a Rust inference engine for running GGUF language models on
machines with limited RAM, mixed CPU cores, and integrated graphics. It focuses
on inference speed and model compatibility on everyday hardware and builds on
[Kinetic by Velocity](https://github.com/Veloresearch/kinetic).

## Quick start

Install Git, Rust through [rustup](https://rustup.rs/), and a C toolchain.
The workspace selects its Rust version from
[rust-toolchain.toml](rust-toolchain.toml). Run these examples from the
repository root in the same interactive shell. The `cy` alias points to
the executable built by the workspace.

```sh
git clone https://github.com/openfolie/canopy-lite.git
cd canopy-lite
cargo build --locked --release -p kinetic-cli --no-default-features
alias cy='./target/release/kinetic'
```

Start with a supported GGUF you already have, or download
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

For a compatible Vulkan driver and model, build with the Vulkan feature and
select it explicitly.

```sh
cargo build --locked --release -p kinetic-cli --no-default-features --features vulkan
cy chat "$MODEL" --device vulkan -c 2048
```

To use a local client that speaks the OpenAI API, start the server and set the
client's base URL to `http://127.0.0.1:8080/v1`.

```sh
cy serve "$MODEL" --device cpu --host 127.0.0.1 -c 2048 --parallel 1
```

See the [command reference](docs/src/cli.md),
[device options](docs/src/devices.md), and [server API](docs/src/server.md) for
details.

## Compatibility and project status

Canopy Lite is in early development. The starting point includes quantised CPU
inference, Vulkan and CUDA backends, and a local server. Supported GGUF families
include Qwen2.5, Qwen3, Qwen3.5, Gemma 3, and Llama-family models. Support depends
on the architecture, tensor formats, and backend. Use `cy info` to
identify a file before loading it. [Models and formats](docs/src/models.md)

The first development baseline uses a Debian laptop with an Intel Core
i7-1255U, roughly 15 GiB of usable memory, and Intel integrated graphics. We
start with models that fit in RAM and measure prompt processing, token
generation, memory usage, and output correctness separately. This gives us a
reference for tuning hybrid CPUs and deciding when the integrated GPU helps.

Longer term, we want sparse mixture-of-experts models to run efficiently when
their weights exceed physical memory. Qwen4-35B-A3B is a research target. Work
in this area will measure which experts are used together, how much data is
read from storage, and when keeping weights in memory pays off.

## Contributing

Contributions are welcome through
[pull requests](https://github.com/openfolie/canopy-lite/pulls). For
compatibility fixes or performance results, include your hardware, OS, model
and quantisation, backend, and the command you ran. For performance reports,
include repeated measurements and indicate whether the model was already warm
in the file cache.

See [Contributing](CONTRIBUTING.md) and [Building from source](docs/src/building.md).

## License

Canopy Lite is licensed under the [Apache License 2.0](LICENSE).
[NOTICE](NOTICE) credits OpenFolie for the fork, Velocity for Kinetic, and
the authors of the included third-party material.
