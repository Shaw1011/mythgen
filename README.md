<div align="center">
  <img src="https://raw.githubusercontent.com/Shaw1011/mythgen/main/assets/mythgen.svg" alt="mythgen — deterministic agent-based belief dynamics" width="100%">

  <p><strong>Deterministic agent-based belief-dynamics experiments in Rust.</strong></p>
  <p>From local interactions to collective beliefs—without an LLM making the decisions.</p>

  <p>
    <a href="https://github.com/Shaw1011/mythgen/actions/workflows/ci.yml"><img src="https://github.com/Shaw1011/mythgen/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
    <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-stable-f97316?logo=rust&logoColor=white" alt="Rust stable"></a>
    <a href="https://github.com/Shaw1011/mythgen/releases"><img src="https://img.shields.io/badge/version-0.1.0-2dd4bf" alt="Version 0.1.0"></a>
    <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20%2B%20Apache--2.0-a78bfa" alt="MIT or Apache-2.0 license"></a>
  </p>

  <p>
    <a href="#quickstart">Quickstart</a> ·
    <a href="#command-line-workflows">CLI</a> ·
    <a href="#library-usage">Library</a> ·
    <a href="#model-definition">Model</a> ·
    <a href="#scope-and-limitations">Limitations</a>
  </p>
</div>

---

**mythgen** is a small simulation engine and command-line tool for studying how
numerical beliefs spread, consolidate, and fragment across a fixed social
network. Every result comes from explicit computational rules and a seeded RNG.

| Use it for | Do not use it for |
|---|---|
| Controlled agent-based experiments | Predicting real-world religions or human behavior |
| Teaching opinion dynamics and emergence | Treating abstract vectors as semantic myth text |
| Reproducible Rust simulations | Claiming validated cognitive or sociological models |
| Numerical inputs to fictional worldbuilding | Large-scale populations without benchmarking first |

## Why mythgen?

| | |
|---|---|
| **Deterministic by design** | One ChaCha8 stream controls initialization and dynamics. Measurements never consume randomness. |
| **Interpretable measurements** | Complete-linkage clusters have bounded diameters; pairwise distance uses every distinct agent pair. |
| **Real experiment workflows** | Single-run time series, multi-seed aggregates, JSON/CSV export, and overwrite protection. |
| **A small, auditable core** | Two source files, explicit model rules, no LLM calls, no hidden services, no speculative modules. |
| **Engineering checks included** | 24 passing checks, strict Clippy, documentation tests, and Ubuntu/Windows CI. |
| **Reusable as a library** | Validated configuration, immutable state access, cloneable simulations, and a multi-seed API. |

This release intentionally contains **no LLM integration, narrative generator,
WebAssembly package, or browser dashboard**.

## Quickstart

Install a current stable Rust toolchain, including Cargo. Then:

```bash
git clone https://github.com/Shaw1011/mythgen.git
cd mythgen
cargo test
cargo run --release -- run
```

The default run uses **200 agents**, **seed 42**, and **800 synchronous steps**,
reporting every 25 steps. Initial and final states are always included.

<div align="center">
  <img src="https://raw.githubusercontent.com/Shaw1011/mythgen/main/assets/default-run.svg" alt="Verified default simulation: clusters fall from 27 to 7, largest cluster share rises from 7 to 93 percent, and mean pairwise distance falls from 1.314 to 0.330" width="100%">
  <p><em>Verified release output—not an illustration fabricated for the README.</em></p>
</div>

| Initial state | Final state | Aggregate distance |
|---|---|---|
| **27 clusters** · largest holds **7%** | **7 clusters** · largest holds **93%** | **1.314 → 0.330** |

This is one reproducible run, not statistical evidence by itself. Use multiple
seeds and sensitivity analysis before drawing research conclusions.

## Command-line workflows

### Run one trajectory

```bash
cargo run --release -- run \
  --agents 500 \
  --neighbors 10 \
  --confidence 0.65 \
  --steps 1000 \
  --report-every 50 \
  --seed 7 \
  --output run.json
```

- **JSON:** complete parameters and every reported snapshot.
- **CSV:** one self-contained row per snapshot, including all model parameters.
- **Console:** step, cumulative shocks, cluster count, largest share, and exact
  mean pairwise distance.

### Run a multi-seed experiment

```bash
cargo run --release -- experiment \
  --runs 32 \
  --base-seed 1000 \
  --steps 800 \
  --output experiment.csv
```

Run `i` uses `base_seed + i`, wrapping at `u64::MAX`. JSON contains base
parameters, every final run summary, and aggregate statistics. CSV contains one
self-contained row per run.

The verified default 16-run experiment produced:

| Metric | Mean | Sample std. dev. | Min | Max |
|---|---:|---:|---:|---:|
| Clusters | 6.750000 | 1.483240 | 4.000000 | 9.000000 |
| Largest cluster share | 0.931563 | 0.023574 | 0.880000 | 0.970000 |
| Mean pairwise distance | 0.276327 | 0.065055 | 0.164574 | 0.429989 |
| Shock count | 26.062500 | 5.755794 | 14.000000 | 35.000000 |

Explore every model option:

```bash
cargo run -- run --help
cargo run -- experiment --help
```

Output paths must end in `.json` or `.csv`. Existing files are protected by
default; `--force` explicitly allows replacement.

## Library usage

```rust
use mythgen::{run_experiment, SimParams, Simulation};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut simulation = Simulation::new(SimParams::default())?;
    for _ in 0..800 {
        simulation.step();
    }

    let metrics = simulation.population_metrics();
    println!("{metrics:?}");

    let experiment = run_experiment(SimParams::default(), 800, 16)?;
    println!("{} runs", experiment.runs.len());
    Ok(())
}
```

`Simulation` exposes immutable access to agents, adjacency, parameters, step
count, and shock count. Invalid configurations return `ValidationError` rather
than panicking later. Clone a simulation to branch a trajectory.

## Model definition

### Agents and beliefs

Each agent holds a three-dimensional vector \(b_i\), with every component
bounded to \([-1,1]\). Dimension 0 represents supernatural/agentive
attribution; dimensions 1 and 2 are unlabeled abstract stances. Initial beliefs
are sampled independently and uniformly from \([-1,1)\) in every dimension.

These values are mathematical state variables, not generated stories or claims
about actual religious doctrines.

### Social network

The initial network is a symmetric ring lattice with degree `k_neighbors`.
Each node then attempts to add one random long-range shortcut with probability
`shortcut_prob`. Self-loops and duplicate edges are removed. The underlying
ring keeps the network connected.

This is a **Watts–Strogatz-inspired additive network**, not the canonical
Watts–Strogatz rewiring algorithm.

### Bounded-confidence update

At each synchronous step, agent \(i\) considers network neighbor \(j\) only
when:

\[
\lVert b_i-b_j\rVert_2 \leq \varepsilon
\]

Here, \(\varepsilon\) is `confidence_threshold`. Qualifying neighbors are
averaged using fixed influence weights. An agent with no qualifying neighbors
does not receive social pull.

The update is:

\[
b_i' = \operatorname{clamp}\left(
  b_i + \alpha(\bar b_i-b_i) + u_i
\right)
\]

- \(\alpha\) is `pull_strength`, in `[0,1]`.
- \(\bar b_i\) is the influence-weighted qualifying-neighbor average.
- Every component of \(u_i\) is drawn independently from
  `Uniform[-mutation_rate, mutation_rate)`.
- Clamping is applied component-wise to `[-1,1]`.

All agents read the same previous state, so update order cannot affect the
result.

### Charismatic influence

`round(n_agents * charisma_frac)` distinct agents are sampled without
replacement. Their influence weight is 3; every other agent has weight 1.
Influence affects social transmission only, not mutation or shocks.

### Localized attribution shocks

With probability `shock_prob`, one shock occurs per step after social updates
and mutation. A random epicenter and its immediate network neighbors receive
`shock_strength` in attribution dimension 0, followed by clamping.

This is a deliberately simple **HADD-inspired modeling rule**, not a validated
reconstruction of human cognition. `shock_count` records these events.

## Measurements

All measurements are deterministic and read-only. Calling them never consumes
simulation randomness or changes a trajectory.

### Complete-linkage belief clusters

Every agent starts in a singleton cluster. The algorithm repeatedly merges the
closest pair of clusters, but only when the **maximum** cross-cluster belief
distance is at most `confidence_threshold`.

- `cluster_count`: number of final clusters.
- `largest_cluster_share`: largest cluster size divided by population size.

Every reported cluster has diameter at most `confidence_threshold`: no two
members are farther apart than that distance. Distant agents therefore cannot
be chained into one cluster through intermediates. Canonical belief ordering
makes the result independent of agent storage order. The same threshold is used
for transmission and measurement by design.

Clustering takes \(O(n^3)\) time and \(O(n^2)\) memory per measurement.

### Exact pairwise distance

`mean_pairwise_distance` is the mean Euclidean distance over all \(n(n-1)/2\)
unordered pairs of distinct agents. It includes no self-pairs and no sampling
error. Canonical pair ordering makes its floating-point summation independent
of agent storage order.

## Reproducibility

The engine uses an explicitly selected ChaCha8 RNG. Initialization, network
construction, charismatic assignment, mutation, and shocks all use that one
seeded stream. Measurements use no random numbers.

For exact reproduction, retain the parameters, seed, crate version, and
`Cargo.lock`. RNG or floating-point behavior should not be assumed identical
across arbitrary dependency versions or future releases. Experiment runs are
independent and currently execute sequentially.

## Quality checks

The CI workflow runs these checks on Ubuntu and Windows:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo test --doc
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

The release has **24 passing checks**: 16 unit tests, 7 end-to-end CLI tests,
and 1 documentation test. Coverage includes parameter rejection, graph
invariants, exact charismatic assignment, seeded reproducibility, observation
independence, synchronous bounded-confidence behavior, shock locality, known
metric values, tied-merge stability, metric order independence, experiment
reproducibility, JSON/CSV exports, and CLI failures.

## Scope and limitations

- Belief vectors are abstract numerical states, not semantic myth text.
- The model is a simplification for controlled computational experiments, not
  an empirically calibrated model of any population.
- The attribution shock is HADD-inspired; its presence in the model is not
  evidence for or against a cognitive theory.
- Complete-linkage clusters depend on the chosen belief distance and threshold;
  they are well-defined measurements, not uniquely correct social groups.
- A qualitative consensus or fragmentation pattern is not statistical evidence
  by itself. Use multiple seeds, sensitivity analysis, and appropriate domain
  validation for research claims.
- Real-world religions are outside the model's scope.

## References and related work

- Watts, D. J., & Strogatz, S. H. (1998). *Collective dynamics of “small-world”
  networks*. Nature 393, 440–442. <https://doi.org/10.1038/30918>
- Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000). *Mixing beliefs
  among interacting agents*. Advances in Complex Systems 3, 87–98.
  <https://doi.org/10.1142/S0219525900000078>
- Hegselmann, R., & Krause, U. (2002). *Opinion dynamics and bounded
  confidence: models, analysis and simulation*. JASSS 5(3), 2.
  <https://jasss.soc.surrey.ac.uk/5/3/2.html>
- Dow, J. (2008). *Is Religion an Evolutionary Adaptation?* JASSS 11(2), 2.
  Related agent-based research; not a validation of this crate's shock rule.
  <https://jasss.org/11/2/2.html>
- Perez, J., Léger, C., Ovando-Tellez, M., et al. (2024). *Cultural evolution
  in populations of Large Language Models*. Related work on networked cultural
  transmission with generative agents. <https://arxiv.org/abs/2403.08882>
- Altera (2024). *Project Sid: Many-agent simulations toward AI civilization*.
  Includes controlled transmission of a fixed doctrine by designated agents, a
  different setup from mythgen's numerical belief dynamics.
  <https://arxiv.org/abs/2411.00114>

## License

Licensed under either of

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

at your option.

---

<div align="center">
  <strong>Built with Rust. No LLM required.</strong><br>
  <sub>Deterministic simulation · Exact measurements · Reproducible experiments</sub>
</div>
