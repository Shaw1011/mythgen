//! A deterministic agent-based model of belief transmission, consolidation,
//! and fragmentation in a fixed social network.
//!
//! The engine combines synchronous bounded-confidence updates with mutation,
//! charismatic influence, and localized attribution shocks. It does not use an
//! LLM and does not claim to predict real-world religions or human behavior.
//!
//! ```
//! use mythgen::{SimParams, Simulation};
//!
//! let mut simulation = Simulation::new(SimParams::default())?;
//! for _ in 0..10 {
//!     simulation.step();
//! }
//! let metrics = simulation.population_metrics();
//! assert!(metrics.cluster_count >= 1);
//! # Ok::<(), mythgen::ValidationError>(())
//! ```

use rand::seq::index;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt;

/// Number of belief values held by each agent.
///
/// Dimension 0 is supernatural/agentive attribution. The remaining dimensions
/// are unlabeled abstract stances. Every dimension is bounded to `[-1, 1]`.
pub const BELIEF_DIMS: usize = 3;

/// Influence assigned to charismatic agents; every other agent has influence 1.
pub const CHARISMA_MULTIPLIER: f32 = 3.0;

/// An agent's current belief and its fixed social influence.
#[derive(Clone, Debug, PartialEq)]
pub struct Agent {
    pub belief: [f32; BELIEF_DIMS],
    pub influence: f32,
}

/// Configuration for a simulation.
///
/// Use [`SimParams::validate`] or construct a [`Simulation`] to reject invalid
/// values. `seed` controls initialization and every later stochastic event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimParams {
    /// Number of agents. Must be at least 3.
    pub n_agents: usize,
    /// Even ring-lattice degree in `[2, n_agents)`.
    pub k_neighbors: usize,
    /// Probability of attempting one long-range shortcut per node.
    pub shortcut_prob: f64,
    /// Maximum Euclidean belief distance for social influence and clustering.
    pub confidence_threshold: f32,
    /// Movement toward the qualifying-neighbor average, in `[0, 1]`.
    pub pull_strength: f32,
    /// Uniform per-dimension drift amplitude drawn from `[-rate, rate)`.
    pub mutation_rate: f32,
    /// Probability of one localized attribution shock per step.
    pub shock_prob: f64,
    /// Non-negative amount added to attribution dimension 0 during a shock.
    pub shock_strength: f32,
    /// Fraction of distinct agents assigned charismatic influence, in `[0, 1]`.
    pub charisma_frac: f32,
    /// Seed for the simulation's ChaCha8 random number generator.
    pub seed: u64,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            n_agents: 200,
            k_neighbors: 10,
            shortcut_prob: 0.08,
            confidence_threshold: 0.9,
            pull_strength: 0.2,
            mutation_rate: 0.015,
            shock_prob: 0.03,
            shock_strength: 0.5,
            charisma_frac: 0.05,
            seed: 42,
        }
    }
}

impl SimParams {
    /// Check every invariant required by the engine.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.n_agents < 3 {
            return Err(ValidationError::new("n_agents", "must be at least 3"));
        }
        if self.k_neighbors < 2 {
            return Err(ValidationError::new("k_neighbors", "must be at least 2"));
        }
        if !self.k_neighbors.is_multiple_of(2) {
            return Err(ValidationError::new("k_neighbors", "must be even"));
        }
        if self.k_neighbors >= self.n_agents {
            return Err(ValidationError::new(
                "k_neighbors",
                "must be smaller than n_agents",
            ));
        }
        validate_unit_interval("shortcut_prob", self.shortcut_prob)?;
        if !self.confidence_threshold.is_finite() || self.confidence_threshold < 0.0 {
            return Err(ValidationError::new(
                "confidence_threshold",
                "must be finite and non-negative",
            ));
        }
        if !self.pull_strength.is_finite() || !(0.0..=1.0).contains(&self.pull_strength) {
            return Err(ValidationError::new(
                "pull_strength",
                "must be finite and between 0.0 and 1.0",
            ));
        }
        if !self.mutation_rate.is_finite() || self.mutation_rate < 0.0 {
            return Err(ValidationError::new(
                "mutation_rate",
                "must be finite and non-negative",
            ));
        }
        validate_unit_interval("shock_prob", self.shock_prob)?;
        if !self.shock_strength.is_finite() || self.shock_strength < 0.0 {
            return Err(ValidationError::new(
                "shock_strength",
                "must be finite and non-negative",
            ));
        }
        if !self.charisma_frac.is_finite() || !(0.0..=1.0).contains(&self.charisma_frac) {
            return Err(ValidationError::new(
                "charisma_frac",
                "must be finite and between 0.0 and 1.0",
            ));
        }
        Ok(())
    }
}

fn validate_unit_interval(field: &'static str, value: f64) -> Result<(), ValidationError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ValidationError::new(
            field,
            "must be finite and between 0.0 and 1.0",
        ))
    }
}

/// A rejected simulation or experiment parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationError {
    field: &'static str,
    reason: &'static str,
}

impl ValidationError {
    fn new(field: &'static str, reason: &'static str) -> Self {
        Self { field, reason }
    }

    /// Name of the rejected parameter.
    pub fn field(&self) -> &'static str {
        self.field
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid {}: {}", self.field, self.reason)
    }
}

impl Error for ValidationError {}

/// Exhaustive measurements with order-independent cluster results.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PopulationMetrics {
    /// Number of complete-linkage belief clusters.
    pub cluster_count: usize,
    /// Fraction of agents in the largest belief cluster.
    pub largest_cluster_share: f64,
    /// Mean Euclidean distance over all unordered, distinct agent pairs.
    pub mean_pairwise_distance: f64,
}

/// A population measurement at a particular simulation step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricSnapshot {
    pub step: u64,
    /// Cumulative number of attribution shock events.
    pub shock_count: u64,
    #[serde(flatten)]
    pub metrics: PopulationMetrics,
}

/// Final measurements from one seeded experiment run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub seed: u64,
    pub step_count: u64,
    pub shock_count: u64,
    #[serde(flatten)]
    pub metrics: PopulationMetrics,
}

/// Mean, sample standard deviation, minimum, and maximum across runs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aggregate {
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
}

impl Aggregate {
    fn from_values(values: impl IntoIterator<Item = f64>) -> Self {
        let values: Vec<f64> = values.into_iter().collect();
        let count = values.len();
        debug_assert!(count > 0);

        let mean = values.iter().sum::<f64>() / count as f64;
        let std_dev = if count > 1 {
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / (count - 1) as f64;
            variance.sqrt()
        } else {
            0.0
        };
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        Self {
            mean,
            std_dev,
            min,
            max,
        }
    }
}

/// Aggregated final measurements across all runs in an experiment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExperimentSummary {
    pub cluster_count: Aggregate,
    pub largest_cluster_share: Aggregate,
    pub mean_pairwise_distance: Aggregate,
    pub shock_count: Aggregate,
}

/// A reproducible multi-seed experiment and its final-run summaries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExperimentReport {
    /// Base parameters. Run `i` uses `params.seed + i`, wrapping at `u64::MAX`.
    pub params: SimParams,
    pub steps: u64,
    pub runs: Vec<RunSummary>,
    pub summary: ExperimentSummary,
}

/// The complete simulation state. Fields are private so validated network and
/// parameter invariants cannot be accidentally broken by callers.
#[derive(Clone)]
pub struct Simulation {
    agents: Vec<Agent>,
    adjacency: Vec<Vec<usize>>,
    params: SimParams,
    step_count: u64,
    shock_count: u64,
    rng: ChaCha8Rng,
}

impl Simulation {
    /// Construct a simulation or return the first invalid parameter.
    pub fn new(params: SimParams) -> Result<Self, ValidationError> {
        params.validate()?;

        let mut rng = ChaCha8Rng::seed_from_u64(params.seed);
        let n = params.n_agents;
        let adjacency = build_small_world(n, params.k_neighbors, params.shortcut_prob, &mut rng);

        let mut agents: Vec<Agent> = (0..n)
            .map(|_| Agent {
                belief: std::array::from_fn(|_| rng.gen_range(-1.0..1.0)),
                influence: 1.0,
            })
            .collect();

        let charisma_count = ((n as f64) * f64::from(params.charisma_frac)).round() as usize;
        for agent_index in index::sample(&mut rng, n, charisma_count).iter() {
            agents[agent_index].influence = CHARISMA_MULTIPLIER;
        }

        Ok(Self {
            agents,
            adjacency,
            params,
            step_count: 0,
            shock_count: 0,
            rng,
        })
    }

    pub fn agents(&self) -> &[Agent] {
        &self.agents
    }

    /// Symmetric adjacency lists containing no self-loops or duplicate edges.
    pub fn adjacency(&self) -> &[Vec<usize>] {
        &self.adjacency
    }

    pub fn params(&self) -> &SimParams {
        &self.params
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    pub fn shock_count(&self) -> u64 {
        self.shock_count
    }

    /// Advance one synchronous step.
    ///
    /// Every agent reads beliefs from the same previous state. Qualifying
    /// neighbors are averaged using their fixed influence, then mutation is
    /// applied. At most one localized attribution shock follows per step.
    pub fn step(&mut self) {
        let mut new_beliefs = vec![[0.0; BELIEF_DIMS]; self.agents.len()];

        for (agent_index, agent) in self.agents.iter().enumerate() {
            let mut weighted_sum = [0.0; BELIEF_DIMS];
            let mut weight_sum = 0.0;

            for &neighbor_index in &self.adjacency[agent_index] {
                let neighbor = &self.agents[neighbor_index];
                if belief_distance(&agent.belief, &neighbor.belief)
                    <= self.params.confidence_threshold
                {
                    for dimension in 0..BELIEF_DIMS {
                        weighted_sum[dimension] += neighbor.belief[dimension] * neighbor.influence;
                    }
                    weight_sum += neighbor.influence;
                }
            }

            let mut updated = agent.belief;
            if weight_sum > 0.0 {
                for dimension in 0..BELIEF_DIMS {
                    let neighbor_average = weighted_sum[dimension] / weight_sum;
                    updated[dimension] +=
                        self.params.pull_strength * (neighbor_average - agent.belief[dimension]);
                }
            }

            for value in &mut updated {
                *value += self.rng.gen_range(-1.0..1.0) * self.params.mutation_rate;
                *value = value.clamp(-1.0, 1.0);
            }
            new_beliefs[agent_index] = updated;
        }

        if self.rng.gen_bool(self.params.shock_prob) {
            let epicenter = self.rng.gen_range(0..self.agents.len());
            new_beliefs[epicenter][0] =
                (new_beliefs[epicenter][0] + self.params.shock_strength).clamp(-1.0, 1.0);
            for &neighbor in &self.adjacency[epicenter] {
                new_beliefs[neighbor][0] =
                    (new_beliefs[neighbor][0] + self.params.shock_strength).clamp(-1.0, 1.0);
            }
            self.shock_count += 1;
        }

        for (agent, belief) in self.agents.iter_mut().zip(new_beliefs) {
            agent.belief = belief;
        }
        self.step_count += 1;
    }

    /// Measure complete-linkage belief clusters and all distinct agent pairs.
    ///
    /// Every agent starts in a singleton cluster. The closest pair of clusters
    /// is merged only when their maximum cross-cluster belief distance is at
    /// most `confidence_threshold`. Consequently, every final cluster has a
    /// diameter no greater than that threshold; distant agents cannot be
    /// chained into one cluster through intermediates.
    ///
    /// Canonical belief ordering makes the algorithm and floating-point sum
    /// order-independent. The operation takes `O(n³)` time and `O(n²)` memory,
    /// and does not consume random numbers or mutate the run.
    pub fn population_metrics(&self) -> PopulationMetrics {
        let n = self.agents.len();
        if n == 0 {
            return PopulationMetrics {
                cluster_count: 0,
                largest_cluster_share: 0.0,
                mean_pairwise_distance: 0.0,
            };
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&left, &right| {
            for dimension in 0..BELIEF_DIMS {
                let ordering = self.agents[left].belief[dimension]
                    .total_cmp(&self.agents[right].belief[dimension]);
                if ordering != std::cmp::Ordering::Equal {
                    return ordering;
                }
            }
            left.cmp(&right)
        });

        let mut linkage = vec![0.0f32; n * n];
        let mut total_distance = 0.0;
        let mut pair_count = 0usize;
        for first in 0..n {
            for second in (first + 1)..n {
                let distance = belief_distance(
                    &self.agents[order[first]].belief,
                    &self.agents[order[second]].belief,
                );
                linkage[first * n + second] = distance;
                linkage[second * n + first] = distance;
                total_distance += f64::from(distance);
                pair_count += 1;
            }
        }

        let mut active = vec![true; n];
        let mut sizes = vec![1usize; n];
        loop {
            let mut best_pair = None;
            for first in 0..n {
                if !active[first] {
                    continue;
                }
                for second in (first + 1)..n {
                    if !active[second] {
                        continue;
                    }
                    let distance = linkage[first * n + second];
                    let is_closer = match best_pair {
                        Some((best_distance, _, _)) => distance < best_distance,
                        None => true,
                    };
                    if distance <= self.params.confidence_threshold && is_closer {
                        best_pair = Some((distance, first, second));
                    }
                }
            }

            let Some((_, first, second)) = best_pair else {
                break;
            };
            for other in 0..n {
                if active[other] && other != first && other != second {
                    let distance = linkage[first * n + other].max(linkage[second * n + other]);
                    linkage[first * n + other] = distance;
                    linkage[other * n + first] = distance;
                }
            }
            active[second] = false;
            sizes[first] += sizes[second];
        }

        let cluster_count = active.iter().filter(|&&is_active| is_active).count();
        let largest_size = (0..n)
            .filter(|&index| active[index])
            .map(|index| sizes[index])
            .max()
            .unwrap_or(0);

        PopulationMetrics {
            cluster_count,
            largest_cluster_share: largest_size as f64 / n as f64,
            mean_pairwise_distance: if pair_count == 0 {
                0.0
            } else {
                total_distance / pair_count as f64
            },
        }
    }

    /// Capture the current step, cumulative shocks, and population metrics.
    pub fn snapshot(&self) -> MetricSnapshot {
        MetricSnapshot {
            step: self.step_count,
            shock_count: self.shock_count,
            metrics: self.population_metrics(),
        }
    }
}

/// Execute independent runs with consecutive seeds and aggregate their final
/// measurements. The base `params.seed` is the first run's seed.
///
/// A zero-step experiment is valid and measures initialized populations.
pub fn run_experiment(
    params: SimParams,
    steps: u64,
    runs: usize,
) -> Result<ExperimentReport, ValidationError> {
    params.validate()?;
    if runs == 0 {
        return Err(ValidationError::new("runs", "must be at least 1"));
    }

    let mut run_summaries = Vec::with_capacity(runs);
    for run_index in 0..runs {
        let seed = params.seed.wrapping_add(run_index as u64);
        let mut simulation = Simulation::new(SimParams {
            seed,
            ..params.clone()
        })?;
        for _ in 0..steps {
            simulation.step();
        }
        let snapshot = simulation.snapshot();
        run_summaries.push(RunSummary {
            seed,
            step_count: snapshot.step,
            shock_count: snapshot.shock_count,
            metrics: snapshot.metrics,
        });
    }

    let summary = ExperimentSummary {
        cluster_count: Aggregate::from_values(
            run_summaries
                .iter()
                .map(|run| run.metrics.cluster_count as f64),
        ),
        largest_cluster_share: Aggregate::from_values(
            run_summaries
                .iter()
                .map(|run| run.metrics.largest_cluster_share),
        ),
        mean_pairwise_distance: Aggregate::from_values(
            run_summaries
                .iter()
                .map(|run| run.metrics.mean_pairwise_distance),
        ),
        shock_count: Aggregate::from_values(run_summaries.iter().map(|run| run.shock_count as f64)),
    };

    Ok(ExperimentReport {
        params,
        steps,
        runs: run_summaries,
        summary,
    })
}

fn belief_distance(a: &[f32; BELIEF_DIMS], b: &[f32; BELIEF_DIMS]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// Build a connected ring lattice, then attempt one additive shortcut per node.
fn build_small_world(
    n: usize,
    k: usize,
    shortcut_prob: f64,
    rng: &mut ChaCha8Rng,
) -> Vec<Vec<usize>> {
    let mut adjacency = vec![Vec::new(); n];
    let half_k = k / 2;

    for node in 0..n {
        for offset in 1..=half_k {
            let neighbor = (node + offset) % n;
            adjacency[node].push(neighbor);
            adjacency[neighbor].push(node);
        }
    }

    for node in 0..n {
        if rng.gen_bool(shortcut_prob) {
            let target = rng.gen_range(0..n);
            if target != node && !adjacency[node].contains(&target) {
                adjacency[node].push(target);
                adjacency[target].push(node);
            }
        }
    }

    for neighbors in &mut adjacency {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    adjacency
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet_params() -> SimParams {
        SimParams {
            n_agents: 6,
            k_neighbors: 2,
            pull_strength: 0.0,
            mutation_rate: 0.0,
            shock_prob: 0.0,
            charisma_frac: 0.0,
            ..SimParams::default()
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn default_params_are_valid() {
        SimParams::default().validate().unwrap();
    }

    #[test]
    fn invalid_params_are_rejected() {
        let invalid = vec![
            SimParams {
                n_agents: 2,
                ..SimParams::default()
            },
            SimParams {
                n_agents: 6,
                k_neighbors: 0,
                ..SimParams::default()
            },
            SimParams {
                n_agents: 6,
                k_neighbors: 3,
                ..SimParams::default()
            },
            SimParams {
                n_agents: 6,
                k_neighbors: 6,
                ..SimParams::default()
            },
            SimParams {
                shortcut_prob: f64::NAN,
                ..SimParams::default()
            },
            SimParams {
                confidence_threshold: -0.1,
                ..SimParams::default()
            },
            SimParams {
                pull_strength: 1.1,
                ..SimParams::default()
            },
            SimParams {
                mutation_rate: f32::INFINITY,
                ..SimParams::default()
            },
            SimParams {
                shock_prob: 1.1,
                ..SimParams::default()
            },
            SimParams {
                shock_strength: -0.1,
                ..SimParams::default()
            },
            SimParams {
                charisma_frac: f32::NAN,
                ..SimParams::default()
            },
        ];

        for params in invalid {
            assert!(Simulation::new(params).is_err());
        }
    }

    #[test]
    fn network_is_symmetric_without_self_loops_or_duplicates() {
        let simulation = Simulation::new(SimParams {
            n_agents: 100,
            k_neighbors: 6,
            ..SimParams::default()
        })
        .unwrap();
        let adjacency = simulation.adjacency();

        for (node, neighbors) in adjacency.iter().enumerate() {
            assert!(!neighbors.contains(&node));
            assert!(neighbors.windows(2).all(|pair| pair[0] < pair[1]));
            for &neighbor in neighbors {
                assert!(adjacency[neighbor].contains(&node));
            }
        }
    }

    #[test]
    fn ring_without_shortcuts_has_exact_degree() {
        let simulation = Simulation::new(SimParams {
            n_agents: 20,
            k_neighbors: 4,
            shortcut_prob: 0.0,
            ..SimParams::default()
        })
        .unwrap();
        assert!(simulation
            .adjacency()
            .iter()
            .all(|neighbors| neighbors.len() == 4));
    }

    #[test]
    fn charisma_is_assigned_to_distinct_agents() {
        let simulation = Simulation::new(SimParams {
            n_agents: 50,
            k_neighbors: 6,
            charisma_frac: 0.1,
            ..SimParams::default()
        })
        .unwrap();
        let count = simulation
            .agents()
            .iter()
            .filter(|agent| agent.influence == CHARISMA_MULTIPLIER)
            .count();
        assert_eq!(count, 5);
    }

    #[test]
    fn identical_seeds_reproduce_entire_trajectories() {
        let params = SimParams {
            n_agents: 30,
            k_neighbors: 4,
            ..SimParams::default()
        };
        let mut first = Simulation::new(params.clone()).unwrap();
        let mut second = Simulation::new(params).unwrap();
        assert_eq!(first.adjacency(), second.adjacency());
        assert_eq!(first.agents(), second.agents());

        for _ in 0..20 {
            first.step();
            second.step();
        }
        assert_eq!(first.agents(), second.agents());
        assert_eq!(first.shock_count(), second.shock_count());
    }

    #[test]
    fn measurements_do_not_change_trajectory() {
        let params = SimParams {
            n_agents: 30,
            k_neighbors: 4,
            ..SimParams::default()
        };
        let mut observed = Simulation::new(params.clone()).unwrap();
        let mut control = Simulation::new(params).unwrap();

        for step in 0..20 {
            observed.step();
            control.step();
            if step % 2 == 0 {
                observed.population_metrics();
                observed.snapshot();
            }
        }
        assert_eq!(observed.agents(), control.agents());
        assert_eq!(observed.shock_count(), control.shock_count());
    }

    #[test]
    fn disabled_mechanisms_preserve_beliefs() {
        let mut simulation = Simulation::new(quiet_params()).unwrap();
        let initial = simulation.agents().to_vec();
        for _ in 0..10 {
            simulation.step();
        }
        assert_eq!(simulation.agents(), initial);
    }

    #[test]
    fn bounded_confidence_excludes_distant_neighbors() {
        let mut simulation = Simulation::new(SimParams {
            n_agents: 3,
            k_neighbors: 2,
            pull_strength: 1.0,
            mutation_rate: 0.0,
            shock_prob: 0.0,
            charisma_frac: 0.0,
            confidence_threshold: 0.1,
            ..SimParams::default()
        })
        .unwrap();
        simulation.agents[0].belief = [0.0, 0.0, 0.0];
        simulation.agents[1].belief = [0.05, 0.0, 0.0];
        simulation.agents[2].belief = [1.0, 1.0, 1.0];

        simulation.step();
        assert_eq!(simulation.agents[0].belief, [0.05, 0.0, 0.0]);
        assert_eq!(simulation.agents[1].belief, [0.0, 0.0, 0.0]);
        assert_eq!(simulation.agents[2].belief, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn shock_targets_only_attribution_and_one_neighborhood() {
        let mut simulation = Simulation::new(SimParams {
            shock_prob: 1.0,
            shock_strength: 0.25,
            ..quiet_params()
        })
        .unwrap();
        for agent in &mut simulation.agents {
            agent.belief = [0.0; BELIEF_DIMS];
        }

        simulation.step();
        assert_eq!(simulation.shock_count(), 1);
        assert!(simulation
            .agents
            .iter()
            .any(|agent| agent.belief[0] == 0.25));
        assert!(simulation
            .agents
            .iter()
            .all(|agent| agent.belief[1..] == [0.0, 0.0]));

        let shocked: Vec<bool> = simulation
            .agents
            .iter()
            .map(|agent| agent.belief[0] == 0.25)
            .collect();
        let matches_one_neighborhood = (0..simulation.agents.len()).any(|epicenter| {
            (0..simulation.agents.len()).all(|node| {
                let expected = node == epicenter || simulation.adjacency[epicenter].contains(&node);
                shocked[node] == expected
            })
        });
        assert!(matches_one_neighborhood);
    }

    #[test]
    fn metrics_match_a_known_population() {
        let mut simulation = Simulation::new(SimParams {
            n_agents: 4,
            k_neighbors: 2,
            confidence_threshold: 0.1,
            ..quiet_params()
        })
        .unwrap();
        for (index, agent) in simulation.agents.iter_mut().enumerate() {
            agent.belief = [if index < 2 { 0.0 } else { 1.0 }, 0.0, 0.0];
        }

        let metrics = simulation.population_metrics();
        assert_eq!(metrics.cluster_count, 2);
        assert_close(metrics.largest_cluster_share, 0.5);
        assert_close(metrics.mean_pairwise_distance, 2.0 / 3.0);
    }

    #[test]
    fn complete_linkage_does_not_chain_distant_agents() {
        let mut simulation = Simulation::new(SimParams {
            n_agents: 3,
            k_neighbors: 2,
            confidence_threshold: 0.1,
            ..quiet_params()
        })
        .unwrap();
        simulation.agents[0].belief = [0.0, 0.0, 0.0];
        simulation.agents[1].belief = [0.06, 0.0, 0.0];
        simulation.agents[2].belief = [0.12, 0.0, 0.0];

        let metrics = simulation.population_metrics();
        assert_eq!(metrics.cluster_count, 2);
        assert_close(metrics.largest_cluster_share, 2.0 / 3.0);
    }

    #[test]
    fn metrics_are_independent_of_agent_order() {
        let mut simulation = Simulation::new(quiet_params()).unwrap();
        simulation.agents[0].belief = [0.0, 0.0, 0.0];
        simulation.agents[1].belief = [0.05, 0.0, 0.0];
        simulation.agents[2].belief = [0.9, 0.0, 0.0];
        simulation.agents[3].belief = [1.0, 0.0, 0.0];
        simulation.agents[4].belief = [-0.9, 0.0, 0.0];
        simulation.agents[5].belief = [-1.0, 0.0, 0.0];
        simulation.params.confidence_threshold = 0.2;

        let before = simulation.population_metrics();
        simulation.agents.reverse();
        let after = simulation.population_metrics();
        assert_eq!(before, after);
    }

    #[test]
    fn tied_merges_are_stable_across_permutations() {
        let params = SimParams {
            n_agents: 5,
            k_neighbors: 2,
            confidence_threshold: 1.0,
            ..quiet_params()
        };
        let beliefs = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        let permutations = [
            [0, 1, 2, 3, 4],
            [4, 3, 2, 1, 0],
            [2, 0, 4, 1, 3],
            [1, 3, 0, 4, 2],
        ];

        let mut expected = None;
        for permutation in permutations {
            let mut simulation = Simulation::new(params.clone()).unwrap();
            for (agent, index) in simulation.agents.iter_mut().zip(permutation) {
                agent.belief = beliefs[index];
            }
            let metrics = simulation.population_metrics();
            if let Some(expected) = expected {
                assert_eq!(expected, metrics);
            } else {
                expected = Some(metrics);
            }
        }
    }

    #[test]
    fn aggregate_uses_sample_standard_deviation() {
        let aggregate = Aggregate::from_values([1.0, 2.0, 3.0]);
        assert_close(aggregate.mean, 2.0);
        assert_close(aggregate.std_dev, 1.0);
        assert_close(aggregate.min, 1.0);
        assert_close(aggregate.max, 3.0);
    }

    #[test]
    fn experiments_are_reproducible() {
        let params = SimParams {
            n_agents: 12,
            k_neighbors: 2,
            seed: 100,
            ..SimParams::default()
        };
        let first = run_experiment(params.clone(), 5, 4).unwrap();
        let second = run_experiment(params, 5, 4).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first.runs.iter().map(|run| run.seed).collect::<Vec<_>>(),
            vec![100, 101, 102, 103]
        );
        assert!(run_experiment(SimParams::default(), 1, 0).is_err());
    }
}
