use clap::{Args, Parser, Subcommand};
use mythgen::{
    run_experiment, Aggregate, MetricSnapshot, PopulationMetrics, SimParams, Simulation,
};
use serde::Serialize;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "mythgen",
    version,
    about = "Deterministic agent-based belief-dynamics experiments"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run one simulation and report its time series.
    Run(RunArgs),
    /// Run independent seeds and aggregate their final measurements.
    Experiment(ExperimentArgs),
}

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Seed for initialization and all stochastic events.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Number of synchronous updates. Zero reports only the initial state.
    #[arg(long, default_value_t = 800)]
    steps: u64,
    /// Steps between reported snapshots; the final state is always included.
    #[arg(long, default_value_t = 25, value_parser = parse_positive_u64)]
    report_every: u64,
    #[command(flatten)]
    output: OutputArgs,
}

#[derive(Args, Debug)]
struct ExperimentArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Seed of run 0; run i uses base_seed + i, wrapping at u64::MAX.
    #[arg(long, default_value_t = 42)]
    base_seed: u64,
    /// Number of independent runs.
    #[arg(long, default_value_t = 16, value_parser = parse_positive_usize)]
    runs: usize,
    /// Number of synchronous updates per run. Zero measures initial states.
    #[arg(long, default_value_t = 800)]
    steps: u64,
    #[command(flatten)]
    output: OutputArgs,
}

#[derive(Args, Debug)]
struct ModelArgs {
    /// Number of agents (minimum 3).
    #[arg(long = "agents", default_value_t = SimParams::default().n_agents)]
    n_agents: usize,
    /// Even ring-lattice degree in [2, agents).
    #[arg(long = "neighbors", default_value_t = SimParams::default().k_neighbors)]
    k_neighbors: usize,
    /// Probability of attempting one long-range shortcut per node.
    #[arg(long, default_value_t = SimParams::default().shortcut_prob)]
    shortcut_prob: f64,
    /// Maximum belief distance for influence and complete-linkage clustering.
    #[arg(long = "confidence", default_value_t = SimParams::default().confidence_threshold)]
    confidence_threshold: f32,
    /// Movement toward the qualifying-neighbor average, in [0, 1].
    #[arg(long, default_value_t = SimParams::default().pull_strength)]
    pull_strength: f32,
    /// Uniform per-dimension drift amplitude.
    #[arg(long, default_value_t = SimParams::default().mutation_rate)]
    mutation_rate: f32,
    /// Probability of one localized attribution shock per step.
    #[arg(long, default_value_t = SimParams::default().shock_prob)]
    shock_prob: f64,
    /// Amount added to attribution dimension 0 during a shock.
    #[arg(long, default_value_t = SimParams::default().shock_strength)]
    shock_strength: f32,
    /// Fraction of distinct agents assigned 3x influence, in [0, 1].
    #[arg(long, default_value_t = SimParams::default().charisma_frac)]
    charisma_frac: f32,
}

impl ModelArgs {
    fn params(&self, seed: u64) -> SimParams {
        SimParams {
            n_agents: self.n_agents,
            k_neighbors: self.k_neighbors,
            shortcut_prob: self.shortcut_prob,
            confidence_threshold: self.confidence_threshold,
            pull_strength: self.pull_strength,
            mutation_rate: self.mutation_rate,
            shock_prob: self.shock_prob,
            shock_strength: self.shock_strength,
            charisma_frac: self.charisma_frac,
            seed,
        }
    }
}

#[derive(Args, Debug)]
struct OutputArgs {
    /// Export to a .json or .csv file. Existing files are protected by default.
    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,
    /// Allow --output to replace an existing file.
    #[arg(long, requires = "output")]
    force: bool,
}

#[derive(Serialize)]
struct RunReport<'a> {
    params: &'a SimParams,
    snapshots: &'a [MetricSnapshot],
}

/// One self-contained CSV record. Model parameters are repeated deliberately
/// so every exported row remains interpretable outside the original process.
#[derive(Serialize)]
struct CsvRow {
    n_agents: usize,
    k_neighbors: usize,
    shortcut_prob: f64,
    confidence_threshold: f32,
    pull_strength: f32,
    mutation_rate: f32,
    shock_prob: f64,
    shock_strength: f32,
    charisma_frac: f32,
    seed: u64,
    step: u64,
    shock_count: u64,
    cluster_count: usize,
    largest_cluster_share: f64,
    mean_pairwise_distance: f64,
}

impl CsvRow {
    fn new(
        params: &SimParams,
        seed: u64,
        step: u64,
        shock_count: u64,
        metrics: PopulationMetrics,
    ) -> Self {
        Self {
            n_agents: params.n_agents,
            k_neighbors: params.k_neighbors,
            shortcut_prob: params.shortcut_prob,
            confidence_threshold: params.confidence_threshold,
            pull_strength: params.pull_strength,
            mutation_rate: params.mutation_rate,
            shock_prob: params.shock_prob,
            shock_strength: params.shock_strength,
            charisma_frac: params.charisma_frac,
            seed,
            step,
            shock_count,
            cluster_count: metrics.cluster_count,
            largest_cluster_share: metrics.largest_cluster_share,
            mean_pairwise_distance: metrics.mean_pairwise_distance,
        }
    }
}

fn main() -> ExitCode {
    match try_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mythgen: {error}");
            ExitCode::FAILURE
        }
    }
}

fn try_main() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Run(args) => run_single(args),
        Command::Experiment(args) => run_multi_seed(args),
    }
}

fn run_single(args: RunArgs) -> Result<(), Box<dyn Error>> {
    let output_format = validate_output(&args.output)?;
    let params = args.model.params(args.seed);
    let mut simulation = Simulation::new(params.clone())?;
    let mut snapshots = vec![simulation.snapshot()];

    for step in 1..=args.steps {
        simulation.step();
        if step % args.report_every == 0 || step == args.steps {
            snapshots.push(simulation.snapshot());
        }
    }

    println!(
        "mythgen {} | agents={} seed={} steps={}",
        env!("CARGO_PKG_VERSION"),
        params.n_agents,
        params.seed,
        args.steps
    );
    println!(
        "{:>8} {:>8} {:>10} {:>15} {:>16}",
        "step", "shocks", "clusters", "largest_share", "mean_pair_dist"
    );
    for snapshot in &snapshots {
        println!(
            "{:>8} {:>8} {:>10} {:>14.2}% {:>16.6}",
            snapshot.step,
            snapshot.shock_count,
            snapshot.metrics.cluster_count,
            snapshot.metrics.largest_cluster_share * 100.0,
            snapshot.metrics.mean_pairwise_distance
        );
    }

    if let (Some(path), Some(format)) = (&args.output.output, output_format) {
        match format {
            OutputFormat::Json => write_json(
                path,
                args.output.force,
                &RunReport {
                    params: &params,
                    snapshots: &snapshots,
                },
            )?,
            OutputFormat::Csv => {
                let rows: Vec<CsvRow> = snapshots
                    .iter()
                    .map(|snapshot| {
                        CsvRow::new(
                            &params,
                            params.seed,
                            snapshot.step,
                            snapshot.shock_count,
                            snapshot.metrics,
                        )
                    })
                    .collect();
                write_csv(path, args.output.force, &rows)?;
            }
        }
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}

fn run_multi_seed(args: ExperimentArgs) -> Result<(), Box<dyn Error>> {
    let output_format = validate_output(&args.output)?;
    let params = args.model.params(args.base_seed);
    let report = run_experiment(params, args.steps, args.runs)?;

    println!(
        "mythgen {} | runs={} steps={} base_seed={}",
        env!("CARGO_PKG_VERSION"),
        report.runs.len(),
        report.steps,
        report.params.seed
    );
    println!(
        "{:>24} {:>14} {:>14} {:>14} {:>14}",
        "metric", "mean", "sample_std_dev", "min", "max"
    );
    print_aggregate("clusters", report.summary.cluster_count);
    print_aggregate(
        "largest_cluster_share",
        report.summary.largest_cluster_share,
    );
    print_aggregate(
        "mean_pairwise_distance",
        report.summary.mean_pairwise_distance,
    );
    print_aggregate("shock_count", report.summary.shock_count);

    if let (Some(path), Some(format)) = (&args.output.output, output_format) {
        match format {
            OutputFormat::Json => write_json(path, args.output.force, &report)?,
            OutputFormat::Csv => {
                let rows: Vec<CsvRow> = report
                    .runs
                    .iter()
                    .map(|run| {
                        CsvRow::new(
                            &report.params,
                            run.seed,
                            run.step_count,
                            run.shock_count,
                            run.metrics,
                        )
                    })
                    .collect();
                write_csv(path, args.output.force, &rows)?;
            }
        }
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}

fn print_aggregate(label: &str, aggregate: Aggregate) {
    println!(
        "{:>24} {:>14.6} {:>14.6} {:>14.6} {:>14.6}",
        label, aggregate.mean, aggregate.std_dev, aggregate.min, aggregate.max
    );
}

fn parse_positive_u64(value: &str) -> Result<u64, String> {
    let parsed = value
        .parse::<u64>()
        .map_err(|_| "expected a positive integer".to_owned())?;
    if parsed == 0 {
        Err("value must be at least 1".to_owned())
    } else {
        Ok(parsed)
    }
}

fn parse_positive_usize(value: &str) -> Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|_| "expected a positive integer".to_owned())?;
    if parsed == 0 {
        Err("value must be at least 1".to_owned())
    } else {
        Ok(parsed)
    }
}

#[derive(Clone, Copy)]
enum OutputFormat {
    Json,
    Csv,
}

fn validate_output(args: &OutputArgs) -> Result<Option<OutputFormat>, io::Error> {
    let Some(path) = &args.output else {
        return Ok(None);
    };
    let format = OutputFormat::from_path(path)?;
    if !args.force && path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "output already exists (choose another path or use --force): {}",
                path.display()
            ),
        ));
    }
    Ok(Some(format))
}

impl OutputFormat {
    fn from_path(path: &Path) -> Result<Self, io::Error> {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some(extension) if extension.eq_ignore_ascii_case("json") => Ok(Self::Json),
            Some(extension) if extension.eq_ignore_ascii_case("csv") => Ok(Self::Csv),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("output path must end in .json or .csv: {}", path.display()),
            )),
        }
    }
}

fn create_output(path: &Path, force: bool) -> Result<File, io::Error> {
    let mut options = OpenOptions::new();
    options.write(true);
    if force {
        options.create(true).truncate(true);
    } else {
        options.create_new(true);
    }
    options.open(path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("cannot create output {}: {error}", path.display()),
        )
    })
}

fn write_json(path: &Path, force: bool, value: &impl Serialize) -> Result<(), Box<dyn Error>> {
    let mut file = create_output(path, force)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn write_csv(path: &Path, force: bool, rows: &[CsvRow]) -> Result<(), Box<dyn Error>> {
    let file = create_output(path, force)?;
    let mut writer = csv::Writer::from_writer(file);
    for row in rows {
        writer.serialize(row)?;
    }
    writer.flush()?;
    Ok(())
}
