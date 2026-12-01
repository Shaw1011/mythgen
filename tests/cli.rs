use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_OUTPUT_PATH: AtomicU64 = AtomicU64::new(0);

fn output_path(extension: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sequence = NEXT_OUTPUT_PATH.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "mythgen-cli-test-{}-{nonce}-{sequence}.{extension}",
        std::process::id()
    ))
}

fn run_json(path: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args([
            "run",
            "--agents",
            "8",
            "--neighbors",
            "2",
            "--steps",
            "2",
            "--report-every",
            "1",
            "--output",
        ])
        .arg(path)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn run_json_is_complete_and_reproducible() {
    let first_path = output_path("json");
    let second_path = output_path("json");
    let first = run_json(&first_path);
    let second = run_json(&second_path);
    assert!(first.status.success(), "{}", stderr(&first));
    assert!(second.status.success(), "{}", stderr(&second));

    let first_json: Value = serde_json::from_slice(&fs::read(&first_path).unwrap()).unwrap();
    let second_json: Value = serde_json::from_slice(&fs::read(&second_path).unwrap()).unwrap();
    fs::remove_file(first_path).unwrap();
    fs::remove_file(second_path).unwrap();

    assert_eq!(first_json["params"]["n_agents"], 8);
    assert_eq!(first_json["params"]["seed"], 42);
    assert_eq!(first_json["snapshots"].as_array().unwrap().len(), 3);
    assert_eq!(first_json["snapshots"][2]["step"], 2);
    assert_eq!(first_json["snapshots"], second_json["snapshots"]);
}

#[test]
fn experiment_csv_contains_every_seed_and_parameter() {
    let path = output_path("csv");
    let output = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args([
            "experiment",
            "--agents",
            "8",
            "--neighbors",
            "2",
            "--steps",
            "2",
            "--runs",
            "3",
            "--base-seed",
            "100",
            "--output",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));

    let mut reader = csv::Reader::from_path(&path).unwrap();
    let headers = reader.headers().unwrap().clone();
    let rows: Vec<csv::StringRecord> = reader.records().collect::<Result<_, _>>().unwrap();
    fs::remove_file(path).unwrap();

    assert_eq!(
        headers.iter().collect::<Vec<_>>(),
        vec![
            "n_agents",
            "k_neighbors",
            "shortcut_prob",
            "confidence_threshold",
            "pull_strength",
            "mutation_rate",
            "shock_prob",
            "shock_strength",
            "charisma_frac",
            "seed",
            "step",
            "shock_count",
            "cluster_count",
            "largest_cluster_share",
            "mean_pairwise_distance",
        ]
    );
    assert_eq!(rows.len(), 3);
    let seeds: Vec<&str> = rows.iter().map(|row| &row[9]).collect();
    assert_eq!(seeds, vec!["100", "101", "102"]);
    for row in rows {
        let values: Vec<&str> = row.iter().collect();
        assert_eq!(
            &values[..9],
            &["8", "2", "0.08", "0.9", "0.2", "0.015", "0.03", "0.5", "0.05"]
        );
        assert_eq!(values[10], "2");
        assert!(values[11..]
            .iter()
            .all(|value| value.parse::<f64>().is_ok()));
    }
}

#[test]
fn experiment_json_contains_runs_and_aggregate_statistics() {
    let path = output_path("json");
    let output = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args([
            "experiment",
            "--agents",
            "8",
            "--neighbors",
            "2",
            "--steps",
            "2",
            "--runs",
            "2",
            "--base-seed",
            "200",
            "--output",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));

    let json: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();

    assert_eq!(json["steps"], 2);
    assert_eq!(json["runs"].as_array().unwrap().len(), 2);
    assert_eq!(json["runs"][0]["seed"], 200);
    assert_eq!(json["runs"][1]["seed"], 201);
    assert!(json["summary"]["cluster_count"]["mean"].is_number());
    assert!(json["summary"]["shock_count"]["std_dev"].is_number());
}

#[test]
fn run_reports_initial_interval_and_final_steps() {
    let path = output_path("json");
    let output = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args([
            "run",
            "--agents",
            "8",
            "--neighbors",
            "2",
            "--steps",
            "5",
            "--report-every",
            "2",
            "--output",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    let steps: Vec<u64> = json["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|snapshot| snapshot["step"].as_u64().unwrap())
        .collect();
    assert_eq!(steps, vec![0, 2, 4, 5]);

    let zero_path = output_path("json");
    let zero_output = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args([
            "run",
            "--agents",
            "8",
            "--neighbors",
            "2",
            "--steps",
            "0",
            "--output",
        ])
        .arg(&zero_path)
        .output()
        .unwrap();
    assert!(zero_output.status.success(), "{}", stderr(&zero_output));
    let zero_json: Value = serde_json::from_slice(&fs::read(&zero_path).unwrap()).unwrap();
    fs::remove_file(zero_path).unwrap();
    assert_eq!(zero_json["snapshots"].as_array().unwrap().len(), 1);
    assert_eq!(zero_json["snapshots"][0]["step"], 0);
}

#[test]
fn output_is_protected_unless_force_is_explicit() {
    let path = output_path("json");
    let base_args = [
        "run",
        "--agents",
        "8",
        "--neighbors",
        "2",
        "--steps",
        "0",
        "--output",
    ];
    let first = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args(base_args)
        .arg(&path)
        .output()
        .unwrap();
    assert!(first.status.success(), "{}", stderr(&first));
    let original = fs::read(&path).unwrap();

    let second = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args(base_args)
        .arg(&path)
        .output()
        .unwrap();
    assert!(!second.status.success());
    assert!(stderr(&second).contains("output already exists"));
    assert_eq!(fs::read(&path).unwrap(), original);

    let forced = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args(base_args)
        .arg(&path)
        .args(["--seed", "43", "--force"])
        .output()
        .unwrap();
    assert!(forced.status.success(), "{}", stderr(&forced));
    let json: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    assert_eq!(json["params"]["seed"], 43);
}

#[test]
fn unsupported_output_extension_is_rejected_before_running() {
    let path = output_path("txt");
    let output = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args(["run", "--steps", "0", "--output"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains(".json or .csv"));
    assert!(!path.exists());
}

#[test]
fn invalid_parameters_fail_with_a_useful_error() {
    let output = Command::new(env!("CARGO_BIN_EXE_mythgen"))
        .args(["run", "--agents", "2", "--steps", "0"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("invalid n_agents: must be at least 3"),
        "{}",
        stderr(&output)
    );
}
