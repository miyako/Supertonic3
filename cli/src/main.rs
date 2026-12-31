//! `supertonic-tts`: native CLI and persistent worker for Supertonic 3 ONNX TTS.

mod audio;
mod engine;
mod jobs;
mod model;
mod protocol;
mod request;
mod serve;
mod voice;
mod wav;

use clap::{Args, Parser, Subcommand};
use engine::{list_languages_info, DeviceKind, AVAILABLE_LANGS, DEFAULT_SPEED, DEFAULT_STEPS};
use jobs::{run_batch, run_play, run_synthesis, Tracker};
use model::{
    clear_model_cache, default_cache_folder, download_pinned_model, ensure_cache_layout,
    is_pinned_model_cached, list_models_info, model_license_json, parse_model_spec,
    resolve_model_dir, DEFAULT_MODEL_ID, PINNED_REVISION,
};
use protocol::{print_object, Code, Events, Failure, LogLevel, OutputFormat, PROTOCOL};
use request::{
    describe_job, parse_batch_request, parse_play_request, parse_synthesis_request, CliOverrides,
    OutputMode,
};
use serde_json::{json, Value};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use voice::list_voices_info;

const EXIT_FAILED: i32 = 1;
const EXIT_USAGE: i32 = 2;
const EXIT_CANCELLED: i32 = 3;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Parser, Debug)]
#[command(
    name = "supertonic-tts",
    disable_version_flag = true,
    about = "Local Supertonic 3 ONNX text-to-speech CLI and persistent worker"
)]
struct Cli {
    /// Print {"protocol":1,"version":"..."} and exit.
    #[arg(long = "version")]
    version: bool,

    /// Model identifier (`hf://Supertone/supertonic-3` or local directory).
    #[arg(long, global = true)]
    model: Option<String>,

    /// Explicit cache folder path.
    #[arg(long = "cache-folder", alias = "cache-dir", global = true)]
    cache_folder: Option<PathBuf>,

    /// Offline mode: never contact the network; fail with model_not_cached if missing.
    #[arg(long, global = true)]
    offline: bool,

    /// Inference device provider (`cpu`, `gpu`, or `auto`).
    #[arg(long, global = true)]
    device: Option<String>,

    /// Intra-op CPU threads (0 = runtime default).
    #[arg(long, global = true)]
    threads: Option<usize>,

    /// Model quantization (`fp32`, `fp16`, or `int8`).
    #[arg(long, global = true)]
    quantization: Option<String>,

    /// Output format (`jsonl` or `text`).
    #[arg(long, global = true, default_value = "jsonl")]
    format: String,

    /// Diagnostic log level (`error`, `warn`, `info`, or `debug`).
    #[arg(long = "log-level", global = true, default_value = "warn")]
    log_level: String,

    /// JSON request file or `-` for stdin.
    #[arg(long, global = true)]
    request: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Args, Debug, Clone, Default)]
struct SynthArgs {
    /// Input text (literal string, `-` for stdin, or `@path` for UTF-8 file).
    text_input: Option<String>,

    /// Output WAV file path.
    output_arg: Option<PathBuf>,

    /// Language code (e.g. `en`, `ja`, `ko`, `na`).
    #[arg(long)]
    language: Option<String>,

    /// Voice preset (`M1`..`M5`, `F1`..`F5`) or custom voice JSON path.
    #[arg(long)]
    voice: Option<String>,

    /// Speech rate factor (alias for --speed, default 1.05).
    #[arg(long)]
    rate: Option<f64>,

    /// Speech speed factor (default 1.05).
    #[arg(long)]
    speed: Option<f64>,

    /// Denoising steps (default 8).
    #[arg(long)]
    steps: Option<usize>,

    /// Enable automatic text chunking.
    #[arg(long, overrides_with = "no_chunking")]
    chunking: bool,

    /// Disable automatic text chunking.
    #[arg(long = "no-chunking")]
    no_chunking: bool,

    /// Expression tag mode (`keep` or `strip`).
    #[arg(long)]
    tags: Option<String>,

    /// Deterministic PRNG seed.
    #[arg(long)]
    seed: Option<u64>,

    /// Output mode (`file`, `device`, or `both`).
    #[arg(long = "output-mode")]
    output_mode: Option<String>,

    /// Output WAV file path.
    #[arg(long = "output-file")]
    output_file: Option<PathBuf>,

    /// Audio output device name or ID.
    #[arg(long = "output-device")]
    output_device: Option<String>,

    /// Output WAV sample rate in Hz (default 44100).
    #[arg(long = "output-sample-rate")]
    output_sample_rate: Option<u32>,

    /// Overwrite an existing output WAV file.
    #[arg(long)]
    overwrite: bool,

    /// Create missing parent directories for the output file.
    #[arg(long = "create-folders")]
    create_folders: bool,

    /// Policy for incomplete WAV files (`delete` or `keep`).
    #[arg(long = "partial-file-policy")]
    partial_file_policy: Option<String>,

    /// Write job status JSON atomically after each event.
    #[arg(long = "status-file")]
    status_file: Option<PathBuf>,

    /// Cancel the job when this file appears.
    #[arg(long = "cancel-file")]
    cancel_file: Option<PathBuf>,

    /// Validate and describe the resolved job without running inference.
    #[arg(long = "dry-run")]
    dry_run: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Generate speech audio to a WAV file.
    Synthesize(SynthArgs),
    /// Generate and play speech audio through an output device.
    Speak(SynthArgs),
    /// Generate speech audio to a WAV file (streaming events / async status).
    SpeakToFile(SynthArgs),
    /// Play and record speech simultaneously from one inference.
    SpeakAndRecord(SynthArgs),
    /// Play an existing WAV file through an audio device without TTS inference.
    Play {
        file: Option<PathBuf>,
        #[arg(long = "output-device")]
        output_device: Option<String>,
        #[arg(long = "status-file")]
        status_file: Option<PathBuf>,
        #[arg(long = "cancel-file")]
        cancel_file: Option<PathBuf>,
    },
    /// Batch synthesis from a JSON request (`items` array).
    SynthesizeBatch {
        #[arg(long = "status-file")]
        status_file: Option<PathBuf>,
        #[arg(long = "cancel-file")]
        cancel_file: Option<PathBuf>,
    },
    /// Start persistent worker keeping ONNX sessions loaded.
    Serve {
        #[arg(long = "state-dir")]
        state_dir: PathBuf,
        #[arg(long, default_value = "all", value_parser = ["all", "none"])]
        events: String,
    },
    /// List available preset and custom voices.
    Voices {
        #[arg(long)]
        voice: Option<String>,
    },
    /// List supported languages.
    Languages,
    /// List available audio output devices.
    Devices,
    /// List model availability and metadata.
    Models {
        #[arg(long)]
        cached: bool,
        model_filter: Option<String>,
    },
    /// Download and verify the pinned Supertonic 3 model assets.
    DownloadModel {
        model_uri: Option<String>,
    },
    /// Remove cached model assets from the cache folder.
    ClearCache {
        model_uri: Option<String>,
    },
    /// Inspect persistent worker or job status.
    Status {
        #[arg(long = "state-dir")]
        state_dir: PathBuf,
        #[arg(long = "job-id")]
        job_id: Option<String>,
    },
    /// Display detailed version and license information.
    Version,
    /// Diagnose runtime, cache, model files, and audio devices.
    Doctor,
}

fn fail(failure: Failure, code: i32) -> ! {
    eprintln!("{}", failure.envelope());
    std::process::exit(code);
}

fn usage(msg: impl Into<String>) -> ! {
    fail(Failure::new(Code::InvalidArgument, msg), EXIT_USAGE)
}

fn respond(res: Result<Value, Failure>) -> i32 {
    match res {
        Ok(val) => {
            print_object(&val);
            0
        }
        Err(f) => {
            let status = if f.code == Code::Cancelled {
                EXIT_CANCELLED
            } else if matches!(f.code, Code::InvalidArgument | Code::InvalidRequest | Code::ProtocolMismatch | Code::EngineMismatch | Code::UnsupportedLanguage | Code::UnsupportedFormat) {
                EXIT_USAGE
            } else {
                EXIT_FAILED
            };
            eprintln!("{}", f.envelope());
            status
        }
    }
}

fn resolve_cache_folder(cli: &Cli) -> Result<PathBuf, Failure> {
    match &cli.cache_folder {
        Some(p) => {
            if p.as_os_str().to_string_lossy().contains('\0') {
                return Err(Failure::new(Code::InvalidArgument, "cache_folder must not contain NUL")
                    .with("field", "cache_folder"));
            }
            if p.is_absolute() {
                Ok(p.clone())
            } else if let Ok(cwd) = std::env::current_dir() {
                Ok(cwd.join(p))
            } else {
                Ok(p.clone())
            }
        }
        None => default_cache_folder(),
    }
}

fn read_json_source(source: &str) -> Result<Value, Failure> {
    let raw = if source == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| Failure::new(Code::InvalidRequest, format!("cannot read request from stdin: {e}")))?;
        buf
    } else {
        fs::read_to_string(source).map_err(|e| {
            Failure::new(
                Code::InvalidRequest,
                format!("cannot read request file '{source}': {e}"),
            )
            .with("field", "request")
            .with("value", source)
        })?
    };
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let val: Value = serde_json::from_str(clean).map_err(|e| {
        Failure::new(Code::InvalidRequest, format!("request is not valid JSON: {e}"))
    })?;
    if !val.is_object() {
        return Err(Failure::new(
            Code::InvalidRequest,
            "JSON request must be an object",
        ));
    }
    Ok(val)
}

fn resolve_cli_text(raw: &str) -> Result<String, Failure> {
    if raw == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf).map_err(|e| {
            Failure::new(Code::InvalidArgument, format!("cannot read text from stdin: {e}"))
        })?;
        return Ok(buf);
    }
    if let Some(path) = raw.strip_prefix('@') {
        if path.is_empty() {
            return Err(Failure::new(Code::InvalidArgument, "missing file path after '@'"));
        }
        let content = fs::read_to_string(path).map_err(|e| {
            Failure::new(
                Code::InvalidArgument,
                format!("cannot read UTF-8 text file '{path}': {e}"),
            )
            .with("field", "text")
            .with("value", path)
        })?;
        return Ok(content.strip_prefix('\u{feff}').unwrap_or(&content).to_string());
    }
    Ok(raw.to_string())
}

fn build_overrides(cli: &Cli, args: &SynthArgs) -> CliOverrides {
    let chunking = if args.chunking {
        Some(true)
    } else if args.no_chunking {
        Some(false)
    } else {
        None
    };
    let output_file = args.output_file.clone().or_else(|| args.output_arg.clone());
    CliOverrides {
        model: cli.model.clone(),
        language: args.language.clone(),
        voice: args.voice.clone(),
        rate: args.rate,
        speed: args.speed,
        steps: args.steps,
        chunking,
        max_chunk_length: None,
        silence_duration: None,
        tags: args.tags.clone(),
        quantization: cli.quantization.clone(),
        device: cli.device.clone(),
        threads: cli.threads,
        seed: args.seed,
        output_mode: args.output_mode.clone(),
        output_file,
        output_device: args.output_device.clone(),
        output_sample_rate: args.output_sample_rate,
        overwrite: if args.overwrite { Some(true) } else { None },
        create_folders: if args.create_folders { Some(true) } else { None },
        partial_file_policy: args.partial_file_policy.clone(),
        timeout_secs: None,
    }
}

fn spawn_cancel_watcher(cancel_file: Option<PathBuf>) -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    if let Some(path) = cancel_file {
        let f = flag.clone();
        std::thread::spawn(move || loop {
            if path.exists() {
                f.store(true, Ordering::Release);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        });
    }
    flag
}

fn run_synth_command(
    cli: &Cli,
    args: &SynthArgs,
    default_mode: OutputMode,
    cache_folder: &Path,
    events: &Events,
) -> i32 {
    let overrides = build_overrides(cli, args);
    let fallback = format!("job-{}", std::process::id());

    let request_val = if let Some(req_src) = &cli.request {
        match read_json_source(req_src) {
            Ok(v) => v,
            Err(f) => {
                eprintln!("{}", f.envelope());
                return EXIT_USAGE;
            }
        }
    } else {
        let Some(text_raw) = &args.text_input else {
            eprintln!(
                "{}",
                Failure::new(
                    Code::InvalidArgument,
                    "expected text input (literal, '-', or '@file') or --request <FILE|->"
                )
                .envelope()
            );
            return EXIT_USAGE;
        };
        let text = match resolve_cli_text(text_raw) {
            Ok(t) => t,
            Err(f) => {
                eprintln!("{}", f.envelope());
                return EXIT_USAGE;
            }
        };
        json!({
            "protocol": PROTOCOL,
            "engine": "supertonic",
            "text": text,
        })
    };

    if args.dry_run {
        return match parse_synthesis_request(request_val, &fallback, default_mode, &overrides) {
            Ok(job) => respond(Ok(json!({
                "protocol": PROTOCOL,
                "dry_run": true,
                "job": describe_job(&job),
            }))),
            Err(f) => {
                eprintln!("{}", f.envelope());
                EXIT_USAGE
            }
        };
    }

    let req_id = request_val
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    let job_id_hint = request_val
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|s| request::valid_id(s))
        .unwrap_or(&fallback)
        .to_string();

    let job = match parse_synthesis_request(request_val, &fallback, default_mode, &overrides) {
        Ok(j) => j,
        Err(f) => {
            if args.status_file.is_some() {
                let mut tracker = Tracker::new(events, job_id_hint, req_id, args.status_file.clone());
                tracker.fail(&f);
            } else {
                eprintln!("{}", f.envelope());
            }
            return EXIT_USAGE;
        }
    };

    let mut tracker = Tracker::new(
        events,
        &job.job_id,
        job.request_id.clone(),
        args.status_file.clone(),
    );
    tracker.event("accepted", None, json!({"queue_position": 0}));
    let cancel_flag = spawn_cancel_watcher(args.cancel_file.clone());
    let mut engine = None;
    let cancelled = || cancel_flag.load(Ordering::Acquire);
    run_synthesis(
        &mut engine,
        &job,
        cache_folder,
        cli.offline,
        &cancelled,
        events,
        &mut tracker,
    );
    drop(engine);

    match tracker.state() {
        jobs::State::Completed => 0,
        jobs::State::Cancelled => EXIT_CANCELLED,
        _ => EXIT_FAILED,
    }
}

fn run_doctor(cli: &Cli, cache_folder: &Path) -> Result<Value, Failure> {
    let model_spec = cli.model.as_deref().unwrap_or(DEFAULT_MODEL_ID);
    let cached = is_pinned_model_cached(cache_folder);
    let model_dir = resolve_model_dir(Some(model_spec), cache_folder, true, None, None).ok();
    let models_report = list_models_info(cache_folder, None, false)?;
    let devices_report = audio::list_devices().unwrap_or_else(|e| json!({"error": e.to_json()}));
    let voices_report = list_voices_info(model_dir.as_deref(), cache_folder);

    let mut providers = vec!["CPUExecutionProvider"];
    if cfg!(target_os = "macos") {
        providers.push("CoreMLExecutionProvider");
    } else if cfg!(target_os = "windows") {
        providers.push("DirectMLExecutionProvider");
    }

    Ok(json!({
        "protocol": PROTOCOL,
        "version": VERSION,
        "engine": "supertonic",
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "offline": cli.offline,
        "cache_folder": cache_folder.display().to_string(),
        "model": model_spec,
        "pinned_revision": PINNED_REVISION,
        "model_cached": cached,
        "model_path": model_dir.map(|p| p.display().to_string()),
        "execution_providers_supported": providers,
        "languages_count": AVAILABLE_LANGS.len(),
        "voices": voices_report["voices"],
        "models": models_report["models"],
        "audio": devices_report,
        "license": model_license_json(),
    }))
}

fn main() {
    // Reject non-UTF8 CLI arguments cleanly instead of panicking.
    let raw_args: Vec<String> = match std::env::args_os()
        .map(|a| a.into_string())
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(a) => a,
        Err(_) => usage("command-line arguments must be valid UTF-8"),
    };

    if raw_args.len() == 2 && raw_args[1] == "--version" {
        println!(r#"{{"protocol":1,"version":"{VERSION}"}}"#);
        return;
    }

    let cli = match Cli::try_parse_from(&raw_args) {
        Ok(c) => c,
        Err(e) => {
            use clap::error::ErrorKind;
            match e.kind() {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
                    print!("{e}");
                    return;
                }
                _ => usage(e.to_string().trim().to_string()),
            }
        }
    };

    if cli.version {
        println!(r#"{{"protocol":1,"version":"{VERSION}"}}"#);
        return;
    }

    let format = match cli.format.as_str() {
        "jsonl" => OutputFormat::Jsonl,
        "text" => OutputFormat::Text,
        other => usage(format!("--format must be 'jsonl' or 'text', got '{other}'")),
    };
    let log_level = LogLevel::parse(&cli.log_level)
        .unwrap_or_else(|| usage(format!("--log-level must be error|warn|info|debug, got '{}'", cli.log_level)));

    let cache_folder = match resolve_cache_folder(&cli) {
        Ok(p) => p,
        Err(f) => fail(f, EXIT_USAGE),
    };
    let events = Events::new(format, log_level);

    let Some(cmd) = &cli.command else {
        usage("a command is required: synthesize, speak, speak-to-file, speak-and-record, play, synthesize-batch, serve, voices, languages, devices, models, download-model, clear-cache, status, version, or doctor");
    };

    let code = match cmd {
        Command::Version => respond(Ok(json!({
            "protocol": PROTOCOL,
            "version": VERSION,
            "engine": "supertonic",
            "default_model": DEFAULT_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "default_rate": DEFAULT_SPEED,
            "default_steps": DEFAULT_STEPS,
            "sample_rate": engine::DEFAULT_SAMPLE_RATE,
            "license": model_license_json(),
        }))),
        Command::Languages => respond(Ok(list_languages_info(is_pinned_model_cached(&cache_folder)))),
        Command::Devices => respond(audio::list_devices()),
        Command::Models { cached, model_filter } => {
            respond(list_models_info(&cache_folder, model_filter.as_deref(), *cached))
        }
        Command::Voices { voice } => {
            let model_dir = resolve_model_dir(cli.model.as_deref(), &cache_folder, true, None, None).ok();
            if let Some(v_name) = voice {
                let Some(dir) = model_dir else {
                    std::process::exit(respond(Err(Failure::new(
                        Code::ModelNotCached,
                        "model must be cached or supplied via --model to validate preset voice",
                    ))));
                };
                match voice::resolve_voice(&voice::VoiceSpec::NameOrPath(v_name.clone()), &dir, &cache_folder) {
                    Ok(resolved) => respond(Ok(json!({
                        "protocol": PROTOCOL,
                        "voice": {
                            "name": resolved.name,
                            "kind": resolved.kind,
                            "path": resolved.path,
                            "valid": true,
                        }
                    }))),
                    Err(f) => respond(Err(f)),
                }
            } else {
                respond(Ok(list_voices_info(model_dir.as_deref(), &cache_folder)))
            }
        }
        Command::DownloadModel { model_uri } => {
            if let Some(spec) = model_uri.as_deref().or(cli.model.as_deref()) {
                if let Err(f) = parse_model_spec(Some(spec)) {
                    std::process::exit(respond(Err(f)));
                }
            }
            if cli.offline {
                std::process::exit(respond(Err(Failure::new(
                    Code::ModelNotCached,
                    "cannot download model while --offline is set",
                ))));
            }
            match download_pinned_model(&cache_folder, Some(&events), None) {
                Ok(summary) => {
                    events.emit("completed", None, None, summary);
                    0
                }
                Err(f) => {
                    events.emit("error", None, None, json!({"error": f.to_json()}));
                    EXIT_FAILED
                }
            }
        }
        Command::ClearCache { model_uri } => {
            respond(clear_model_cache(&cache_folder, model_uri.as_deref()))
        }
        Command::Doctor => respond(run_doctor(&cli, &cache_folder)),
        Command::Status { state_dir, job_id } => {
            let res = if let Some(id) = job_id {
                let p = state_dir.join("jobs").join(format!("{id}.json"));
                match fs::read_to_string(&p) {
                    Ok(s) => serde_json::from_str::<Value>(&s)
                        .map_err(|e| Failure::new(Code::InternalError, format!("invalid job status JSON: {e}"))),
                    Err(e) => Err(Failure::new(Code::InvalidArgument, format!("cannot read job status: {e}"))
                        .with("job_id", id.as_str())),
                }
            } else {
                let p = state_dir.join("server.json");
                if p.is_file() {
                    fs::read_to_string(&p)
                        .map_err(|e| Failure::new(Code::InternalError, e.to_string()))
                        .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| Failure::new(Code::InternalError, e.to_string())))
                        .map(|mut v| {
                            v["running"] = json!(true);
                            v["protocol"] = json!(PROTOCOL);
                            v
                        })
                } else {
                    Ok(json!({"protocol": PROTOCOL, "running": false}))
                }
            };
            respond(res)
        }
        Command::Synthesize(args) => {
            run_synth_command(&cli, args, OutputMode::File, &cache_folder, &events)
        }
        Command::Speak(args) => {
            run_synth_command(&cli, args, OutputMode::Device, &cache_folder, &events)
        }
        Command::SpeakToFile(args) => {
            run_synth_command(&cli, args, OutputMode::File, &cache_folder, &events)
        }
        Command::SpeakAndRecord(args) => {
            run_synth_command(&cli, args, OutputMode::Both, &cache_folder, &events)
        }
        Command::Play {
            file,
            output_device,
            status_file,
            cancel_file,
        } => {
            let fallback = format!("play-{}", std::process::id());
            let job = if let Some(req_src) = &cli.request {
                match read_json_source(req_src).and_then(|v| parse_play_request(v, &fallback)) {
                    Ok(mut j) => {
                        if let Some(d) = output_device {
                            j.output_device = d.clone();
                        }
                        j
                    }
                    Err(f) => {
                        eprintln!("{}", f.envelope());
                        std::process::exit(EXIT_USAGE);
                    }
                }
            } else if let Some(f) = file {
                request::PlayJob {
                    job_id: fallback,
                    request_id: None,
                    file: if f.is_absolute() {
                        f.clone()
                    } else {
                        std::env::current_dir().unwrap_or_default().join(f)
                    },
                    output_device: output_device.clone().unwrap_or_else(|| "default".to_string()),
                    timeout_secs: request::DEFAULT_TIMEOUT_SECS,
                }
            } else {
                usage("play requires a WAV file path or --request <FILE|->");
            };
            let mut tracker = Tracker::new(&events, &job.job_id, job.request_id.clone(), status_file.clone());
            tracker.event("accepted", None, json!({"queue_position": 0}));
            let cancel_flag = spawn_cancel_watcher(cancel_file.clone());
            let cancelled = || cancel_flag.load(Ordering::Acquire);
            run_play(&job, &cancelled, &mut tracker);
            match tracker.state() {
                jobs::State::Completed => 0,
                jobs::State::Cancelled => EXIT_CANCELLED,
                _ => EXIT_FAILED,
            }
        }
        Command::SynthesizeBatch {
            status_file,
            cancel_file,
        } => {
            let Some(req_src) = &cli.request else {
                usage("synthesize-batch requires --request <FILE|->");
            };
            let fallback = format!("batch-{}", std::process::id());
            let overrides = CliOverrides {
                model: cli.model.clone(),
                quantization: cli.quantization.clone(),
                device: cli.device.clone(),
                threads: cli.threads,
                ..Default::default()
            };
            let batch = match read_json_source(req_src)
                .and_then(|v| parse_batch_request(v, &fallback, &overrides))
            {
                Ok(b) => b,
                Err(f) => {
                    eprintln!("{}", f.envelope());
                    std::process::exit(EXIT_USAGE);
                }
            };
            let mut tracker = Tracker::new(&events, &batch.job_id, batch.request_id.clone(), status_file.clone());
            tracker.event("accepted", None, json!({"queue_position": 0}));
            let cancel_flag = spawn_cancel_watcher(cancel_file.clone());
            let cancelled = || cancel_flag.load(Ordering::Acquire);
            let mut engine = None;
            run_batch(
                &mut engine,
                &batch,
                &cache_folder,
                cli.offline,
                &cancelled,
                &events,
                &mut tracker,
            );
            drop(engine);
            match tracker.state() {
                jobs::State::Completed => 0,
                jobs::State::Cancelled => EXIT_CANCELLED,
                _ => EXIT_FAILED,
            }
        }
        Command::Serve {
            state_dir,
            events: ev_mode,
        } => {
            if let Err(f) = ensure_cache_layout(&cache_folder) {
                std::process::exit(respond(Err(f)));
            }
            let dev = match cli.device.as_deref() {
                Some(d) => match request::parse_device_kind(d) {
                    Ok(k) => k,
                    Err(f) => std::process::exit(respond(Err(f))),
                },
                None => DeviceKind::Cpu,
            };
            let quant = match cli.quantization.as_deref() {
                Some(q) => match request::validate_quantization(q) {
                    Ok(s) => s,
                    Err(f) => std::process::exit(respond(Err(f))),
                },
                None => "fp32".to_string(),
            };
            let serve_events = if ev_mode == "none" {
                Events::quiet(log_level)
            } else {
                Events::new(format, log_level)
            };
            let opts = serve::Options {
                state_dir: state_dir.clone(),
                cache_folder,
                offline: cli.offline,
                default_model: cli.model.clone().unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
                default_device: dev,
                default_quantization: quant,
                default_threads: cli.threads.unwrap_or(0),
            };
            match serve::run_serve(opts, &serve_events) {
                Ok(()) => 0,
                Err(f) => {
                    eprintln!("{}", f.envelope());
                    EXIT_FAILED
                }
            }
        }
    };

    std::process::exit(code);
}
