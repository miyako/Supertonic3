//! Authoritative request schema, validation, and configuration precedence.

use crate::engine::{
    is_valid_lang, DeviceKind, TagMode, DEFAULT_SILENCE_SECONDS, DEFAULT_SPEED, DEFAULT_STEPS,
    MAX_SPEED, MAX_STEPS, MIN_SPEED, MIN_STEPS,
};
use crate::model::DEFAULT_MODEL_ID;
use crate::protocol::{Code, Failure, ENGINE_NAME, PROTOCOL};
use crate::voice::VoiceSpec;
use crate::wav::PartialFilePolicy;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const MAX_TEXT_CHARS: usize = 200_000;
pub const DEFAULT_TIMEOUT_SECS: u64 = 300;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    File,
    Device,
    Both,
}

impl OutputMode {
    pub fn as_str(self) -> &'static str {
        match self {
            OutputMode::File => "file",
            OutputMode::Device => "device",
            OutputMode::Both => "both",
        }
    }

    pub fn writes_file(self) -> bool {
        matches!(self, OutputMode::File | OutputMode::Both)
    }

    pub fn plays(self) -> bool {
        matches!(self, OutputMode::Device | OutputMode::Both)
    }
}

#[derive(Clone, Debug)]
pub struct SynthesisJob {
    pub job_id: String,
    pub request_id: Option<String>,
    pub text: String,
    pub model: String,
    pub language: String,
    pub voice: VoiceSpec,
    pub rate: f64,
    pub steps: usize,
    pub chunking: bool,
    pub max_chunk_length: Option<usize>,
    pub silence_duration: f64,
    pub tags: TagMode,
    pub quantization: String,
    pub device: DeviceKind,
    pub threads: usize,
    pub seed: Option<u64>,
    pub timeout_secs: u64,
    pub mode: OutputMode,
    pub output_file: Option<PathBuf>,
    pub output_device: String,
    pub output_sample_rate: u32,
    pub overwrite: bool,
    pub create_folders: bool,
    pub partial_file_policy: PartialFilePolicy,
}

#[derive(Clone, Debug)]
pub struct BatchItem {
    pub index: usize,
    pub text: String,
    pub language: String,
    pub voice: VoiceSpec,
    pub output_file: PathBuf,
    pub rate: f64,
    pub steps: usize,
    pub chunking: bool,
    pub max_chunk_length: Option<usize>,
    pub silence_duration: f64,
    pub tags: TagMode,
    pub seed: Option<u64>,
    pub output_sample_rate: u32,
    pub overwrite: bool,
    pub create_folders: bool,
    pub partial_file_policy: PartialFilePolicy,
}

#[derive(Clone, Debug)]
pub struct BatchJob {
    pub job_id: String,
    pub request_id: Option<String>,
    pub model: String,
    pub quantization: String,
    pub device: DeviceKind,
    pub threads: usize,
    pub timeout_secs: u64,
    pub items: Vec<BatchItem>,
}

#[derive(Clone, Debug)]
pub struct PlayJob {
    pub job_id: String,
    pub request_id: Option<String>,
    pub file: PathBuf,
    pub output_device: String,
    pub timeout_secs: u64,
}

#[derive(Clone, Debug, Default)]
pub struct CliOverrides {
    pub model: Option<String>,
    pub language: Option<String>,
    pub voice: Option<String>,
    pub rate: Option<f64>,
    pub speed: Option<f64>,
    pub steps: Option<usize>,
    pub chunking: Option<bool>,
    pub max_chunk_length: Option<usize>,
    pub silence_duration: Option<f64>,
    pub tags: Option<String>,
    pub quantization: Option<String>,
    pub device: Option<String>,
    pub threads: Option<usize>,
    pub seed: Option<u64>,
    pub output_mode: Option<String>,
    pub output_file: Option<PathBuf>,
    pub output_device: Option<String>,
    pub output_sample_rate: Option<u32>,
    pub overwrite: Option<bool>,
    pub create_folders: Option<bool>,
    pub partial_file_policy: Option<String>,
    pub timeout_secs: Option<u64>,
}

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && id != "."
        && id != ".."
        && !id.contains("..")
}

fn check_no_nul(field: &str, value: &str) -> Result<(), Failure> {
    if value.contains('\0') {
        return Err(
            Failure::new(Code::InvalidArgument, format!("{field} must not contain NUL"))
                .with("field", field),
        );
    }
    Ok(())
}

pub fn validate_protocol_and_engine(obj: &Map<String, Value>) -> Result<(), Failure> {
    match obj.get("protocol").and_then(Value::as_u64) {
        Some(PROTOCOL) => {}
        Some(other) => {
            return Err(Failure::new(
                Code::ProtocolMismatch,
                format!("unsupported protocol {other}; expected {PROTOCOL}"),
            )
            .with("field", "protocol")
            .with("value", other));
        }
        None => {
            return Err(Failure::new(
                Code::ProtocolMismatch,
                "protocol field must be integer 1",
            )
            .with("field", "protocol"));
        }
    }
    if let Some(engine_val) = obj.get("engine") {
        if !engine_val.is_null() {
            let eng = engine_val.as_str().ok_or_else(|| {
                Failure::new(Code::EngineMismatch, "engine must be a string")
                    .with("field", "engine")
                    .with("value", engine_val.clone())
            })?;
            if eng != ENGINE_NAME {
                return Err(Failure::new(
                    Code::EngineMismatch,
                    format!("unsupported engine '{eng}'; expected '{ENGINE_NAME}'"),
                )
                .with("field", "engine")
                .with("value", eng));
            }
        }
    }
    Ok(())
}

fn parse_rate_from_map(obj: &Map<String, Value>, default_rate: f64) -> Result<f64, Failure> {
    let has_rate = obj.get("rate").is_some_and(|v| !v.is_null());
    let has_speed = obj.get("speed").is_some_and(|v| !v.is_null());
    if has_rate && has_speed {
        return Err(Failure::new(
            Code::InvalidRequest,
            "specify either 'rate' or 'speed', not both",
        )
        .with("field", "rate"));
    }
    let val = if has_rate {
        obj.get("rate")
    } else if has_speed {
        obj.get("speed")
    } else {
        None
    };
    let Some(v) = val else {
        return Ok(default_rate);
    };
    let num = v.as_f64().ok_or_else(|| {
        Failure::new(Code::InvalidArgument, "rate/speed must be a number")
            .with("field", if has_rate { "rate" } else { "speed" })
            .with("value", v.clone())
    })?;
    validate_speed(num, if has_rate { "rate" } else { "speed" })
}

pub fn validate_speed(speed: f64, field: &str) -> Result<f64, Failure> {
    if !speed.is_finite() || speed < MIN_SPEED || speed > MAX_SPEED {
        return Err(Failure::new(
            Code::InvalidArgument,
            format!("{field} must be between {MIN_SPEED} and {MAX_SPEED}"),
        )
        .with("field", field)
        .with("value", speed));
    }
    Ok(speed)
}

pub fn validate_steps(steps: usize) -> Result<usize, Failure> {
    if steps < MIN_STEPS || steps > MAX_STEPS {
        return Err(Failure::new(
            Code::InvalidArgument,
            format!("steps must be an integer between {MIN_STEPS} and {MAX_STEPS}"),
        )
        .with("field", "steps")
        .with("value", steps));
    }
    Ok(steps)
}

pub fn parse_tags(raw: &str) -> Result<TagMode, Failure> {
    match raw {
        "keep" => Ok(TagMode::Keep),
        "strip" => Ok(TagMode::Strip),
        _ => Err(Failure::new(
            Code::InvalidArgument,
            format!("tags must be 'keep' or 'strip', got '{raw}'"),
        )
        .with("field", "tags")
        .with("value", raw)),
    }
}

pub fn parse_device_kind(raw: &str) -> Result<DeviceKind, Failure> {
    match raw {
        "cpu" => Ok(DeviceKind::Cpu),
        "gpu" => Ok(DeviceKind::Gpu),
        "auto" => Ok(DeviceKind::Auto),
        _ => Err(Failure::new(
            Code::InvalidArgument,
            format!("device must be 'cpu', 'gpu', or 'auto', got '{raw}'"),
        )
        .with("field", "device")
        .with("value", raw)),
    }
}

pub fn validate_quantization(raw: &str) -> Result<String, Failure> {
    match raw {
        "fp32" => Ok("fp32".to_string()),
        "fp16" | "int8" => Err(Failure::new(
            Code::QuantizationUnavailable,
            format!("quantization '{raw}' is not available for Supertonic 3 (only fp32 exists)"),
        )
        .with("field", "quantization")
        .with("value", raw)),
        _ => Err(Failure::new(
            Code::InvalidArgument,
            format!("quantization must be 'fp32', 'fp16', or 'int8', got '{raw}'"),
        )
        .with("field", "quantization")
        .with("value", raw)),
    }
}

fn parse_voice_value(val: &Value) -> Result<VoiceSpec, Failure> {
    if let Some(s) = val.as_str() {
        check_no_nul("voice", s)?;
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(
                Failure::new(Code::InvalidArgument, "voice must not be empty")
                    .with("field", "voice")
                    .with("value", s),
            );
        }
        return Ok(VoiceSpec::NameOrPath(trimmed.to_string()));
    }
    if val.is_object() {
        return Ok(VoiceSpec::Inline(val.clone()));
    }
    Err(Failure::new(
        Code::InvalidArgument,
        "voice must be a preset name, file path, or inline style object",
    )
    .with("field", "voice"))
}

fn parse_output_mode(raw: &str) -> Result<OutputMode, Failure> {
    match raw {
        "file" => Ok(OutputMode::File),
        "device" => Ok(OutputMode::Device),
        "both" => Ok(OutputMode::Both),
        _ => Err(Failure::new(
            Code::InvalidArgument,
            format!("output.mode must be 'file', 'device', or 'both', got '{raw}'"),
        )
        .with("field", "output.mode")
        .with("value", raw)),
    }
}

fn validate_wav_path(raw: &str, field: &str) -> Result<PathBuf, Failure> {
    check_no_nul(field, raw)?;
    if raw.trim().is_empty() {
        return Err(Failure::new(
            Code::InvalidArgument,
            format!("{field} must not be empty"),
        )
        .with("field", field)
        .with("value", raw));
    }
    let path = PathBuf::from(raw);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    if ext.as_deref() != Some("wav") {
        return Err(Failure::new(
            Code::UnsupportedFormat,
            "only .wav output format is supported in version 1",
        )
        .with("field", field)
        .with("value", raw));
    }
    Ok(absolutize(&path))
}

fn absolutize(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.trim().is_empty())
}

fn env_f64(name: &str) -> Option<f64> {
    env_str(name).and_then(|s| s.parse::<f64>().ok())
}

fn env_usize(name: &str) -> Option<usize> {
    env_str(name).and_then(|s| s.parse::<usize>().ok())
}

fn env_bool(name: &str) -> Option<bool> {
    env_str(name).and_then(|s| match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Some(true),
        "0" | "false" | "no" => Some(false),
        _ => None,
    })
}

pub fn parse_synthesis_request(
    value: Value,
    fallback_job_id: &str,
    default_mode: OutputMode,
    cli: &CliOverrides,
) -> Result<SynthesisJob, Failure> {
    let obj = value.as_object().ok_or_else(|| {
        Failure::new(Code::InvalidRequest, "request must be a JSON object")
    })?;
    validate_protocol_and_engine(obj)?;

    const ALLOWED: &[&str] = &[
        "protocol",
        "engine",
        "request_id",
        "job_id",
        "operation",
        "text",
        "model",
        "language",
        "voice",
        "rate",
        "speed",
        "steps",
        "chunking",
        "max_chunk_length",
        "silence_duration",
        "tags",
        "quantization",
        "device",
        "threads",
        "seed",
        "timeout",
        "output",
        "offline",
    ];
    for key in obj.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(Failure::new(
                Code::InvalidRequest,
                format!("unknown request field '{key}'"),
            )
            .with("field", key.as_str()));
        }
    }

    if let Some(op_val) = obj.get("operation") {
        let op = op_val.as_str().ok_or_else(|| {
            Failure::new(Code::InvalidRequest, "operation must be a string")
                .with("field", "operation")
        })?;
        if !matches!(op, "synthesize" | "speak" | "speak-to-file" | "speak-and-record") {
            return Err(Failure::new(
                Code::InvalidRequest,
                format!("unsupported synthesis operation '{op}'"),
            )
            .with("field", "operation")
            .with("value", op));
        }
    }

    let request_id = match obj.get("request_id") {
        Some(v) if !v.is_null() => {
            let s = v.as_str().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "request_id must be a string")
                    .with("field", "request_id")
            })?;
            if !valid_id(s) {
                return Err(Failure::new(
                    Code::InvalidArgument,
                    "request_id contains invalid characters",
                )
                .with("field", "request_id")
                .with("value", s));
            }
            Some(s.to_string())
        }
        _ => None,
    };

    let job_id = match obj.get("job_id") {
        Some(v) if !v.is_null() => {
            let s = v.as_str().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "job_id must be a string")
                    .with("field", "job_id")
            })?;
            if !valid_id(s) {
                return Err(Failure::new(
                    Code::InvalidArgument,
                    "job_id contains invalid characters",
                )
                .with("field", "job_id")
                .with("value", s));
            }
            s.to_string()
        }
        _ => fallback_job_id.to_string(),
    };

    let text_val = obj.get("text").ok_or_else(|| {
        Failure::new(Code::InvalidRequest, "missing required field 'text'").with("field", "text")
    })?;
    let text = text_val
        .as_str()
        .ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "text must be a string").with("field", "text")
        })?
        .to_string();
    check_no_nul("text", &text)?;
    if text.trim().is_empty() {
        return Err(
            Failure::new(Code::EmptyText, "text is empty or whitespace only").with("field", "text"),
        );
    }
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(Failure::new(
            Code::InvalidArgument,
            format!("text exceeds maximum length of {MAX_TEXT_CHARS} characters"),
        )
        .with("field", "text")
        .with("length", text.chars().count()));
    }

    // Precedence: Built-in default < SUPERTONIC_* env < JSON request < CLI flag
    let mut model = env_str("SUPERTONIC_MODEL").unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
    if let Some(v) = obj.get("model").filter(|v| !v.is_null()) {
        let s = v.as_str().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "model must be a string").with("field", "model")
        })?;
        check_no_nul("model", s)?;
        if !s.trim().is_empty() {
            model = s.trim().to_string();
        }
    }
    if let Some(m) = &cli.model {
        check_no_nul("model", m)?;
        model = m.clone();
    }

    let mut language = env_str("SUPERTONIC_LANGUAGE").unwrap_or_else(|| "en".to_string());
    if let Some(v) = obj.get("language").filter(|v| !v.is_null()) {
        language = v
            .as_str()
            .ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "language must be a string")
                    .with("field", "language")
            })?
            .to_string();
    }
    if let Some(l) = &cli.language {
        language = l.clone();
    }
    if !is_valid_lang(&language) {
        return Err(Failure::new(
            Code::UnsupportedLanguage,
            format!("unsupported language '{language}'"),
        )
        .with("field", "language")
        .with("value", language.as_str()));
    }

    let mut voice = VoiceSpec::NameOrPath(env_str("SUPERTONIC_VOICE").unwrap_or_else(|| "M1".to_string()));
    if let Some(v) = obj.get("voice").filter(|v| !v.is_null()) {
        voice = parse_voice_value(v)?;
    }
    if let Some(v) = &cli.voice {
        check_no_nul("voice", v)?;
        voice = VoiceSpec::NameOrPath(v.clone());
    }

    let default_rate = env_f64("SUPERTONIC_RATE")
        .or_else(|| env_f64("SUPERTONIC_SPEED"))
        .unwrap_or(DEFAULT_SPEED);
    let mut rate = parse_rate_from_map(obj, validate_speed(default_rate, "rate")?)?;
    if cli.rate.is_some() && cli.speed.is_some() {
        return Err(Failure::new(
            Code::InvalidRequest,
            "specify either --rate or --speed, not both",
        )
        .with("field", "rate"));
    }
    if let Some(r) = cli.rate {
        rate = validate_speed(r, "rate")?;
    } else if let Some(s) = cli.speed {
        rate = validate_speed(s, "speed")?;
    }

    let mut steps = env_usize("SUPERTONIC_STEPS").unwrap_or(DEFAULT_STEPS);
    if let Some(v) = obj.get("steps").filter(|v| !v.is_null()) {
        let s = v.as_u64().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "steps must be a positive integer")
                .with("field", "steps")
                .with("value", v.clone())
        })?;
        steps = s as usize;
    }
    if let Some(s) = cli.steps {
        steps = s;
    }
    let steps = validate_steps(steps)?;

    let mut chunking = env_bool("SUPERTONIC_CHUNKING").unwrap_or(true);
    if let Some(v) = obj.get("chunking").filter(|v| !v.is_null()) {
        chunking = v.as_bool().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "chunking must be a boolean")
                .with("field", "chunking")
                .with("value", v.clone())
        })?;
    }
    if let Some(c) = cli.chunking {
        chunking = c;
    }

    let mut max_chunk_length = None;
    if let Some(v) = obj.get("max_chunk_length").filter(|v| !v.is_null()) {
        let n = v.as_u64().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "max_chunk_length must be an integer")
                .with("field", "max_chunk_length")
        })? as usize;
        if !(20..=2000).contains(&n) {
            return Err(Failure::new(
                Code::InvalidArgument,
                "max_chunk_length must be between 20 and 2000",
            )
            .with("field", "max_chunk_length")
            .with("value", n));
        }
        max_chunk_length = Some(n);
    }
    if let Some(n) = cli.max_chunk_length {
        if !(20..=2000).contains(&n) {
            return Err(Failure::new(
                Code::InvalidArgument,
                "max_chunk_length must be between 20 and 2000",
            )
            .with("field", "max_chunk_length")
            .with("value", n));
        }
        max_chunk_length = Some(n);
    }

    let mut silence_duration = DEFAULT_SILENCE_SECONDS;
    if let Some(v) = obj.get("silence_duration").filter(|v| !v.is_null()) {
        let s = v.as_f64().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "silence_duration must be a number")
                .with("field", "silence_duration")
        })?;
        if !s.is_finite() || !(0.0..=5.0).contains(&s) {
            return Err(Failure::new(
                Code::InvalidArgument,
                "silence_duration must be between 0.0 and 5.0 seconds",
            )
            .with("field", "silence_duration")
            .with("value", s));
        }
        silence_duration = s;
    }
    if let Some(s) = cli.silence_duration {
        silence_duration = s;
    }

    let mut tags_raw = env_str("SUPERTONIC_TAGS").unwrap_or_else(|| "keep".to_string());
    if let Some(v) = obj.get("tags").filter(|v| !v.is_null()) {
        tags_raw = v
            .as_str()
            .ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "tags must be a string").with("field", "tags")
            })?
            .to_string();
    }
    if let Some(t) = &cli.tags {
        tags_raw = t.clone();
    }
    let tags = parse_tags(&tags_raw)?;

    let mut quant_raw = env_str("SUPERTONIC_QUANTIZATION").unwrap_or_else(|| "fp32".to_string());
    if let Some(v) = obj.get("quantization").filter(|v| !v.is_null()) {
        quant_raw = v
            .as_str()
            .ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "quantization must be a string")
                    .with("field", "quantization")
            })?
            .to_string();
    }
    if let Some(q) = &cli.quantization {
        quant_raw = q.clone();
    }
    let quantization = validate_quantization(&quant_raw)?;

    let mut dev_raw = env_str("SUPERTONIC_DEVICE").unwrap_or_else(|| "cpu".to_string());
    if let Some(v) = obj.get("device").filter(|v| !v.is_null()) {
        dev_raw = v
            .as_str()
            .ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "device must be a string")
                    .with("field", "device")
            })?
            .to_string();
    }
    if let Some(d) = &cli.device {
        dev_raw = d.clone();
    }
    let device = parse_device_kind(&dev_raw)?;

    let mut threads = env_usize("SUPERTONIC_THREADS").unwrap_or(0);
    if let Some(v) = obj.get("threads").filter(|v| !v.is_null()) {
        threads = v.as_u64().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "threads must be a non-negative integer")
                .with("field", "threads")
        })? as usize;
    }
    if let Some(t) = cli.threads {
        threads = t;
    }

    let mut seed = None;
    if let Some(v) = obj.get("seed").filter(|v| !v.is_null()) {
        seed = Some(v.as_u64().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "seed must be a non-negative integer")
                .with("field", "seed")
                .with("value", v.clone())
        })?);
    }
    if let Some(s) = cli.seed {
        seed = Some(s);
    }

    let mut timeout_secs = DEFAULT_TIMEOUT_SECS;
    if let Some(v) = obj.get("timeout").filter(|v| !v.is_null()) {
        let t = v.as_u64().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "timeout must be a positive integer")
                .with("field", "timeout")
        })?;
        if t == 0 {
            return Err(
                Failure::new(Code::InvalidArgument, "timeout must be positive")
                    .with("field", "timeout"),
            );
        }
        timeout_secs = t;
    }
    if let Some(t) = cli.timeout_secs {
        timeout_secs = t;
    }

    // Output configuration
    let out_obj = match obj.get("output") {
        Some(v) if !v.is_null() => Some(v.as_object().ok_or_else(|| {
            Failure::new(Code::InvalidRequest, "output must be a JSON object").with("field", "output")
        })?),
        _ => None,
    };
    if let Some(o) = out_obj {
        const OUT_ALLOWED: &[&str] = &[
            "mode",
            "file",
            "device",
            "sampleRate",
            "overwrite",
            "createFolders",
            "partialFilePolicy",
        ];
        for key in o.keys() {
            if !OUT_ALLOWED.contains(&key.as_str()) {
                return Err(Failure::new(
                    Code::InvalidRequest,
                    format!("unknown output field 'output.{key}'"),
                )
                .with("field", format!("output.{key}")));
            }
        }
    }

    let mut mode = default_mode;
    if let Some(o) = out_obj {
        if let Some(v) = o.get("mode").filter(|v| !v.is_null()) {
            let m = v.as_str().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "output.mode must be a string")
                    .with("field", "output.mode")
            })?;
            mode = parse_output_mode(m)?;
        }
    }
    if let Some(m) = &cli.output_mode {
        mode = parse_output_mode(m)?;
    }

    let mut output_file: Option<PathBuf> = None;
    if let Some(o) = out_obj {
        if let Some(v) = o.get("file").filter(|v| !v.is_null()) {
            let s = v.as_str().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "output.file must be a string")
                    .with("field", "output.file")
            })?;
            output_file = Some(validate_wav_path(s, "output.file")?);
        }
    }
    if let Some(f) = &cli.output_file {
        let s = f.to_str().ok_or_else(|| {
            Failure::new(Code::InvalidArgument, "output file path must be UTF-8")
                .with("field", "output.file")
        })?;
        output_file = Some(validate_wav_path(s, "output.file")?);
    }

    if mode.writes_file() && output_file.is_none() {
        return Err(Failure::new(
            Code::InvalidRequest,
            format!("output.file is required when output mode is '{}'", mode.as_str()),
        )
        .with("field", "output.file"));
    }
    if mode == OutputMode::Device && output_file.is_some() {
        return Err(Failure::new(
            Code::InvalidRequest,
            "output.file must not be set when output.mode is 'device'",
        )
        .with("field", "output.file"));
    }

    let mut output_device = "default".to_string();
    let mut explicit_output_device = false;
    if let Some(o) = out_obj {
        if let Some(v) = o.get("device").filter(|v| !v.is_null()) {
            let s = v.as_str().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "output.device must be a string")
                    .with("field", "output.device")
            })?;
            check_no_nul("output.device", s)?;
            if !s.trim().is_empty() {
                output_device = s.trim().to_string();
                explicit_output_device = true;
            }
        }
    }
    if let Some(d) = &cli.output_device {
        check_no_nul("output.device", d)?;
        output_device = d.clone();
        explicit_output_device = true;
    }
    if mode == OutputMode::File && explicit_output_device {
        return Err(Failure::new(
            Code::InvalidRequest,
            "output.device must not be set when output.mode is 'file'",
        )
        .with("field", "output.device"));
    }

    let mut output_sample_rate = crate::engine::DEFAULT_SAMPLE_RATE;
    if let Some(o) = out_obj {
        if let Some(v) = o.get("sampleRate").filter(|v| !v.is_null()) {
            let sr = v.as_u64().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "output.sampleRate must be an integer")
                    .with("field", "output.sampleRate")
            })? as u32;
            if !(8000..=192000).contains(&sr) {
                return Err(Failure::new(
                    Code::UnsupportedFormat,
                    format!("output.sampleRate {sr} is out of supported range 8000..=192000"),
                )
                .with("field", "output.sampleRate")
                .with("value", sr));
            }
            output_sample_rate = sr;
        }
    }
    if let Some(sr) = cli.output_sample_rate {
        if !(8000..=192000).contains(&sr) {
            return Err(Failure::new(
                Code::UnsupportedFormat,
                format!("output_sample_rate {sr} is out of supported range 8000..=192000"),
            )
            .with("field", "output.sampleRate")
            .with("value", sr));
        }
        output_sample_rate = sr;
    }

    let mut overwrite = false;
    if let Some(o) = out_obj {
        if let Some(v) = o.get("overwrite").filter(|v| !v.is_null()) {
            overwrite = v.as_bool().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "output.overwrite must be a boolean")
                    .with("field", "output.overwrite")
            })?;
        }
    }
    if let Some(ov) = cli.overwrite {
        overwrite = ov;
    }

    let mut create_folders = false;
    if let Some(o) = out_obj {
        if let Some(v) = o.get("createFolders").filter(|v| !v.is_null()) {
            create_folders = v.as_bool().ok_or_else(|| {
                Failure::new(Code::InvalidArgument, "output.createFolders must be a boolean")
                    .with("field", "output.createFolders")
            })?;
        }
    }
    if let Some(cf) = cli.create_folders {
        create_folders = cf;
    }

    let mut policy_raw = "delete".to_string();
    if let Some(o) = out_obj {
        if let Some(v) = o.get("partialFilePolicy").filter(|v| !v.is_null()) {
            policy_raw = v
                .as_str()
                .ok_or_else(|| {
                    Failure::new(
                        Code::InvalidArgument,
                        "output.partialFilePolicy must be a string",
                    )
                    .with("field", "output.partialFilePolicy")
                })?
                .to_string();
        }
    }
    if let Some(p) = &cli.partial_file_policy {
        policy_raw = p.clone();
    }
    let partial_file_policy = match policy_raw.as_str() {
        "delete" => PartialFilePolicy::Delete,
        "keep" => PartialFilePolicy::Keep,
        _ => {
            return Err(Failure::new(
                Code::InvalidArgument,
                "output.partialFilePolicy must be 'delete' or 'keep'",
            )
            .with("field", "output.partialFilePolicy")
            .with("value", policy_raw));
        }
    };

    Ok(SynthesisJob {
        job_id,
        request_id,
        text,
        model,
        language,
        voice,
        rate,
        steps,
        chunking,
        max_chunk_length,
        silence_duration,
        tags,
        quantization,
        device,
        threads,
        seed,
        timeout_secs,
        mode,
        output_file,
        output_device,
        output_sample_rate,
        overwrite,
        create_folders,
        partial_file_policy,
    })
}

pub fn describe_job(job: &SynthesisJob) -> Value {
    let voice_json = match &job.voice {
        VoiceSpec::NameOrPath(s) => json!(s),
        VoiceSpec::Inline(_) => json!("<inline>"),
    };
    json!({
        "job_id": job.job_id,
        "request_id": job.request_id,
        "engine": ENGINE_NAME,
        "text": job.text,
        "model": job.model,
        "language": job.language,
        "voice": voice_json,
        "rate": job.rate,
        "steps": job.steps,
        "chunking": job.chunking,
        "max_chunk_length": job.max_chunk_length,
        "silence_duration": job.silence_duration,
        "tags": job.tags.as_str(),
        "quantization": job.quantization,
        "device": job.device.as_str(),
        "threads": job.threads,
        "seed": job.seed,
        "timeout": job.timeout_secs,
        "output": {
            "mode": job.mode.as_str(),
            "file": job.output_file.as_ref().map(|p| p.display().to_string()),
            "device": if job.mode.plays() { Some(job.output_device.as_str()) } else { None },
            "sampleRate": job.output_sample_rate,
            "overwrite": job.overwrite,
            "createFolders": job.create_folders,
            "partialFilePolicy": job.partial_file_policy.as_str(),
        }
    })
}

pub fn parse_batch_request(
    value: Value,
    fallback_job_id: &str,
    cli: &CliOverrides,
) -> Result<BatchJob, Failure> {
    let obj = value.as_object().ok_or_else(|| {
        Failure::new(Code::InvalidRequest, "batch request must be a JSON object")
    })?;
    validate_protocol_and_engine(obj)?;

    const ALLOWED: &[&str] = &[
        "protocol",
        "engine",
        "request_id",
        "job_id",
        "operation",
        "model",
        "language",
        "voice",
        "rate",
        "speed",
        "steps",
        "chunking",
        "max_chunk_length",
        "silence_duration",
        "tags",
        "quantization",
        "device",
        "threads",
        "seed",
        "timeout",
        "overwrite",
        "createFolders",
        "partialFilePolicy",
        "outputSampleRate",
        "items",
    ];
    for key in obj.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(Failure::new(
                Code::InvalidRequest,
                format!("unknown batch request field '{key}'"),
            )
            .with("field", key.as_str()));
        }
    }

    let request_id = obj
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|s| valid_id(s))
        .map(str::to_string);
    let job_id = obj
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|s| valid_id(s))
        .map(str::to_string)
        .unwrap_or_else(|| fallback_job_id.to_string());

    let model = cli
        .model
        .clone()
        .or_else(|| obj.get("model").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
    let quant_raw = cli
        .quantization
        .clone()
        .or_else(|| obj.get("quantization").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "fp32".to_string());
    let quantization = validate_quantization(&quant_raw)?;
    let dev_raw = cli
        .device
        .clone()
        .or_else(|| obj.get("device").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "cpu".to_string());
    let device = parse_device_kind(&dev_raw)?;
    let threads = cli
        .threads
        .or_else(|| obj.get("threads").and_then(Value::as_u64).map(|n| n as usize))
        .unwrap_or(0);
    let timeout_secs = cli
        .timeout_secs
        .or_else(|| obj.get("timeout").and_then(Value::as_u64))
        .unwrap_or(DEFAULT_TIMEOUT_SECS);

    let default_lang = cli
        .language
        .clone()
        .or_else(|| obj.get("language").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "en".to_string());
    let default_voice = match cli.voice.as_ref() {
        Some(v) => VoiceSpec::NameOrPath(v.clone()),
        None => match obj.get("voice").filter(|v| !v.is_null()) {
            Some(v) => parse_voice_value(v)?,
            None => VoiceSpec::NameOrPath("M1".to_string()),
        },
    };
    let default_rate = parse_rate_from_map(obj, cli.rate.or(cli.speed).unwrap_or(DEFAULT_SPEED))?;
    let default_steps = validate_steps(
        cli.steps
            .or_else(|| obj.get("steps").and_then(Value::as_u64).map(|n| n as usize))
            .unwrap_or(DEFAULT_STEPS),
    )?;
    let default_chunking = cli
        .chunking
        .or_else(|| obj.get("chunking").and_then(Value::as_bool))
        .unwrap_or(true);
    let default_tags = parse_tags(
        cli.tags
            .as_deref()
            .or_else(|| obj.get("tags").and_then(Value::as_str))
            .unwrap_or("keep"),
    )?;
    let default_sr = cli
        .output_sample_rate
        .or_else(|| obj.get("outputSampleRate").and_then(Value::as_u64).map(|n| n as u32))
        .unwrap_or(crate::engine::DEFAULT_SAMPLE_RATE);
    let default_overwrite = cli
        .overwrite
        .or_else(|| obj.get("overwrite").and_then(Value::as_bool))
        .unwrap_or(false);
    let default_create = cli
        .create_folders
        .or_else(|| obj.get("createFolders").and_then(Value::as_bool))
        .unwrap_or(false);

    let items_val = obj
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Failure::new(Code::InvalidRequest, "batch request requires a non-empty 'items' array")
                .with("field", "items")
        })?;
    if items_val.is_empty() {
        return Err(Failure::new(
            Code::InvalidRequest,
            "batch request 'items' array must not be empty",
        )
        .with("field", "items"));
    }

    let mut items = Vec::with_capacity(items_val.len());
    for (index, item_v) in items_val.iter().enumerate() {
        let item_obj = item_v.as_object().ok_or_else(|| {
            Failure::new(
                Code::InvalidRequest,
                format!("batch item {index} must be an object"),
            )
            .with("index", index)
        })?;
        let text = item_obj
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Failure::new(
                    Code::InvalidRequest,
                    format!("batch item {index} missing string 'text'"),
                )
                .with("field", format!("items[{index}].text"))
            })?
            .to_string();
        check_no_nul(&format!("items[{index}].text"), &text)?;
        if text.trim().is_empty() {
            return Err(Failure::new(
                Code::EmptyText,
                format!("batch item {index} text is empty"),
            )
            .with("field", format!("items[{index}].text")));
        }

        let language = item_obj
            .get("language")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| default_lang.clone());
        if !is_valid_lang(&language) {
            return Err(Failure::new(
                Code::UnsupportedLanguage,
                format!("unsupported language '{language}' in batch item {index}"),
            )
            .with("field", format!("items[{index}].language"))
            .with("value", language.as_str()));
        }

        let voice = match item_obj.get("voice").filter(|v| !v.is_null()) {
            Some(v) => parse_voice_value(v)?,
            None => default_voice.clone(),
        };

        let file_raw = item_obj
            .get("file")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Failure::new(
                    Code::InvalidRequest,
                    format!("batch item {index} missing string 'file'"),
                )
                .with("field", format!("items[{index}].file"))
            })?;
        let output_file = validate_wav_path(file_raw, &format!("items[{index}].file"))?;
        let rate = parse_rate_from_map(item_obj, default_rate)?;
        let steps = validate_steps(
            item_obj
                .get("steps")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(default_steps),
        )?;
        let chunking = item_obj
            .get("chunking")
            .and_then(Value::as_bool)
            .unwrap_or(default_chunking);
        let tags = match item_obj.get("tags").and_then(Value::as_str) {
            Some(t) => parse_tags(t)?,
            None => default_tags,
        };
        let seed = item_obj.get("seed").and_then(Value::as_u64);
        let output_sample_rate = item_obj
            .get("sampleRate")
            .and_then(Value::as_u64)
            .map(|n| n as u32)
            .unwrap_or(default_sr);
        let overwrite = item_obj
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(default_overwrite);
        let create_folders = item_obj
            .get("createFolders")
            .and_then(Value::as_bool)
            .unwrap_or(default_create);

        items.push(BatchItem {
            index,
            text,
            language,
            voice,
            output_file,
            rate,
            steps,
            chunking,
            max_chunk_length: cli.max_chunk_length,
            silence_duration: cli.silence_duration.unwrap_or(DEFAULT_SILENCE_SECONDS),
            tags,
            seed,
            output_sample_rate,
            overwrite,
            create_folders,
            partial_file_policy: PartialFilePolicy::Delete,
        });
    }

    Ok(BatchJob {
        job_id,
        request_id,
        model,
        quantization,
        device,
        threads,
        timeout_secs,
        items,
    })
}

pub fn parse_play_request(value: Value, fallback_job_id: &str) -> Result<PlayJob, Failure> {
    let obj = value.as_object().ok_or_else(|| {
        Failure::new(Code::InvalidRequest, "play request must be a JSON object")
    })?;
    validate_protocol_and_engine(obj)?;
    let request_id = obj
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|s| valid_id(s))
        .map(str::to_string);
    let job_id = obj
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|s| valid_id(s))
        .map(str::to_string)
        .unwrap_or_else(|| fallback_job_id.to_string());
    let file_raw = obj
        .get("file")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Failure::new(Code::InvalidRequest, "play request requires 'file'").with("field", "file")
        })?;
    check_no_nul("file", file_raw)?;
    let output_device = obj
        .get("device")
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_string();
    let timeout_secs = obj
        .get("timeout")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_TIMEOUT_SECS);
    Ok(PlayJob {
        job_id,
        request_id,
        file: absolutize(Path::new(file_raw)),
        output_device,
        timeout_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_both_rate_and_speed() {
        let req = json!({
            "protocol": 1,
            "engine": "supertonic",
            "text": "Hello",
            "rate": 1.0,
            "speed": 1.1,
            "output": {"mode": "device"}
        });
        let err = parse_synthesis_request(req, "j1", OutputMode::Device, &CliOverrides::default()).unwrap_err();
        assert_eq!(err.code, Code::InvalidRequest);
        assert_eq!(err.details["field"], "rate");
    }

    #[test]
    fn checks_engine_protocol_language_and_unknown_fields() {
        let bad_eng = json!({"protocol": 1, "engine": "other", "text": "Hi", "output": {"mode": "device"}});
        assert_eq!(
            parse_synthesis_request(bad_eng, "j1", OutputMode::Device, &CliOverrides::default())
                .unwrap_err()
                .code,
            Code::EngineMismatch
        );

        let bad_proto = json!({"protocol": 2, "text": "Hi", "output": {"mode": "device"}});
        assert_eq!(
            parse_synthesis_request(bad_proto, "j1", OutputMode::Device, &CliOverrides::default())
                .unwrap_err()
                .code,
            Code::ProtocolMismatch
        );

        let bad_lang = json!({"protocol": 1, "text": "Hi", "language": "xx", "output": {"mode": "device"}});
        assert_eq!(
            parse_synthesis_request(bad_lang, "j1", OutputMode::Device, &CliOverrides::default())
                .unwrap_err()
                .code,
            Code::UnsupportedLanguage
        );

        let unknown = json!({"protocol": 1, "text": "Hi", "bogus": true, "output": {"mode": "device"}});
        assert_eq!(
            parse_synthesis_request(unknown, "j1", OutputMode::Device, &CliOverrides::default())
                .unwrap_err()
                .code,
            Code::InvalidRequest
        );
    }
}
