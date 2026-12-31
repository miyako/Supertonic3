//! Versioned JSON Lines protocol, stable error codes, and stdout/stderr separation.
//!
//! stdout carries machine-readable JSONL events (or text in `--format text` terminal mode);
//! stderr carries human-readable diagnostics and failure envelopes.

use serde::Serialize;
use serde_json::{json, Map, Value};
use std::io::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const PROTOCOL: u64 = 1;
pub const ENGINE_NAME: &str = "supertonic";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Code {
    InvalidArgument,
    InvalidRequest,
    EmptyText,
    #[allow(dead_code)]
    UnsupportedPlatform,
    #[allow(dead_code)]
    UnsupportedArchitecture,
    #[allow(dead_code)]
    MissingExecutable,
    #[allow(dead_code)]
    LaunchFailed,
    ProtocolMismatch,
    ModelNotFound,
    ModelNotCached,
    ModelDownloadFailed,
    ModelLoadFailed,
    VoiceNotFound,
    VoiceStyleInvalid,
    VoiceVersionMismatch,
    UnsupportedLanguage,
    QuantizationUnavailable,
    GpuUnavailable,
    UnsupportedFormat,
    OutputFileError,
    DeviceNotFound,
    DeviceError,
    AudioBackpressure,
    Cancelled,
    #[allow(dead_code)]
    Timeout,
    #[allow(dead_code)]
    ProcessTerminated,
    EngineMismatch,
    QueueFull,
    BackendError,
    InternalError,
}

impl Code {
    pub fn as_str(self) -> &'static str {
        match self {
            Code::InvalidArgument => "invalid_argument",
            Code::InvalidRequest => "invalid_request",
            Code::EmptyText => "empty_text",
            Code::UnsupportedPlatform => "unsupported_platform",
            Code::UnsupportedArchitecture => "unsupported_architecture",
            Code::MissingExecutable => "missing_executable",
            Code::LaunchFailed => "launch_failed",
            Code::ProtocolMismatch => "protocol_mismatch",
            Code::ModelNotFound => "model_not_found",
            Code::ModelNotCached => "model_not_cached",
            Code::ModelDownloadFailed => "model_download_failed",
            Code::ModelLoadFailed => "model_load_failed",
            Code::VoiceNotFound => "voice_not_found",
            Code::VoiceStyleInvalid => "voice_style_invalid",
            Code::VoiceVersionMismatch => "voice_version_mismatch",
            Code::UnsupportedLanguage => "unsupported_language",
            Code::QuantizationUnavailable => "quantization_unavailable",
            Code::GpuUnavailable => "gpu_unavailable",
            Code::UnsupportedFormat => "unsupported_format",
            Code::OutputFileError => "output_file_error",
            Code::DeviceNotFound => "device_not_found",
            Code::DeviceError => "device_error",
            Code::AudioBackpressure => "audio_backpressure",
            Code::Cancelled => "cancelled",
            Code::Timeout => "timeout",
            Code::ProcessTerminated => "process_terminated",
            Code::EngineMismatch => "engine_mismatch",
            Code::QueueFull => "queue_full",
            Code::BackendError => "backend_error",
            Code::InternalError => "internal_error",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Failure {
    pub code: Code,
    pub message: String,
    pub details: Value,
}

impl Failure {
    pub fn new(code: Code, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: Value::Object(Map::new()),
        }
    }

    pub fn with(mut self, key: &str, value: impl Into<Value>) -> Self {
        if let Value::Object(map) = &mut self.details {
            map.insert(key.to_string(), value.into());
        }
        self
    }

    pub fn to_json(&self) -> Value {
        json!({
            "code": self.code.as_str(),
            "message": self.message,
            "details": self.details
        })
    }

    pub fn envelope(&self) -> Value {
        json!({
            "protocol": PROTOCOL,
            "error": self.to_json()
        })
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.message)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Jsonl,
    Text,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
}

impl LogLevel {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "error" => Some(LogLevel::Error),
            "warn" => Some(LogLevel::Warn),
            "info" => Some(LogLevel::Info),
            "debug" => Some(LogLevel::Debug),
            _ => None,
        }
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub struct Events {
    lock: Mutex<()>,
    quiet: bool,
    format: OutputFormat,
    log_level: LogLevel,
}

impl Events {
    pub fn new(format: OutputFormat, log_level: LogLevel) -> Self {
        Self {
            lock: Mutex::new(()),
            quiet: false,
            format,
            log_level,
        }
    }

    pub fn quiet(log_level: LogLevel) -> Self {
        Self {
            lock: Mutex::new(()),
            quiet: true,
            format: OutputFormat::Jsonl,
            log_level,
        }
    }

    pub fn emit(&self, event: &str, job_id: Option<&str>, request_id: Option<&str>, fields: Value) {
        if self.quiet {
            return;
        }
        let line = match self.format {
            OutputFormat::Jsonl => event_line(event, job_id, request_id, fields),
            OutputFormat::Text => format_text_event(event, job_id, &fields),
        };
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(line.as_bytes());
        let _ = out.write_all(b"\n");
        let _ = out.flush();
    }

    pub fn diag(&self, level: LogLevel, message: &str) {
        if level <= self.log_level {
            let tag = match level {
                LogLevel::Error => "ERROR",
                LogLevel::Warn => "WARN",
                LogLevel::Info => "INFO",
                LogLevel::Debug => "DEBUG",
            };
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = writeln!(std::io::stderr(), "[{tag}] {message}");
        }
    }
}

pub fn event_line(event: &str, job_id: Option<&str>, request_id: Option<&str>, fields: Value) -> String {
    let mut map = Map::new();
    map.insert("protocol".into(), json!(PROTOCOL));
    map.insert("event".into(), json!(event));
    if let Some(req_id) = request_id {
        map.insert("request_id".into(), json!(req_id));
    }
    if let Some(id) = job_id {
        map.insert("job_id".into(), json!(id));
    }
    if let Value::Object(extra) = fields {
        for (k, v) in extra {
            if !matches!(k.as_str(), "protocol" | "event" | "job_id" | "request_id" | "ts") {
                map.insert(k, v);
            }
        }
    }
    map.insert("ts".into(), json!(now_ms()));
    serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".to_string())
}

fn format_text_event(event: &str, job_id: Option<&str>, fields: &Value) -> String {
    let prefix = job_id.map(|j| format!("[{j}] ")).unwrap_or_default();
    match event {
        "completed" => {
            let dur = fields.get("duration").and_then(Value::as_f64).unwrap_or(0.0);
            let file = fields.get("file").and_then(Value::as_str);
            match file {
                Some(f) => format!("{prefix}completed ({dur:.2}s) -> {f}"),
                None => format!("{prefix}completed ({dur:.2}s)"),
            }
        }
        "error" => {
            let msg = fields
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            format!("{prefix}error: {msg}")
        }
        "warning" => {
            let msg = fields.get("message").and_then(Value::as_str).unwrap_or("warning");
            format!("{prefix}warning: {msg}")
        }
        _ => format!("{prefix}{event}: {fields}"),
    }
}

pub fn print_object(value: &Value) {
    let line = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(line.as_bytes());
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}
