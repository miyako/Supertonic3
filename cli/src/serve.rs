//! Persistent worker (`serve`): keeps ONNX sessions warm across JSONL requests.

use crate::engine::{DeviceKind, Engine};
use crate::jobs::{run_batch, run_play, run_synthesis, write_atomic_json, Tracker};
use crate::protocol::{now_ms, Code, Events, Failure, PROTOCOL};
use crate::request::{
    parse_batch_request, parse_play_request, parse_synthesis_request, valid_id, CliOverrides,
    OutputMode,
};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const MAX_QUEUE: usize = 64;

#[derive(Clone, Debug)]
pub struct Options {
    pub state_dir: PathBuf,
    pub cache_folder: PathBuf,
    pub offline: bool,
    pub default_model: String,
    pub default_device: DeviceKind,
    pub default_quantization: String,
    pub default_threads: usize,
}

enum Message {
    Synthesize(Value),
    SynthesizeBatch(Value),
    Play(Value),
    Cancel(String),
    Status(Option<String>),
    Ping(Option<Value>),
    Shutdown(&'static str),
    StdinClosed,
    ProtocolError(Failure),
}

#[derive(Default)]
struct Control {
    active: Option<(String, Arc<AtomicBool>)>,
    cancelled: HashSet<String>,
    shutting_down: bool,
    draining: bool,
}

enum QueuedWork {
    Synth(crate::request::SynthesisJob),
    Batch(crate::request::BatchJob),
    Play(crate::request::PlayJob),
}

impl QueuedWork {
    fn job_id(&self) -> &str {
        match self {
            QueuedWork::Synth(j) => &j.job_id,
            QueuedWork::Batch(j) => &j.job_id,
            QueuedWork::Play(j) => &j.job_id,
        }
    }

    fn request_id(&self) -> Option<&str> {
        match self {
            QueuedWork::Synth(j) => j.request_id.as_deref(),
            QueuedWork::Batch(j) => j.request_id.as_deref(),
            QueuedWork::Play(j) => j.request_id.as_deref(),
        }
    }
}

fn parse_line(line: &str) -> Result<Message, Failure> {
    let trimmed = line.trim().strip_prefix('\u{feff}').unwrap_or(line.trim());
    let val: Value = serde_json::from_str(trimmed)
        .map_err(|e| Failure::new(Code::InvalidRequest, format!("invalid JSON control line: {e}")))?;
    let obj = val.as_object().ok_or_else(|| {
        Failure::new(Code::InvalidRequest, "control line must be a JSON object")
    })?;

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

    let op = obj
        .get("operation")
        .or_else(|| obj.get("op"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Failure::new(Code::InvalidRequest, "control message requires 'operation'")
                .with("field", "operation")
        })?;

    match op {
        "synthesize" | "speak" | "speak-to-file" | "speak-and-record" => Ok(Message::Synthesize(val)),
        "synthesize-batch" => Ok(Message::SynthesizeBatch(val)),
        "play" => Ok(Message::Play(val)),
        "cancel" | "stop" => {
            let id = obj
                .get("job_id")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Failure::new(Code::InvalidArgument, "cancel requires 'job_id'")
                        .with("field", "job_id")
                })?;
            if !valid_id(id) {
                return Err(Failure::new(
                    Code::InvalidArgument,
                    "job_id contains invalid characters",
                )
                .with("field", "job_id")
                .with("value", id));
            }
            Ok(Message::Cancel(id.to_string()))
        }
        "status" => {
            let id = match obj.get("job_id").filter(|v| !v.is_null()) {
                Some(v) => {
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
                    Some(s.to_string())
                }
                None => None,
            };
            Ok(Message::Status(id))
        }
        "ping" => Ok(Message::Ping(obj.get("token").cloned())),
        "shutdown" => Ok(Message::Shutdown("requested")),
        other => Err(Failure::new(
            Code::InvalidRequest,
            format!("unsupported operation '{other}'"),
        )
        .with("field", "operation")
        .with("value", other)),
    }
}

fn job_status_file(state_dir: &Path, job_id: &str) -> PathBuf {
    state_dir.join("jobs").join(format!("{job_id}.json"))
}

fn handle(
    msg: Message,
    control: &Arc<Mutex<Control>>,
    queue: &mut VecDeque<QueuedWork>,
    opts: &Options,
    events: &Events,
    counter: &mut u64,
) {
    match msg {
        Message::ProtocolError(f) => {
            events.emit("error", None, None, json!({"error": f.to_json()}));
        }
        Message::Ping(token) => {
            let mut fields = json!({});
            if let Some(t) = token {
                fields["token"] = t;
            }
            events.emit("pong", None, None, fields);
        }
        Message::Status(job_id) => {
            let payload = match job_id {
                Some(id) => {
                    let path = job_status_file(&opts.state_dir, &id);
                    if let Ok(raw) = fs::read_to_string(&path) {
                        serde_json::from_str(&raw).unwrap_or_else(|_| json!({"job_id": id, "state": "unknown"}))
                    } else {
                        json!({"job_id": id, "state": "not_found"})
                    }
                }
                None => {
                    let active = control
                        .lock()
                        .ok()
                        .and_then(|c| c.active.as_ref().map(|(id, _)| id.clone()));
                    let queued: Vec<&str> = queue.iter().map(|w| w.job_id()).collect();
                    json!({
                        "pid": std::process::id(),
                        "active_job": active,
                        "queued": queued,
                    })
                }
            };
            events.emit("status", None, None, payload);
        }
        Message::Synthesize(val) => {
            if control.lock().map(|c| c.shutting_down || c.draining).unwrap_or(true) {
                return;
            }
            *counter += 1;
            let fallback = format!("job-{}-{counter}", std::process::id());
            let req_id = val.get("request_id").and_then(Value::as_str).map(str::to_string);
            let explicit_id = val
                .get("job_id")
                .and_then(Value::as_str)
                .filter(|s| valid_id(s))
                .unwrap_or(&fallback)
                .to_string();
            let op_mode = match val.get("operation").and_then(Value::as_str) {
                Some("speak") => OutputMode::Device,
                Some("speak-and-record") => OutputMode::Both,
                _ => OutputMode::File,
            };
            let cli_defaults = CliOverrides {
                model: if val.get("model").is_none() {
                    Some(opts.default_model.clone())
                } else {
                    None
                },
                device: if val.get("device").is_none() {
                    Some(opts.default_device.as_str().to_string())
                } else {
                    None
                },
                quantization: if val.get("quantization").is_none() {
                    Some(opts.default_quantization.clone())
                } else {
                    None
                },
                threads: if val.get("threads").is_none() && opts.default_threads > 0 {
                    Some(opts.default_threads)
                } else {
                    None
                },
                ..Default::default()
            };

            let job = match parse_synthesis_request(val, &fallback, op_mode, &cli_defaults) {
                Ok(j) => j,
                Err(f) => {
                    let mut tracker = Tracker::new(
                        events,
                        explicit_id,
                        req_id,
                        Some(job_status_file(&opts.state_dir, &fallback)),
                    );
                    tracker.fail(&f);
                    return;
                }
            };
            enqueue(QueuedWork::Synth(job), queue, opts, events);
        }
        Message::SynthesizeBatch(val) => {
            if control.lock().map(|c| c.shutting_down || c.draining).unwrap_or(true) {
                return;
            }
            *counter += 1;
            let fallback = format!("batch-{}-{counter}", std::process::id());
            let req_id = val.get("request_id").and_then(Value::as_str).map(str::to_string);
            let explicit_id = val
                .get("job_id")
                .and_then(Value::as_str)
                .filter(|s| valid_id(s))
                .unwrap_or(&fallback)
                .to_string();
            let cli_defaults = CliOverrides {
                model: if val.get("model").is_none() {
                    Some(opts.default_model.clone())
                } else {
                    None
                },
                device: if val.get("device").is_none() {
                    Some(opts.default_device.as_str().to_string())
                } else {
                    None
                },
                quantization: if val.get("quantization").is_none() {
                    Some(opts.default_quantization.clone())
                } else {
                    None
                },
                threads: if val.get("threads").is_none() && opts.default_threads > 0 {
                    Some(opts.default_threads)
                } else {
                    None
                },
                ..Default::default()
            };
            let job = match parse_batch_request(val, &fallback, &cli_defaults) {
                Ok(j) => j,
                Err(f) => {
                    let mut tracker = Tracker::new(
                        events,
                        explicit_id,
                        req_id,
                        Some(job_status_file(&opts.state_dir, &fallback)),
                    );
                    tracker.fail(&f);
                    return;
                }
            };
            enqueue(QueuedWork::Batch(job), queue, opts, events);
        }
        Message::Play(val) => {
            if control.lock().map(|c| c.shutting_down || c.draining).unwrap_or(true) {
                return;
            }
            *counter += 1;
            let fallback = format!("play-{}-{counter}", std::process::id());
            let req_id = val.get("request_id").and_then(Value::as_str).map(str::to_string);
            let job = match parse_play_request(val, &fallback) {
                Ok(j) => j,
                Err(f) => {
                    let mut tracker = Tracker::new(
                        events,
                        fallback.clone(),
                        req_id,
                        Some(job_status_file(&opts.state_dir, &fallback)),
                    );
                    tracker.fail(&f);
                    return;
                }
            };
            enqueue(QueuedWork::Play(job), queue, opts, events);
        }
        Message::Cancel(id) => {
            if let Some(pos) = queue.iter().position(|w| w.job_id() == id) {
                if let Some(removed) = queue.remove(pos) {
                    let mut tracker = Tracker::new(
                        events,
                        removed.job_id(),
                        removed.request_id().map(str::to_string),
                        Some(job_status_file(&opts.state_dir, removed.job_id())),
                    );
                    tracker.fail(&Failure::new(Code::Cancelled, "job cancelled while queued"));
                }
                return;
            }
            if let Ok(mut c) = control.lock() {
                if let Some((active_id, flag)) = &c.active {
                    if active_id == &id {
                        flag.store(true, Ordering::Release);
                        return;
                    }
                }
                c.cancelled.insert(id);
            }
        }
        Message::Shutdown(reason) => {
            if let Ok(mut c) = control.lock() {
                if c.shutting_down {
                    return;
                }
                c.shutting_down = true;
                if let Some((_, flag)) = &c.active {
                    flag.store(true, Ordering::Release);
                }
            }
            while let Some(removed) = queue.pop_front() {
                let mut tracker = Tracker::new(
                    events,
                    removed.job_id(),
                    removed.request_id().map(str::to_string),
                    Some(job_status_file(&opts.state_dir, removed.job_id())),
                );
                tracker.fail(&Failure::new(Code::Cancelled, "worker shutting down"));
            }
            events.emit("shutting_down", None, None, json!({"reason": reason}));
        }
        Message::StdinClosed => {
            if let Ok(mut c) = control.lock() {
                c.draining = true;
            }
        }
    }
}

fn enqueue(work: QueuedWork, queue: &mut VecDeque<QueuedWork>, opts: &Options, events: &Events) {
    let job_id = work.job_id().to_string();
    let req_id = work.request_id().map(str::to_string);
    if queue.len() >= MAX_QUEUE {
        let mut tracker = Tracker::new(
            events,
            &job_id,
            req_id,
            Some(job_status_file(&opts.state_dir, &job_id)),
        );
        tracker.fail(&Failure::new(
            Code::QueueFull,
            format!("worker queue is full (limit {MAX_QUEUE})"),
        ));
        return;
    }
    let pos = queue.len();
    let tracker = Tracker::new(
        events,
        &job_id,
        req_id.clone(),
        Some(job_status_file(&opts.state_dir, &job_id)),
    );
    drop(tracker);
    events.emit(
        "accepted",
        Some(&job_id),
        req_id.as_deref(),
        json!({"queue_position": pos}),
    );
    queue.push_back(work);
}

pub fn run_serve(opts: Options, events: &Events) -> Result<(), Failure> {
    fs::create_dir_all(opts.state_dir.join("jobs")).map_err(|e| {
        Failure::new(Code::OutputFileError, format!("cannot create jobs dir: {e}"))
    })?;
    let control_dir = opts.state_dir.join("control");
    fs::create_dir_all(&control_dir).map_err(|e| {
        Failure::new(Code::OutputFileError, format!("cannot create control dir: {e}"))
    })?;

    let server_file = opts.state_dir.join("server.json");
    let _ = write_atomic_json(
        &server_file,
        &json!({
            "protocol": PROTOCOL,
            "pid": std::process::id(),
            "started_at": now_ms(),
            "offline": opts.offline,
            "model": opts.default_model,
        }),
    );

    let (tx, rx) = mpsc::channel::<Message>();

    // Stdin reader thread
    let tx_stdin = tx.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if l.trim().is_empty() {
                        continue;
                    }
                    let msg = match parse_line(&l) {
                        Ok(m) => m,
                        Err(f) => Message::ProtocolError(f),
                    };
                    let is_shutdown = matches!(msg, Message::Shutdown(_));
                    if tx_stdin.send(msg).is_err() || is_shutdown {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = tx_stdin.send(Message::StdinClosed);
    });

    // Control folder watcher thread (allows a fresh 4D instance to stop/cancel via files)
    let tx_ctrl = tx;
    let watch_dir = control_dir.clone();
    let stop_watcher = Arc::new(AtomicBool::new(false));
    let watcher_flag = stop_watcher.clone();
    std::thread::spawn(move || {
        while !watcher_flag.load(Ordering::Acquire) {
            let shutdown_file = watch_dir.join("shutdown");
            if shutdown_file.exists() {
                let _ = fs::remove_file(&shutdown_file);
                let _ = tx_ctrl.send(Message::Shutdown("requested"));
                break;
            }
            if let Ok(entries) = fs::read_dir(&watch_dir) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if let Some(job_id) = name.strip_prefix("cancel-") {
                        let _ = fs::remove_file(entry.path());
                        if valid_id(job_id) {
                            let _ = tx_ctrl.send(Message::Cancel(job_id.to_string()));
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    });

    events.emit(
        "ready",
        None,
        None,
        json!({
            "pid": std::process::id(),
            "state_dir": opts.state_dir.display().to_string(),
            "offline": opts.offline,
        }),
    );

    let control = Arc::new(Mutex::new(Control::default()));
    let mut queue = VecDeque::new();
    let mut engine: Option<Engine> = None;
    let mut counter = 0u64;

    loop {
        if control
            .lock()
            .map(|c| c.shutting_down || c.draining)
            .unwrap_or(true)
            && queue.is_empty()
        {
            if !control.lock().map(|c| c.shutting_down).unwrap_or(true) {
                events.emit("shutting_down", None, None, json!({"reason": "stdin_closed"}));
            }
            break;
        }
        let Some(work) = queue.pop_front() else {
            match rx.recv_timeout(Duration::from_millis(150)) {
                Ok(msg) => handle(msg, &control, &mut queue, &opts, events, &mut counter),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            continue;
        };

        let id = work.job_id().to_string();
        let req_id = work.request_id().map(str::to_string);
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut c) = control.lock() {
            if c.cancelled.remove(&id) {
                flag.store(true, Ordering::Release);
            }
            c.active = Some((id.clone(), flag.clone()));
        }

        let mut tracker = Tracker::new(events, &id, req_id, Some(job_status_file(&opts.state_dir, &id)));
        std::thread::scope(|scope| {
            let engine_ref = &mut engine;
            let tracker_ref = &mut tracker;
            let flag_ref = &flag;
            let cache = &opts.cache_folder;
            let offline = opts.offline;
            let worker = scope.spawn(move || {
                let cancelled = || flag_ref.load(Ordering::Acquire);
                match &work {
                    QueuedWork::Synth(job) => {
                        run_synthesis(engine_ref, job, cache, offline, &cancelled, events, tracker_ref);
                    }
                    QueuedWork::Batch(batch) => {
                        run_batch(engine_ref, batch, cache, offline, &cancelled, events, tracker_ref);
                    }
                    QueuedWork::Play(play) => {
                        run_play(play, &cancelled, tracker_ref);
                    }
                }
            });
            while !worker.is_finished() {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(msg) => handle(msg, &control, &mut queue, &opts, events, &mut counter),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        });

        if let Ok(mut c) = control.lock() {
            c.active = None;
            c.cancelled.remove(&id);
        }
    }

    stop_watcher.store(true, Ordering::Release);
    drop(engine);
    let _ = fs::remove_file(&server_file);
    events.emit("stopped", None, None, json!({}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_worker_control_lines() {
        assert!(matches!(
            parse_line(r#"{"protocol":1,"operation":"cancel","job_id":"j-1"}"#),
            Ok(Message::Cancel(id)) if id == "j-1"
        ));
        assert!(matches!(
            parse_line(r#"{"protocol":1,"operation":"shutdown"}"#),
            Ok(Message::Shutdown(_))
        ));
        assert!(matches!(
            parse_line(r#"{"protocol":1,"operation":"ping","token":"abc"}"#),
            Ok(Message::Ping(Some(_)))
        ));
        assert_eq!(
            parse_line(r#"{"protocol":2,"operation":"ping"}"#)
                .err()
                .unwrap()
                .code,
            Code::ProtocolMismatch
        );
        assert_eq!(
            parse_line(r#"{"protocol":1,"operation":"cancel","job_id":"../evil"}"#)
                .err()
                .unwrap()
                .code,
            Code::InvalidArgument
        );
    }

    #[test]
    fn bounded_queue_and_queued_cancellation() {
        let dir = std::env::temp_dir().join(format!("st-serve-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("jobs")).unwrap();
        let opts = Options {
            state_dir: dir.clone(),
            cache_folder: dir.join("cache"),
            offline: true,
            default_model: crate::model::DEFAULT_MODEL_ID.to_string(),
            default_device: DeviceKind::Cpu,
            default_quantization: "fp32".to_string(),
            default_threads: 0,
        };
        let events = Events::quiet(crate::protocol::LogLevel::Error);
        let control = Arc::new(Mutex::new(Control::default()));
        let mut queue = VecDeque::new();
        let mut counter = 0;
        let submit = |id: &str| {
            Message::Synthesize(json!({
                "protocol": 1,
                "operation": "synthesize",
                "job_id": id,
                "text": "Hello",
                "output": {"mode": "device"}
            }))
        };
        for i in 0..=MAX_QUEUE {
            handle(submit(&format!("j{i}")), &control, &mut queue, &opts, &events, &mut counter);
        }
        assert_eq!(queue.len(), MAX_QUEUE);
        let overflow: Value = serde_json::from_str(
            &fs::read_to_string(dir.join(format!("jobs/j{MAX_QUEUE}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(overflow["error"]["code"], "queue_full");

        handle(Message::Cancel("j2".into()), &control, &mut queue, &opts, &events, &mut counter);
        assert_eq!(queue.len(), MAX_QUEUE - 1);
        let cancelled: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("jobs/j2.json")).unwrap()).unwrap();
        assert_eq!(cancelled["state"], "cancelled");

        handle(Message::Shutdown("requested"), &control, &mut queue, &opts, &events, &mut counter);
        assert!(queue.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
