//! Job lifecycle tracking, atomic status persistence, synthesis/batch/play execution.

use crate::audio::PcmDistributor;
use crate::engine::{chunk_text, process_expression_tags, Engine, EngineKey};
use crate::model::resolve_model_dir;
use crate::protocol::{now_ms, Code, Events, Failure};
use crate::request::{BatchJob, PlayJob, SynthesisJob};
use crate::voice::resolve_voice;
use crate::wav::read_wav_mono_f32;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Queued,
    Initializing,
    LoadingModel,
    Running,
    Playing,
    Completed,
    Cancelled,
    Failed,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Queued => "queued",
            State::Initializing => "initializing",
            State::LoadingModel => "loading_model",
            State::Running => "running",
            State::Playing => "playing",
            State::Completed => "completed",
            State::Cancelled => "cancelled",
            State::Failed => "failed",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, State::Completed | State::Cancelled | State::Failed)
    }

    fn rank(self) -> u8 {
        match self {
            State::Queued => 0,
            State::Initializing => 1,
            State::LoadingModel => 2,
            State::Running => 3,
            State::Playing => 4,
            State::Completed | State::Cancelled | State::Failed => 5,
        }
    }
}

pub fn write_atomic_json(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let text = serde_json::to_string(value).map_err(|e| e.to_string())?;
    fs::write(&tmp, text + "\n").map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        e.to_string()
    })
}

pub struct Tracker<'a> {
    events: &'a Events,
    pub job_id: String,
    pub request_id: Option<String>,
    status_file: Option<PathBuf>,
    state: State,
    stage: String,
    started_at: u64,
    started_instant: Instant,
    pub first_audio_ms: Option<u64>,
    pub audio_duration_ms: u64,
    pub chunks_done: usize,
    pub chunks_total: usize,
    pub output_file: Option<String>,
    pub device_id: Option<String>,
    result: Option<Value>,
    error: Option<Value>,
}

impl<'a> Tracker<'a> {
    pub fn new(
        events: &'a Events,
        job_id: impl Into<String>,
        request_id: Option<String>,
        status_file: Option<PathBuf>,
    ) -> Self {
        let job_id = job_id.into();
        let tracker = Self {
            events,
            job_id,
            request_id,
            status_file,
            state: State::Queued,
            stage: "queued".to_string(),
            started_at: now_ms(),
            started_instant: Instant::now(),
            first_audio_ms: None,
            audio_duration_ms: 0,
            chunks_done: 0,
            chunks_total: 0,
            output_file: None,
            device_id: None,
            result: None,
            error: None,
        };
        tracker.persist();
        tracker
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.started_instant.elapsed().as_millis() as u64
    }

    pub fn status(&self) -> Value {
        json!({
            "protocol": 1,
            "job_id": self.job_id,
            "request_id": self.request_id,
            "state": self.state.as_str(),
            "stage": self.stage,
            "finished": self.state.is_terminal(),
            "started_at": self.started_at,
            "elapsed_ms": self.elapsed_ms(),
            "first_audio_ms": self.first_audio_ms,
            "audio_duration_ms": self.audio_duration_ms,
            "chunks_done": self.chunks_done,
            "chunks_total": self.chunks_total,
            "output_file": self.output_file,
            "device_id": self.device_id,
            "result": self.result,
            "error": self.error,
        })
    }

    fn persist(&self) {
        if let Some(path) = &self.status_file {
            let _ = write_atomic_json(path, &self.status());
        }
    }

    pub fn event(&mut self, name: &str, next_state: Option<State>, fields: Value) {
        if self.state.is_terminal() {
            return;
        }
        if let Some(ns) = next_state {
            if ns.rank() >= self.state.rank() && !ns.is_terminal() {
                self.state = ns;
            }
        }
        self.stage = name.to_string();
        self.events.emit(
            name,
            Some(&self.job_id),
            self.request_id.as_deref(),
            fields,
        );
        self.persist();
    }

    pub fn warning(&self, message: &str, code: &str) {
        self.events.emit(
            "warning",
            Some(&self.job_id),
            self.request_id.as_deref(),
            json!({"code": code, "message": message}),
        );
    }

    pub fn complete(&mut self, result: Value) {
        if self.state.is_terminal() {
            return;
        }
        self.state = State::Completed;
        self.stage = "completed".to_string();
        self.result = Some(result.clone());
        self.events.emit(
            "completed",
            Some(&self.job_id),
            self.request_id.as_deref(),
            result,
        );
        self.persist();
    }

    pub fn fail(&mut self, failure: &Failure) {
        if self.state.is_terminal() {
            return;
        }
        let cancelled = failure.code == Code::Cancelled;
        self.state = if cancelled {
            State::Cancelled
        } else {
            State::Failed
        };
        self.stage = self.state.as_str().to_string();
        let err_json = failure.to_json();
        self.error = Some(err_json.clone());
        if cancelled {
            self.events.emit(
                "cancelled",
                Some(&self.job_id),
                self.request_id.as_deref(),
                json!({"reason": failure.message, "output_file": self.output_file}),
            );
        } else {
            self.events.emit(
                "error",
                Some(&self.job_id),
                self.request_id.as_deref(),
                json!({"error": err_json}),
            );
        }
        self.persist();
    }
}

fn ensure_engine<'a>(
    engine_slot: &'a mut Option<Engine>,
    job_model: &str,
    quantization: &str,
    device: crate::engine::DeviceKind,
    threads: usize,
    cache_folder: &Path,
    offline: bool,
    events: &Events,
    tracker: &mut Tracker,
) -> Result<&'a mut Engine, Failure> {
    let model_dir = resolve_model_dir(
        Some(job_model),
        cache_folder,
        offline,
        Some(events),
        Some(&tracker.job_id),
    )?;
    let desired = EngineKey {
        model_dir: model_dir.clone(),
        quantization: quantization.to_string(),
        device,
        threads,
    };

    let needs_load = match engine_slot.as_ref() {
        Some(existing) => existing.key != desired,
        None => true,
    };
    if needs_load {
        *engine_slot = None;
        let t0 = Instant::now();
        tracker.event(
            "loading_model",
            Some(State::LoadingModel),
            json!({"model": job_model}),
        );
        let loaded = Engine::load(desired)?;
        let load_ms = t0.elapsed().as_millis() as u64;
        if let Some(warn) = &loaded.fallback_warning {
            tracker.warning(warn, "accelerator_fallback");
        }
        tracker.event(
            "model_loaded",
            Some(State::LoadingModel),
            json!({
                "model": job_model,
                "ms": load_ms,
                "execution_provider": loaded.execution_provider,
                "sampleRate": loaded.sample_rate(),
            }),
        );
        *engine_slot = Some(loaded);
    }
    Ok(engine_slot.as_mut().unwrap())
}

pub fn run_synthesis(
    engine_slot: &mut Option<Engine>,
    job: &SynthesisJob,
    cache_folder: &Path,
    offline: bool,
    cancelled: &dyn Fn() -> bool,
    events: &Events,
    tracker: &mut Tracker,
) {
    let timeout = Duration::from_secs(job.timeout_secs);
    let deadline = Instant::now() + timeout;
    let check_cancel_or_timeout = || -> Result<(), Failure> {
        if cancelled() {
            return Err(Failure::new(Code::Cancelled, "job cancelled"));
        }
        if Instant::now() >= deadline {
            return Err(Failure::new(
                Code::Timeout,
                format!("job exceeded timeout of {} seconds", job.timeout_secs),
            ));
        }
        Ok(())
    };

    tracker.event(
        "initializing",
        Some(State::Initializing),
        json!({"mode": job.mode.as_str()}),
    );
    if let Err(f) = check_cancel_or_timeout() {
        tracker.fail(&f);
        return;
    }

    let engine = match ensure_engine(
        engine_slot,
        &job.model,
        &job.quantization,
        job.device,
        job.threads,
        cache_folder,
        offline,
        events,
        tracker,
    ) {
        Ok(e) => e,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };

    let resolved_voice = match resolve_voice(&job.voice, &engine.key.model_dir, cache_folder) {
        Ok(v) => v,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };
    tracker.event(
        "voice_style_loaded",
        None,
        json!({
            "voice": resolved_voice.name,
            "kind": resolved_voice.kind,
            "path": resolved_voice.path,
        }),
    );

    let (processed_text, tag_warnings) = process_expression_tags(&job.text, job.tags);
    for w in tag_warnings {
        tracker.warning(&w, "unknown_expression_tag");
    }
    if processed_text.trim().is_empty() {
        tracker.fail(&Failure::new(
            Code::EmptyText,
            "text is empty after stripping expression tags",
        ));
        return;
    }

    let chunks = if job.chunking {
        chunk_text(&processed_text, &job.language, job.max_chunk_length)
    } else {
        vec![processed_text]
    };
    if chunks.is_empty() {
        tracker.fail(&Failure::new(Code::EmptyText, "no synthesizable text chunks"));
        return;
    }
    tracker.chunks_total = chunks.len();

    let model_sr = engine.sample_rate();
    let wav_dest = job.output_file.as_deref().map(|p| {
        (
            p,
            job.output_sample_rate,
            job.overwrite,
            job.create_folders,
        )
    });
    let dev_spec = if job.mode.plays() {
        Some(job.output_device.as_str())
    } else {
        None
    };

    let mut distributor = match PcmDistributor::new(model_sr, wav_dest, dev_spec) {
        Ok(d) => d,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };
    if let Some(pb) = &distributor.playback {
        tracker.device_id = Some(pb.device_id.clone());
    }

    let synth_started = Instant::now();
    tracker.event(
        "synthesis_started",
        Some(State::Running),
        json!({
            "chunks": chunks.len(),
            "language": job.language,
            "voice": resolved_voice.name,
            "rate": job.rate,
            "steps": job.steps,
            "execution_provider": engine.execution_provider,
        }),
    );

    let silence_len = (job.silence_duration * model_sr as f64) as usize;
    let silence = if silence_len > 0 {
        vec![0.0f32; silence_len]
    } else {
        Vec::new()
    };
    let mut announced_playing = false;
    let mut chunk_timings_ms = Vec::with_capacity(chunks.len());

    let outcome: Result<(), Failure> = (|| {
        for (idx, chunk) in chunks.iter().enumerate() {
            check_cancel_or_timeout()?;
            let c_start = Instant::now();
            let cancel_flag = || cancelled() || Instant::now() >= deadline;
            let (mut items, _) = engine.infer_batch(
                std::slice::from_ref(chunk),
                std::slice::from_ref(&job.language),
                &resolved_voice.style,
                job.steps,
                job.rate as f32,
                job.seed.map(|s| s.wrapping_add(idx as u64)),
                &cancel_flag,
            )?;
            let pcm = items.swap_remove(0);
            let chunk_ms = c_start.elapsed().as_millis() as u64;
            chunk_timings_ms.push(chunk_ms);

            if idx == 0 && tracker.first_audio_ms.is_none() {
                let ttfa = tracker.elapsed_ms();
                tracker.first_audio_ms = Some(ttfa);
                tracker.event(
                    "first_audio",
                    Some(State::Running),
                    json!({
                        "ms": ttfa,
                        "chunk": 1,
                        "sampleRate": model_sr,
                        "samples": pcm.len(),
                    }),
                );
            }

            let started_playing = distributor.push(&pcm, &cancel_flag)?;
            if idx + 1 < chunks.len() && !silence.is_empty() {
                let sp2 = distributor.push(&silence, &cancel_flag)?;
                if sp2 && !announced_playing {
                    announced_playing = true;
                    if let Some(pb) = &distributor.playback {
                        tracker.event(
                            "playing",
                            Some(State::Playing),
                            json!({"device_id": pb.device_id, "device_name": pb.device_name}),
                        );
                    }
                }
            }
            if started_playing && !announced_playing {
                announced_playing = true;
                if let Some(pb) = &distributor.playback {
                    tracker.event(
                        "playing",
                        Some(State::Playing),
                        json!({"device_id": pb.device_id, "device_name": pb.device_name}),
                    );
                }
            }

            tracker.chunks_done = idx + 1;
            tracker.audio_duration_ms = (distributor.canonical_duration_sec() * 1000.0) as u64;
            tracker.event(
                "progress",
                None,
                json!({
                    "chunk": idx + 1,
                    "chunks": chunks.len(),
                    "chunk_ms": chunk_ms,
                    "audio_duration_ms": tracker.audio_duration_ms,
                }),
            );
        }
        Ok(())
    })();

    let synthesis_ms = synth_started.elapsed().as_millis() as u64;

    if let Err(f) = outcome {
        tracker.output_file = distributor.abandon(job.partial_file_policy);
        let mapped = if f.code == Code::Cancelled && Instant::now() >= deadline && !cancelled() {
            Failure::new(
                Code::Timeout,
                format!("job exceeded timeout of {} seconds", job.timeout_secs),
            )
        } else {
            f
        };
        tracker.fail(&mapped);
        return;
    }

    if distributor.playback.is_some() && !announced_playing && distributor.canonical_samples() > 0 {
        if let Some(pb) = &distributor.playback {
            tracker.event(
                "playing",
                Some(State::Playing),
                json!({"device_id": pb.device_id, "device_name": pb.device_name}),
            );
        }
    }

    let canonical_samples = distributor.canonical_samples();
    let canonical_duration = distributor.canonical_duration_sec();
    let cancel_drain = || cancelled() || Instant::now() >= deadline;
    let (file_info, device_info) = match distributor.finish(&cancel_drain) {
        Ok(res) => res,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };

    let mut result = Map::new();
    result.insert("mode".into(), json!(job.mode.as_str()));
    if let Some((path, out_samples, out_sr)) = file_info {
        tracker.output_file = Some(path.clone());
        result.insert("file".into(), json!(path.clone()));
        result.insert("output_file".into(), json!(path));
        result.insert("sampleRate".into(), json!(out_sr));
        result.insert("sample_rate".into(), json!(out_sr));
        result.insert("samples".into(), json!(out_samples));
        result.insert("encoding".into(), json!("pcm_s16le"));
    } else {
        result.insert("file".into(), Value::Null);
        result.insert("output_file".into(), Value::Null);
        result.insert("sampleRate".into(), json!(model_sr));
        result.insert("sample_rate".into(), json!(model_sr));
        result.insert("samples".into(), json!(canonical_samples));
        result.insert("encoding".into(), Value::Null);
    }
    let rtf = if canonical_duration > 0.0 {
        (synthesis_ms as f64 / 1000.0) / canonical_duration
    } else {
        0.0
    };
    result.insert("channels".into(), json!(1));
    result.insert("duration".into(), json!((canonical_duration * 1000.0).round() / 1000.0));
    result.insert("duration_ms".into(), json!((canonical_duration * 1000.0) as u64));
    result.insert("chunks".into(), json!(chunks.len()));
    result.insert("chunk_timings_ms".into(), json!(chunk_timings_ms));
    result.insert("synthesis_ms".into(), json!(synthesis_ms));
    result.insert("first_audio_ms".into(), json!(tracker.first_audio_ms));
    result.insert("rtf".into(), json!((rtf * 1000.0).round() / 1000.0));
    result.insert("model".into(), json!(job.model));
    result.insert("voice".into(), json!(resolved_voice.name));
    result.insert("language".into(), json!(job.language));
    result.insert("rate".into(), json!(job.rate));
    result.insert("steps".into(), json!(job.steps));
    result.insert("execution_provider".into(), json!(engine.execution_provider));
    if let Some((dev_id, dev_name, dev_ch, underruns)) = device_info {
        result.insert("device_id".into(), json!(dev_id));
        result.insert("device_name".into(), json!(dev_name));
        result.insert("device_channels".into(), json!(dev_ch));
        result.insert("underruns".into(), json!(underruns));
    } else {
        result.insert("device_id".into(), Value::Null);
        result.insert("underruns".into(), json!(0));
    }

    tracker.complete(Value::Object(result));
}

pub fn run_batch(
    engine_slot: &mut Option<Engine>,
    batch: &BatchJob,
    cache_folder: &Path,
    offline: bool,
    cancelled: &dyn Fn() -> bool,
    events: &Events,
    tracker: &mut Tracker,
) {
    let deadline = Instant::now() + Duration::from_secs(batch.timeout_secs);
    tracker.chunks_total = batch.items.len();
    tracker.event(
        "initializing",
        Some(State::Initializing),
        json!({"operation": "synthesize-batch", "items": batch.items.len()}),
    );

    let engine = match ensure_engine(
        engine_slot,
        &batch.model,
        &batch.quantization,
        batch.device,
        batch.threads,
        cache_folder,
        offline,
        events,
        tracker,
    ) {
        Ok(e) => e,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };

    tracker.event(
        "synthesis_started",
        Some(State::Running),
        json!({
            "operation": "synthesize-batch",
            "items": batch.items.len(),
            "execution_provider": engine.execution_provider,
        }),
    );

    let model_sr = engine.sample_rate();
    let mut item_results = Vec::with_capacity(batch.items.len());
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let batch_start = Instant::now();

    for item in &batch.items {
        if cancelled() {
            tracker.fail(&Failure::new(Code::Cancelled, "batch job cancelled"));
            return;
        }
        if Instant::now() >= deadline {
            tracker.fail(&Failure::new(
                Code::Timeout,
                format!("batch exceeded timeout of {} seconds", batch.timeout_secs),
            ));
            return;
        }

        let item_outcome: Result<Value, Failure> = (|| {
            let resolved_voice =
                resolve_voice(&item.voice, &engine.key.model_dir, cache_folder)?;
            let (processed, warnings) = process_expression_tags(&item.text, item.tags);
            for w in warnings {
                tracker.warning(&w, "unknown_expression_tag");
            }
            if processed.trim().is_empty() {
                return Err(Failure::new(
                    Code::EmptyText,
                    format!("batch item {} text is empty after tag stripping", item.index),
                ));
            }
            let chunks = if item.chunking {
                chunk_text(&processed, &item.language, item.max_chunk_length)
            } else {
                vec![processed]
            };
            let mut dist = PcmDistributor::new(
                model_sr,
                Some((
                    &item.output_file,
                    item.output_sample_rate,
                    item.overwrite,
                    item.create_folders,
                )),
                None,
            )?;
            let silence_len = (item.silence_duration * model_sr as f64) as usize;
            let silence = vec![0.0f32; silence_len];
            let cancel_flag = || cancelled() || Instant::now() >= deadline;

            for (c_idx, chunk) in chunks.iter().enumerate() {
                let (mut pcm_vec, _) = match engine.infer_batch(
                    std::slice::from_ref(chunk),
                    std::slice::from_ref(&item.language),
                    &resolved_voice.style,
                    item.steps,
                    item.rate as f32,
                    item.seed.map(|s| s.wrapping_add(c_idx as u64)),
                    &cancel_flag,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        dist.abandon(item.partial_file_policy);
                        return Err(e);
                    }
                };
                let pcm = pcm_vec.swap_remove(0);
                if item.index == 0 && c_idx == 0 && tracker.first_audio_ms.is_none() {
                    let ttfa = tracker.elapsed_ms();
                    tracker.first_audio_ms = Some(ttfa);
                    tracker.event(
                        "first_audio",
                        Some(State::Running),
                        json!({"ms": ttfa, "item": 0, "chunk": 1, "sampleRate": model_sr, "samples": pcm.len()}),
                    );
                }
                if let Err(e) = dist.push(&pcm, &cancel_flag) {
                    dist.abandon(item.partial_file_policy);
                    return Err(e);
                }
                if c_idx + 1 < chunks.len() && !silence.is_empty() {
                    if let Err(e) = dist.push(&silence, &cancel_flag) {
                        dist.abandon(item.partial_file_policy);
                        return Err(e);
                    }
                }
            }

            let dur = dist.canonical_duration_sec();
            let (file_info, _) = match dist.finish(&cancel_flag) {
                Ok(r) => r,
                Err(e) => return Err(e),
            };
            let (file_path, out_samples, out_sr) = file_info.unwrap();
            Ok(json!({
                "index": item.index,
                "ok": true,
                "file": file_path,
                "language": item.language,
                "voice": resolved_voice.name,
                "sampleRate": out_sr,
                "samples": out_samples,
                "duration": (dur * 1000.0).round() / 1000.0,
                "chunks": chunks.len(),
                "error": null,
            }))
        })();

        match item_outcome {
            Ok(v) => {
                succeeded += 1;
                item_results.push(v);
            }
            Err(f) => {
                if f.code == Code::Cancelled {
                    tracker.fail(&f);
                    return;
                }
                failed += 1;
                item_results.push(json!({
                    "index": item.index,
                    "ok": false,
                    "file": item.output_file.display().to_string(),
                    "error": f.to_json(),
                }));
            }
        }

        tracker.chunks_done = item.index + 1;
        tracker.event(
            "progress",
            None,
            json!({
                "item": item.index + 1,
                "items": batch.items.len(),
                "succeeded": succeeded,
                "failed": failed,
            }),
        );
    }

    tracker.complete(json!({
        "operation": "synthesize-batch",
        "total": batch.items.len(),
        "succeeded": succeeded,
        "failed": failed,
        "synthesis_ms": batch_start.elapsed().as_millis() as u64,
        "items": item_results,
    }));
}

/// Play an existing WAV file through CPAL without invoking TTS inference.
pub fn run_play(
    job: &PlayJob,
    cancelled: &dyn Fn() -> bool,
    tracker: &mut Tracker,
) {
    let deadline = Instant::now() + Duration::from_secs(job.timeout_secs);
    tracker.event(
        "initializing",
        Some(State::Initializing),
        json!({"operation": "play", "file": job.file.display().to_string()}),
    );

    let (samples, sr) = match read_wav_mono_f32(&job.file) {
        Ok(res) => res,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };

    let mut dist = match PcmDistributor::new(sr, None, Some(&job.output_device)) {
        Ok(d) => d,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };
    if let Some(pb) = &dist.playback {
        tracker.device_id = Some(pb.device_id.clone());
        tracker.event(
            "playing",
            Some(State::Playing),
            json!({
                "device_id": pb.device_id,
                "device_name": pb.device_name,
                "sampleRate": sr,
                "samples": samples.len(),
            }),
        );
    }

    let cancel_flag = || cancelled() || Instant::now() >= deadline;
    let chunk_size = (sr as usize / 10).max(1024);
    for chunk in samples.chunks(chunk_size) {
        if let Err(f) = dist.push(chunk, &cancel_flag) {
            dist.abandon(crate::wav::PartialFilePolicy::Delete);
            tracker.fail(&f);
            return;
        }
    }

    let duration = dist.canonical_duration_sec();
    let total_samples = dist.canonical_samples();
    let (_, dev_info) = match dist.finish(&cancel_flag) {
        Ok(r) => r,
        Err(f) => {
            tracker.fail(&f);
            return;
        }
    };
    let (dev_id, dev_name, dev_ch, underruns) = dev_info.unwrap_or_default();
    tracker.complete(json!({
        "mode": "device",
        "file": job.file.display().to_string(),
        "sampleRate": sr,
        "channels": 1,
        "samples": total_samples,
        "duration": (duration * 1000.0).round() / 1000.0,
        "device_id": dev_id,
        "device_name": dev_name,
        "device_channels": dev_ch,
        "underruns": underruns,
    }));
}
