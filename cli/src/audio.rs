//! CPAL audio output, bounded playback ring, back-pressure handling, and PCM distribution.
//!
//! One canonical 44.1 kHz mono `f32` PCM stream is routed by `PcmDistributor` to `WavSink`
//! and/or `Playback`, ensuring `file`, `device`, and `both` modes synthesize exactly once
//! and emit identical generated audio.

use crate::protocol::{Code, Failure};
use crate::wav::{MonoResampler, PartialFilePolicy, WavSink};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const RING_SECONDS: f64 = 2.0;
pub const STALL_TIMEOUT: Duration = Duration::from_secs(5);

fn device_id(device: &cpal::Device) -> Option<String> {
    device.id().ok().map(|id| id.to_string())
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "unknown".into())
}

pub fn list_devices() -> Result<Value, Failure> {
    let host = cpal::default_host();
    let default = host.default_output_device().as_ref().and_then(device_id);
    let devices = host
        .output_devices()
        .map_err(|e| Failure::new(Code::DeviceError, format!("cannot enumerate output devices: {e}")))?;
    let mut list = Vec::new();
    for device in devices {
        let Some(id) = device_id(&device) else {
            continue;
        };
        let mut entry = json!({
            "id": id,
            "name": device_name(&device),
            "is_default": default.as_deref() == Some(id.as_str()),
        });
        if let Ok(config) = device.default_output_config() {
            entry["channels"] = json!(config.channels());
            entry["sample_rate"] = json!(config.sample_rate());
            entry["sample_format"] = json!(config.sample_format().to_string());
        }
        list.push(entry);
    }
    Ok(json!({
        "protocol": 1,
        "host": host.id().name(),
        "default": default,
        "devices": list,
    }))
}

pub fn open_device(spec: &str) -> Result<cpal::Device, Failure> {
    let host = cpal::default_host();
    if spec.is_empty() || spec == "default" {
        return host
            .default_output_device()
            .ok_or_else(|| Failure::new(Code::DeviceNotFound, "no default audio output device").with("device", spec));
    }
    if let Ok(id) = spec.parse::<cpal::DeviceId>() {
        if let Some(dev) = host.device_by_id(&id) {
            return Ok(dev);
        }
    }
    if let Ok(devices) = host.output_devices() {
        for dev in devices {
            if device_name(&dev) == spec || device_id(&dev).as_deref() == Some(spec) {
                return Ok(dev);
            }
        }
    }
    Err(Failure::new(
        Code::DeviceNotFound,
        format!("audio output device '{spec}' is not available"),
    )
    .with("field", "output.device")
    .with("value", spec))
}

struct Shared {
    played: AtomicU64,
    underruns: AtomicU64,
    feeding: AtomicBool,
    error: Mutex<Option<String>>,
}

pub struct Playback {
    stream: Option<cpal::Stream>,
    prod: HeapProd<f32>,
    resampler: Option<MonoResampler>,
    shared: Arc<Shared>,
    pub device_id: String,
    pub device_name: String,
    #[allow(dead_code)]
    pub device_rate: u32,
    pub channels: u16,
    capacity: usize,
}

fn fill_callback<T: SizedSample + FromSample<f32>>(
    data: &mut [T],
    channels: usize,
    cons: &mut HeapCons<f32>,
    shared: &Shared,
) {
    let mut starved = false;
    let mut taken = 0u64;
    for frame in data.chunks_mut(channels) {
        let value = match cons.try_pop() {
            Some(s) => {
                taken += 1;
                s
            }
            None => {
                starved = true;
                0.0
            }
        };
        let converted = T::from_sample(value);
        for slot in frame.iter_mut() {
            *slot = converted;
        }
    }
    if taken > 0 {
        shared.played.fetch_add(taken, Ordering::Release);
    }
    if starved && shared.feeding.load(Ordering::Acquire) && shared.played.load(Ordering::Acquire) > 0 {
        shared.underruns.fetch_add(1, Ordering::Relaxed);
    }
}

fn build_stream<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut cons: HeapCons<f32>,
    shared: Arc<Shared>,
) -> Result<cpal::Stream, Failure> {
    let channels = config.channels as usize;
    let err_shared = shared.clone();
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| fill_callback(data, channels, &mut cons, &shared),
            move |err| {
                if let Ok(mut guard) = err_shared.error.lock() {
                    *guard = Some(err.to_string());
                }
            },
            None,
        )
        .map_err(|e| Failure::new(Code::DeviceError, format!("cannot open output stream: {e}")))
}

impl Playback {
    pub fn start(spec: &str, input_rate: u32) -> Result<Self, Failure> {
        let device = open_device(spec)?;
        let dev_id = device_id(&device).unwrap_or_else(|| spec.to_string());
        let dev_name = device_name(&device);
        let default_cfg = device
            .default_output_config()
            .map_err(|e| Failure::new(Code::DeviceError, format!("cannot read output device config: {e}")))?;
        let device_rate = default_cfg.sample_rate();
        let channels = default_cfg.channels();
        let sample_format = default_cfg.sample_format();
        let stream_cfg: cpal::StreamConfig = default_cfg.into();

        let resampler = MonoResampler::new(input_rate, device_rate)?;
        let capacity = ((device_rate as f64) * RING_SECONDS).max(4096.0) as usize;
        let rb = HeapRb::<f32>::new(capacity);
        let (prod, cons) = rb.split();
        let shared = Arc::new(Shared {
            played: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            feeding: AtomicBool::new(true),
            error: Mutex::new(None),
        });

        let stream = match sample_format {
            cpal::SampleFormat::F32 => build_stream::<f32>(&device, stream_cfg, cons, shared.clone())?,
            cpal::SampleFormat::I16 => build_stream::<i16>(&device, stream_cfg, cons, shared.clone())?,
            cpal::SampleFormat::U16 => build_stream::<u16>(&device, stream_cfg, cons, shared.clone())?,
            other => {
                return Err(Failure::new(
                    Code::DeviceError,
                    format!("unsupported device sample format: {other}"),
                ));
            }
        };
        stream
            .play()
            .map_err(|e| Failure::new(Code::DeviceError, format!("cannot start playback stream: {e}")))?;

        Ok(Self {
            stream: Some(stream),
            prod,
            resampler,
            shared,
            device_id: dev_id,
            device_name: dev_name,
            device_rate,
            channels,
            capacity,
        })
    }

    pub fn played_samples(&self) -> u64 {
        self.shared.played.load(Ordering::Acquire)
    }

    pub fn underruns(&self) -> u64 {
        self.shared.underruns.load(Ordering::Acquire)
    }

    fn check_error(&self) -> Result<(), Failure> {
        if let Ok(guard) = self.shared.error.lock() {
            if let Some(msg) = guard.as_ref() {
                return Err(Failure::new(Code::DeviceError, format!("audio device stream error: {msg}")));
            }
        }
        Ok(())
    }

    fn push_device_samples(&mut self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<(), Failure> {
        let mut offset = 0;
        let mut last_played = self.played_samples();
        let mut stall_since = Instant::now();

        while offset < samples.len() {
            if cancelled() {
                return Err(Failure::new(Code::Cancelled, "playback cancelled"));
            }
            self.check_error()?;
            let pushed = self.prod.push_slice(&samples[offset..]);
            offset += pushed;
            if offset >= samples.len() {
                break;
            }
            let now_played = self.played_samples();
            if now_played != last_played {
                last_played = now_played;
                stall_since = Instant::now();
            } else if stall_since.elapsed() >= STALL_TIMEOUT {
                return Err(Failure::new(
                    Code::AudioBackpressure,
                    "audio playback queue remained blocked past back-pressure timeout",
                )
                .with("capacity_samples", self.capacity));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }

    pub fn push(&mut self, pcm: &[f32], cancelled: &dyn Fn() -> bool) -> Result<(), Failure> {
        if pcm.is_empty() {
            return Ok(());
        }
        let converted;
        let to_push = if let Some(resampler) = self.resampler.as_mut() {
            converted = resampler.push(pcm)?;
            &converted[..]
        } else {
            pcm
        };
        self.push_device_samples(to_push, cancelled)
    }

    pub fn drain(&mut self, cancelled: &dyn Fn() -> bool) -> Result<(), Failure> {
        if let Some(resampler) = self.resampler.as_mut() {
            let tail = resampler.finish()?;
            if !tail.is_empty() {
                self.push_device_samples(&tail, cancelled)?;
            }
        }
        self.shared.feeding.store(false, Ordering::Release);
        let mut last_played = self.played_samples();
        let mut stall_since = Instant::now();
        while !self.prod.is_empty() {
            if cancelled() {
                return Err(Failure::new(Code::Cancelled, "playback cancelled"));
            }
            self.check_error()?;
            let now_played = self.played_samples();
            if now_played != last_played {
                last_played = now_played;
                stall_since = Instant::now();
            } else if stall_since.elapsed() >= STALL_TIMEOUT {
                return Err(Failure::new(
                    Code::AudioBackpressure,
                    "audio playback stalled while draining",
                ));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // Allow the final buffered hardware frame (~20ms) to play out cleanly.
        std::thread::sleep(Duration::from_millis(40));
        Ok(())
    }

    pub fn stop(&mut self) {
        self.shared.feeding.store(false, Ordering::Release);
        self.stream.take();
    }
}

/// Distributes one canonical mono PCM stream to WAV file and/or CPAL playback.
pub struct PcmDistributor {
    pub wav: Option<WavSink>,
    pub playback: Option<Playback>,
    canonical_samples: u64,
    input_rate: u32,
}

impl PcmDistributor {
    pub fn new(
        input_rate: u32,
        wav_dest: Option<(&Path, u32, bool, bool)>,
        device_spec: Option<&str>,
    ) -> Result<Self, Failure> {
        let wav = match wav_dest {
            Some((path, out_rate, overwrite, create_folders)) => {
                Some(WavSink::create(path, input_rate, out_rate, overwrite, create_folders)?)
            }
            None => None,
        };
        let playback = match device_spec {
            Some(spec) => Some(Playback::start(spec, input_rate)?),
            None => None,
        };
        Ok(Self {
            wav,
            playback,
            canonical_samples: 0,
            input_rate,
        })
    }

    pub fn push(&mut self, pcm: &[f32], cancelled: &dyn Fn() -> bool) -> Result<bool, Failure> {
        if pcm.is_empty() {
            return Ok(false);
        }
        if let Some(wav) = self.wav.as_mut() {
            wav.write(pcm)?;
        }
        let mut started_playing = false;
        if let Some(pb) = self.playback.as_mut() {
            pb.push(pcm, cancelled)?;
            started_playing = pb.played_samples() > 0;
        }
        self.canonical_samples += pcm.len() as u64;
        Ok(started_playing)
    }

    pub fn canonical_samples(&self) -> u64 {
        self.canonical_samples
    }

    pub fn canonical_duration_sec(&self) -> f64 {
        self.canonical_samples as f64 / self.input_rate.max(1) as f64
    }

    pub fn finish(
        mut self,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<(String, u64, u32)>, Option<(String, String, u16, u64)>), Failure> {
        let mut device_info = None;
        if let Some(mut pb) = self.playback.take() {
            if let Err(e) = pb.drain(cancelled) {
                pb.stop();
                return Err(e);
            }
            device_info = Some((
                pb.device_id.clone(),
                pb.device_name.clone(),
                pb.channels,
                pb.underruns(),
            ));
            pb.stop();
        }
        let file_info = if let Some(wav) = self.wav.take() {
            let out_sr = wav.output_sample_rate();
            let (path, out_samples) = wav.finish()?;
            Some((path.to_string_lossy().into_owned(), out_samples, out_sr))
        } else {
            None
        };
        Ok((file_info, device_info))
    }

    pub fn abandon(mut self, policy: PartialFilePolicy) -> Option<String> {
        if let Some(mut pb) = self.playback.take() {
            pb.stop();
        }
        self.wav
            .take()
            .and_then(|w| w.abandon(policy))
            .map(|p| p.to_string_lossy().into_owned())
    }
}
