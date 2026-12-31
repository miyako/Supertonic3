//! Streaming PCM16 WAV writer with atomic rename, partial-file policy, resampling, and WAV reader.

use crate::protocol::{Code, Failure};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialFilePolicy {
    Delete,
    Keep,
}

impl PartialFilePolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            PartialFilePolicy::Delete => "delete",
            PartialFilePolicy::Keep => "keep",
        }
    }
}

pub fn to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0, 1.0);
    (clamped * 32767.0).round() as i16
}

fn file_error(path: &Path, message: impl Into<String>) -> Failure {
    Failure::new(Code::OutputFileError, message).with("file", path.display().to_string())
}

/// Shared mono `f32` resampler (`rubato::SincFixedIn`) used once per output branch.
pub struct MonoResampler {
    inner: SincFixedIn<f32>,
    chunk_size: usize,
    pending: Vec<f32>,
}

impl MonoResampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Result<Option<Self>, Failure> {
        if from_rate == to_rate {
            return Ok(None);
        }
        let ratio = to_rate as f64 / from_rate as f64;
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let chunk_size = 1024;
        let inner = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1).map_err(|e| {
            Failure::new(
                Code::UnsupportedFormat,
                format!("cannot initialize resampler {from_rate} -> {to_rate} Hz: {e}"),
            )
        })?;
        Ok(Some(Self {
            inner,
            chunk_size,
            pending: Vec::with_capacity(chunk_size * 2),
        }))
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>, Failure> {
        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.pending.len() >= self.chunk_size {
            let block: Vec<f32> = self.pending.drain(..self.chunk_size).collect();
            let res = self.inner.process(&[&block], None).map_err(|e| {
                Failure::new(Code::InternalError, format!("audio resampling failed: {e}"))
            })?;
            if let Some(ch) = res.into_iter().next() {
                out.extend_from_slice(&ch);
            }
        }
        Ok(out)
    }

    pub fn finish(&mut self) -> Result<Vec<f32>, Failure> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        let tail: Vec<f32> = self.pending.drain(..).collect();
        let res = self.inner.process_partial(Some(&[&tail]), None).map_err(|e| {
            Failure::new(Code::InternalError, format!("audio resampler flush failed: {e}"))
        })?;
        Ok(res.into_iter().next().unwrap_or_default())
    }
}

pub struct WavSink {
    dest: PathBuf,
    tmp: PathBuf,
    writer: Option<WavWriter<BufWriter<File>>>,
    resampler: Option<MonoResampler>,
    samples: u64,
    sample_rate: u32,
}

impl WavSink {
    pub fn create(
        dest: &Path,
        input_rate: u32,
        output_rate: u32,
        overwrite: bool,
        create_folders: bool,
    ) -> Result<Self, Failure> {
        if dest.is_dir() {
            return Err(file_error(dest, "output file path is a directory"));
        }
        if !overwrite && dest.exists() {
            return Err(file_error(
                dest,
                "output file already exists (pass --overwrite or overwrite:true to replace it)",
            ));
        }
        let parent = dest.parent().ok_or_else(|| file_error(dest, "invalid output file path"))?;
        if !parent.exists() {
            if create_folders {
                fs::create_dir_all(parent)
                    .map_err(|e| file_error(dest, format!("cannot create parent folder: {e}")))?;
            } else {
                return Err(file_error(
                    dest,
                    format!("output folder '{}' does not exist", parent.display()),
                ));
            }
        }

        let resampler = MonoResampler::new(input_rate, output_rate)?;
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = dest
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output.wav");
        let tmp = parent.join(format!(".{file_name}.{}.{n}.tmp", std::process::id()));

        let spec = WavSpec {
            channels: 1,
            sample_rate: output_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let file = File::create(&tmp)
            .map_err(|e| file_error(dest, format!("cannot create temporary WAV file: {e}")))?;
        let writer = WavWriter::new(BufWriter::new(file), spec)
            .map_err(|e| file_error(dest, format!("cannot initialize WAV writer: {e}")))?;

        Ok(Self {
            dest: dest.to_path_buf(),
            tmp,
            writer: Some(writer),
            resampler,
            samples: 0,
            sample_rate: output_rate,
        })
    }

    pub fn output_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn write(&mut self, pcm: &[f32]) -> Result<(), Failure> {
        if pcm.is_empty() {
            return Ok(());
        }
        let converted;
        let to_write = if let Some(resampler) = self.resampler.as_mut() {
            converted = resampler.push(pcm)?;
            &converted[..]
        } else {
            pcm
        };
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| file_error(&self.dest, "WAV writer is already closed"))?;
        for &s in to_write {
            writer
                .write_sample(to_i16(s))
                .map_err(|e| file_error(&self.dest, format!("cannot write audio sample: {e}")))?;
        }
        self.samples += to_write.len() as u64;
        Ok(())
    }

    fn finalize_writer(&mut self) -> Result<(), Failure> {
        if let Some(resampler) = self.resampler.as_mut() {
            let tail = resampler.finish()?;
            if let Some(writer) = self.writer.as_mut() {
                for &s in &tail {
                    writer.write_sample(to_i16(s)).map_err(|e| {
                        file_error(&self.dest, format!("cannot write resampled tail: {e}"))
                    })?;
                }
                self.samples += tail.len() as u64;
            }
        }
        if let Some(writer) = self.writer.take() {
            writer
                .finalize()
                .map_err(|e| file_error(&self.dest, format!("cannot finalize WAV file: {e}")))?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(PathBuf, u64), Failure> {
        self.finalize_writer()?;
        fs::rename(&self.tmp, &self.dest)
            .map_err(|e| file_error(&self.dest, format!("cannot move WAV file into place: {e}")))?;
        Ok((self.dest.clone(), self.samples))
    }

    pub fn abandon(mut self, policy: PartialFilePolicy) -> Option<PathBuf> {
        let finalized = self.finalize_writer().is_ok();
        if policy == PartialFilePolicy::Keep
            && finalized
            && self.samples > 0
            && fs::rename(&self.tmp, &self.dest).is_ok()
        {
            return Some(self.dest.clone());
        }
        let _ = fs::remove_file(&self.tmp);
        None
    }
}

impl Drop for WavSink {
    fn drop(&mut self) {
        if self.writer.is_some() || self.tmp.exists() {
            self.writer.take();
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

/// Read an existing WAV file as mono `f32` samples and its sample rate (for `play` without TTS inference).
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), Failure> {
    let mut reader = WavReader::open(path).map_err(|e| {
        Failure::new(
            Code::OutputFileError,
            format!("cannot open WAV file '{}': {e}", path.display()),
        )
        .with("file", path.display().to_string())
    })?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        return Err(Failure::new(
            Code::UnsupportedFormat,
            "WAV file has zero channels",
        ));
    }
    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| Failure::new(Code::UnsupportedFormat, format!("WAV decode error: {e}")))?,
        (SampleFormat::Int, bits) if bits <= 16 => {
            let denom = (1i64 << (bits - 1)) as f32;
            reader
                .samples::<i16>()
                .map(|s| s.map(|v| v as f32 / denom))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| Failure::new(Code::UnsupportedFormat, format!("WAV decode error: {e}")))?
        }
        (SampleFormat::Int, bits) if bits <= 32 => {
            let denom = (1i64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / denom))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| Failure::new(Code::UnsupportedFormat, format!("WAV decode error: {e}")))?
        }
        _ => {
            return Err(Failure::new(
                Code::UnsupportedFormat,
                format!(
                    "unsupported WAV format ({:?}, {} bits)",
                    spec.sample_format, spec.bits_per_sample
                ),
            ));
        }
    };

    if channels == 1 {
        return Ok((raw, spec.sample_rate));
    }
    let mut mono = Vec::with_capacity(raw.len() / channels);
    for frame in raw.chunks(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / frame.len() as f32);
    }
    Ok((mono, spec.sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_pcm16_wav_and_resamples_once() {
        let dir = std::env::temp_dir().join(format!("st-wav-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("test 日本語.wav");
        let mut sink = WavSink::create(&dest, 44100, 24000, false, false).unwrap();
        let pcm: Vec<f32> = (0..4410).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        sink.write(&pcm).unwrap();
        let (path, samples) = sink.finish().unwrap();
        assert_eq!(path, dest);
        assert!(samples > 2000 && samples < 2800);

        let reader = WavReader::open(&dest).unwrap();
        assert_eq!(reader.spec().sample_rate, 24000);
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().bits_per_sample, 16);
        let (mono, sr) = read_wav_mono_f32(&dest).unwrap();
        assert_eq!(sr, 24000);
        assert_eq!(mono.len() as u64, samples);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn abandon_never_deletes_existing_caller_file() {
        let dir = std::env::temp_dir().join(format!("st-wav-ab-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("keep.wav");
        fs::write(&dest, b"caller-owned").unwrap();
        let mut sink = WavSink::create(&dest, 44100, 44100, true, false).unwrap();
        sink.write(&[0.2; 100]).unwrap();
        assert_eq!(sink.abandon(PartialFilePolicy::Delete), None);
        assert_eq!(fs::read(&dest).unwrap(), b"caller-owned");
        let _ = fs::remove_dir_all(&dir);
    }
}
