//! Supertonic 3 ONNX inference engine, text processing, language validation, and chunking.

use crate::protocol::{Code, Failure};
use crate::voice::VoiceStyle;
use ndarray::{Array, Array3};
use ort::execution_providers::{CPUExecutionProvider, ExecutionProvider};
use ort::session::Session;
use ort::value::Value;
use rand::rngs::StdRng;
use rand::{SeedableRng, thread_rng};
use rand_distr::{Distribution, Normal};
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

pub const DEFAULT_SAMPLE_RATE: u32 = 44100;
pub const DEFAULT_SPEED: f64 = 1.05;
pub const MIN_SPEED: f64 = 0.5;
pub const MAX_SPEED: f64 = 2.0;
pub const DEFAULT_STEPS: usize = 8;
pub const MIN_STEPS: usize = 1;
pub const MAX_STEPS: usize = 64;
pub const DEFAULT_SILENCE_SECONDS: f64 = 0.3;

pub const AVAILABLE_LANGS: &[(&str, &str)] = &[
    ("en", "English"),
    ("ko", "Korean"),
    ("ja", "Japanese"),
    ("ar", "Arabic"),
    ("bg", "Bulgarian"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("es", "Spanish"),
    ("et", "Estonian"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("hr", "Croatian"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("lt", "Lithuanian"),
    ("lv", "Latvian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sv", "Swedish"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
    ("vi", "Vietnamese"),
    ("na", "Language-agnostic"),
];

pub const EXPRESSION_TAGS: &[&str] = &[
    "<laugh>",
    "<breath>",
    "<surprise>",
    "<sigh>",
    "<scream>",
    "<throatclear>",
    "<sad>",
    "<angry>",
    "<cough>",
    "<yawn>",
];

const ABBREVIATIONS: &[&str] = &[
    "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.", "St.", "Ave.", "Rd.", "Blvd.", "Dept.",
    "Inc.", "Ltd.", "Co.", "Corp.", "etc.", "vs.", "i.e.", "e.g.", "Ph.D.",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagMode {
    Keep,
    Strip,
}

impl TagMode {
    pub fn as_str(self) -> &'static str {
        match self {
            TagMode::Keep => "keep",
            TagMode::Strip => "strip",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Gpu => "gpu",
            DeviceKind::Auto => "auto",
        }
    }
}

pub fn is_valid_lang(lang: &str) -> bool {
    AVAILABLE_LANGS.iter().any(|(code, _)| *code == lang)
}

pub fn list_languages_info(model_cached: bool) -> JsonValue {
    let entries: Vec<JsonValue> = AVAILABLE_LANGS
        .iter()
        .map(|(code, name)| {
            json!({
                "code": code,
                "name": name,
                "available": model_cached,
                "compatible": true,
            })
        })
        .collect();
    json!({
        "protocol": 1,
        "languages": entries,
    })
}

/// Apply `tags=keep|strip` and detect unknown or malformed expression tags for warnings.
pub fn process_expression_tags(text: &str, mode: TagMode) -> (String, Vec<String>) {
    let mut warnings = Vec::new();
    let tag_re = Regex::new(r"<[^<>\n]{1,32}>").unwrap();
    let mut out = String::with_capacity(text.len());
    let mut last = 0;

    for m in tag_re.find_iter(text) {
        let slice = m.as_str();
        let recognized = EXPRESSION_TAGS.contains(&slice);
        if recognized {
            out.push_str(&text[last..m.start()]);
            if mode == TagMode::Keep {
                out.push_str(slice);
            }
            last = m.end();
        } else {
            // Leave unrecognized angle-bracketed text intact, but warn if it looks like a tag.
            let inner = &slice[1..slice.len() - 1];
            if inner.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                warnings.push(format!("unknown expression tag '{slice}' passed through unchanged"));
            }
        }
    }
    out.push_str(&text[last..]);

    // Check for unclosed expression-like prefixes such as "<laugh"
    for tag in EXPRESSION_TAGS {
        let stem = tag.trim_end_matches('>');
        let mut search_from = 0;
        while let Some(idx) = out[search_from..].find(stem) {
            let abs = search_from + idx;
            let after = &out[abs + stem.len()..];
            if !after.starts_with('>') {
                warnings.push(format!("malformed expression tag near '{stem}'"));
                break;
            }
            search_from = abs + stem.len();
        }
    }

    if mode == TagMode::Strip {
        let ws = Regex::new(r"[ \t]{2,}").unwrap();
        out = ws.replace_all(out.trim(), " ").to_string();
    }
    (out, warnings)
}

#[derive(Debug, Clone, Deserialize)]
pub struct TtsConfig {
    pub ae: AeConfig,
    pub ttl: TtlConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AeConfig {
    pub sample_rate: i32,
    pub base_chunk_size: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TtlConfig {
    pub chunk_compress_factor: i32,
    pub latent_dim: i32,
}

pub struct UnicodeProcessor {
    indexer: Vec<i64>,
}

impl UnicodeProcessor {
    pub fn load(path: &Path) -> Result<Self, Failure> {
        let file = File::open(path).map_err(|e| {
            Failure::new(
                Code::ModelLoadFailed,
                format!("cannot open unicode_indexer.json: {e}"),
            )
        })?;
        let indexer: Vec<i64> = serde_json::from_reader(BufReader::new(file)).map_err(|e| {
            Failure::new(
                Code::ModelLoadFailed,
                format!("invalid unicode_indexer.json: {e}"),
            )
        })?;
        Ok(Self { indexer })
    }

    pub fn encode(&self, text_list: &[String], lang_list: &[String]) -> Result<(Vec<Vec<i64>>, Array3<f32>), Failure> {
        let mut processed = Vec::with_capacity(text_list.len());
        for (text, lang) in text_list.iter().zip(lang_list.iter()) {
            processed.push(preprocess_text(text, lang)?);
        }
        let lengths: Vec<usize> = processed.iter().map(|t| t.chars().count()).collect();
        let max_len = *lengths.iter().max().unwrap_or(&0);
        let mut text_ids = Vec::with_capacity(processed.len());
        for text in &processed {
            let mut row = vec![0i64; max_len];
            for (j, ch) in text.chars().enumerate() {
                let code = ch as usize;
                row[j] = if code < self.indexer.len() {
                    self.indexer[code]
                } else {
                    -1
                };
            }
            text_ids.push(row);
        }
        let text_mask = length_to_mask(&lengths, Some(max_len));
        Ok((text_ids, text_mask))
    }
}

pub fn preprocess_text(text: &str, lang: &str) -> Result<String, Failure> {
    if !is_valid_lang(lang) {
        return Err(Failure::new(
            Code::UnsupportedLanguage,
            format!("unsupported language '{lang}'"),
        )
        .with("field", "language")
        .with("value", lang));
    }
    let mut text: String = text.nfkd().collect();

    let emoji_pattern = Regex::new(
        r"[\x{1F600}-\x{1F64F}\x{1F300}-\x{1F5FF}\x{1F680}-\x{1F6FF}\x{1F700}-\x{1F77F}\x{1F780}-\x{1F7FF}\x{1F800}-\x{1F8FF}\x{1F900}-\x{1F9FF}\x{1FA00}-\x{1FA6F}\x{1FA70}-\x{1FAFF}\x{2600}-\x{26FF}\x{2700}-\x{27BF}\x{1F1E6}-\x{1F1FF}]+",
    )
    .unwrap();
    text = emoji_pattern.replace_all(&text, "").to_string();

    let replacements = [
        ("–", "-"),
        ("‑", "-"),
        ("—", "-"),
        ("_", " "),
        ("\u{201C}", "\""),
        ("\u{201D}", "\""),
        ("\u{2018}", "'"),
        ("\u{2019}", "'"),
        ("´", "'"),
        ("`", "'"),
        ("[", " "),
        ("]", " "),
        ("|", " "),
        ("/", " "),
        ("#", " "),
        ("→", " "),
        ("←", " "),
    ];
    for (from, to) in &replacements {
        text = text.replace(from, to);
    }
    for symbol in &["♥", "☆", "♡", "©", "\\"] {
        text = text.replace(symbol, "");
    }
    for (from, to) in &[("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, ")] {
        text = text.replace(from, to);
    }
    for (pat, rep) in [
        (" ,", ","),
        (" \\.", "."),
        (" !", "!"),
        (" \\?", "?"),
        (" ;", ";"),
        (" :", ":"),
        (" '", "'"),
    ] {
        text = Regex::new(pat).unwrap().replace_all(&text, rep).to_string();
    }
    while text.contains("\"\"") {
        text = text.replace("\"\"", "\"");
    }
    while text.contains("''") {
        text = text.replace("''", "'");
    }
    while text.contains("``") {
        text = text.replace("``", "`");
    }
    text = Regex::new(r"\s+").unwrap().replace_all(&text, " ").trim().to_string();

    if !text.is_empty() {
        let ends_with_punct =
            Regex::new(r#"[.!?;:,'"\u{201C}\u{201D}\u{2018}\u{2019})\]}…。」』】〉》›»]$"#).unwrap();
        if !ends_with_punct.is_match(&text) {
            text.push('.');
        }
    }

    Ok(format!("<{lang}>{text}</{lang}>"))
}

pub fn length_to_mask(lengths: &[usize], max_len: Option<usize>) -> Array3<f32> {
    let bsz = lengths.len();
    let max_len = max_len.unwrap_or_else(|| *lengths.iter().max().unwrap_or(&0));
    let mut mask = Array3::<f32>::zeros((bsz, 1, max_len));
    for (i, &len) in lengths.iter().enumerate() {
        for j in 0..len.min(max_len) {
            mask[[i, 0, j]] = 1.0;
        }
    }
    mask
}

/// Tokenize text into atomic units where expression tags (`<laugh>`, etc.) are never split.
fn split_preserving_tags_and_words(text: &str) -> Vec<String> {
    let tag_re = Regex::new(r"<[^<>\n]{1,32}>").unwrap();
    let mut atoms = Vec::new();
    let mut last = 0;
    for m in tag_re.find_iter(text) {
        if m.start() > last {
            for part in text[last..m.start()].split_inclusive(char::is_whitespace) {
                atoms.push(part.to_string());
            }
        }
        atoms.push(m.as_str().to_string());
        last = m.end();
    }
    if last < text.len() {
        for part in text[last..].split_inclusive(char::is_whitespace) {
            atoms.push(part.to_string());
        }
    }
    atoms
}

fn split_sentences_multilingual(text: &str) -> Vec<String> {
    let re = Regex::new(r"([.!?]\s+|[。！？]+)").unwrap();
    let matches: Vec<_> = re.find_iter(text).collect();
    if matches.is_empty() {
        return vec![text.to_string()];
    }
    let mut sentences = Vec::new();
    let mut last_end = 0;
    for m in matches {
        let matched = m.as_str();
        let before = &text[last_end..m.start()];
        let is_abbrev = if matched.starts_with('.') {
            let combined = format!("{}.", before.trim_end());
            ABBREVIATIONS.iter().any(|abbr| combined.ends_with(abbr))
        } else {
            false
        };
        if !is_abbrev {
            let slice = text[last_end..m.end()].trim();
            if !slice.is_empty() {
                sentences.push(slice.to_string());
            }
            last_end = m.end();
        }
    }
    if last_end < text.len() {
        let tail = text[last_end..].trim();
        if !tail.is_empty() {
            sentences.push(tail.to_string());
        }
    }
    if sentences.is_empty() {
        vec![text.to_string()]
    } else {
        sentences
    }
}

/// Language-aware text chunker that counts characters (not bytes) and never splits inside tags.
pub fn chunk_text(text: &str, lang: &str, max_len: Option<usize>) -> Vec<String> {
    let max_len = max_len.unwrap_or(if lang == "ko" || lang == "ja" { 120 } else { 300 });
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let para_re = Regex::new(r"\n\s*\n").unwrap();
    let mut chunks = Vec::new();

    for para in para_re.split(trimmed) {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        if para.chars().count() <= max_len {
            chunks.push(para.to_string());
            continue;
        }
        let sentences = split_sentences_multilingual(para);
        let mut current = String::new();
        for sentence in sentences {
            let sentence = sentence.trim();
            if sentence.is_empty() {
                continue;
            }
            let slen = sentence.chars().count();
            if slen <= max_len {
                let cur_len = current.chars().count();
                if cur_len > 0 && cur_len + 1 + slen > max_len {
                    chunks.push(current.trim().to_string());
                    current.clear();
                }
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(sentence);
            } else {
                if !current.trim().is_empty() {
                    chunks.push(current.trim().to_string());
                    current.clear();
                }
                // Split oversized sentence on atoms while keeping tags intact
                let atoms = split_preserving_tags_and_words(sentence);
                let mut buf = String::new();
                for atom in atoms {
                    let atom_len = atom.chars().count();
                    if atom_len > max_len && !(atom.starts_with('<') && atom.ends_with('>')) {
                        // CJK or unbroken long word without spaces: split by char count
                        if !buf.trim().is_empty() {
                            chunks.push(buf.trim().to_string());
                            buf.clear();
                        }
                        let mut piece = String::new();
                        for ch in atom.chars() {
                            if piece.chars().count() >= max_len {
                                chunks.push(piece.trim().to_string());
                                piece.clear();
                            }
                            piece.push(ch);
                        }
                        if !piece.trim().is_empty() {
                            buf.push_str(&piece);
                        }
                        continue;
                    }
                    if !buf.is_empty() && buf.chars().count() + atom_len > max_len {
                        chunks.push(buf.trim().to_string());
                        buf.clear();
                    }
                    buf.push_str(&atom);
                }
                if !buf.trim().is_empty() {
                    chunks.push(buf.trim().to_string());
                }
            }
        }
        if !current.trim().is_empty() {
            chunks.push(current.trim().to_string());
        }
    }
    chunks
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineKey {
    pub model_dir: PathBuf,
    pub quantization: String,
    pub device: DeviceKind,
    pub threads: usize,
}

pub struct Engine {
    pub key: EngineKey,
    pub cfgs: TtsConfig,
    pub execution_provider: String,
    pub fallback_warning: Option<String>,
    text_processor: UnicodeProcessor,
    dp_ort: Session,
    text_enc_ort: Session,
    vector_est_ort: Session,
    vocoder_ort: Session,
}

fn configure_session_builder(
    device: DeviceKind,
    threads: usize,
) -> Result<(ort::session::builder::SessionBuilder, String, Option<String>), Failure> {
    let mut builder = Session::builder().map_err(|e| {
        Failure::new(Code::ModelLoadFailed, format!("cannot create ONNX session builder: {e}"))
    })?;
    if threads > 0 {
        builder = builder.with_intra_threads(threads).map_err(|e| {
            Failure::new(Code::ModelLoadFailed, format!("cannot set intra threads={threads}: {e}"))
        })?;
    }

    match device {
        DeviceKind::Cpu => {
            CPUExecutionProvider::default().register(&mut builder).map_err(|e| {
                Failure::new(Code::ModelLoadFailed, format!("cannot register CPU EP: {e}"))
            })?;
            Ok((builder, "CPUExecutionProvider".to_string(), None))
        }
        DeviceKind::Gpu => {
            try_gpu_provider(&mut builder)?;
            Ok((builder, platform_gpu_name().to_string(), None))
        }
        DeviceKind::Auto => match try_gpu_provider(&mut builder) {
            Ok(()) => Ok((builder, platform_gpu_name().to_string(), None)),
            Err(f) => {
                CPUExecutionProvider::default().register(&mut builder).map_err(|e| {
                    Failure::new(Code::ModelLoadFailed, format!("cannot register CPU EP: {e}"))
                })?;
                Ok((
                    builder,
                    "CPUExecutionProvider".to_string(),
                    Some(format!("GPU acceleration unavailable ({}); falling back to CPU", f.message)),
                ))
            }
        },
    }
}

fn platform_gpu_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "CoreMLExecutionProvider"
    } else if cfg!(target_os = "windows") {
        "DirectMLExecutionProvider"
    } else {
        "GPUExecutionProvider"
    }
}

#[cfg(target_os = "macos")]
fn try_gpu_provider(builder: &mut ort::session::builder::SessionBuilder) -> Result<(), Failure> {
    use ort::execution_providers::CoreMLExecutionProvider;
    let ep = CoreMLExecutionProvider::default();
    if !ep.is_available().unwrap_or(false) {
        return Err(Failure::new(Code::GpuUnavailable, "CoreML execution provider is unavailable"));
    }
    ep.register(builder).map_err(|e| {
        Failure::new(Code::GpuUnavailable, format!("CoreML execution provider registration failed: {e}"))
    })
}

#[cfg(target_os = "windows")]
fn try_gpu_provider(builder: &mut ort::session::builder::SessionBuilder) -> Result<(), Failure> {
    use ort::execution_providers::DirectMLExecutionProvider;
    let ep = DirectMLExecutionProvider::default();
    if !ep.is_available().unwrap_or(false) {
        return Err(Failure::new(Code::GpuUnavailable, "DirectML execution provider is unavailable"));
    }
    ep.register(builder).map_err(|e| {
        Failure::new(Code::GpuUnavailable, format!("DirectML execution provider registration failed: {e}"))
    })
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn try_gpu_provider(_builder: &mut ort::session::builder::SessionBuilder) -> Result<(), Failure> {
    Err(Failure::new(Code::GpuUnavailable, "GPU execution provider is not supported on this platform"))
}

fn load_session(model_path: &Path, device: DeviceKind, threads: usize) -> Result<(Session, String, Option<String>), Failure> {
    let (builder, ep_name, warn) = configure_session_builder(device, threads)?;
    let session = builder.commit_from_file(model_path).map_err(|e| {
        Failure::new(
            Code::ModelLoadFailed,
            format!("failed to load ONNX model '{}': {e}", model_path.display()),
        )
        .with("path", model_path.display().to_string())
    })?;
    Ok((session, ep_name, warn))
}

impl Engine {
    pub fn load(key: EngineKey) -> Result<Self, Failure> {
        if key.quantization != "fp32" {
            return Err(Failure::new(
                Code::QuantizationUnavailable,
                format!("quantization '{}' is not available; Supertonic 3 provides fp32 ONNX assets only", key.quantization),
            )
            .with("field", "quantization")
            .with("value", key.quantization.as_str()));
        }

        let onnx_dir = key.model_dir.join("onnx");
        let cfg_file = File::open(onnx_dir.join("tts.json")).map_err(|e| {
            Failure::new(Code::ModelLoadFailed, format!("cannot open tts.json: {e}"))
        })?;
        let cfgs: TtsConfig = serde_json::from_reader(BufReader::new(cfg_file)).map_err(|e| {
            Failure::new(Code::ModelLoadFailed, format!("invalid tts.json: {e}"))
        })?;
        let text_processor = UnicodeProcessor::load(&onnx_dir.join("unicode_indexer.json"))?;

        let (dp_ort, ep_name, warn) = load_session(&onnx_dir.join("duration_predictor.onnx"), key.device, key.threads)?;
        let (text_enc_ort, _, _) = load_session(&onnx_dir.join("text_encoder.onnx"), key.device, key.threads)?;
        let (vector_est_ort, _, _) = load_session(&onnx_dir.join("vector_estimator.onnx"), key.device, key.threads)?;
        let (vocoder_ort, _, _) = load_session(&onnx_dir.join("vocoder.onnx"), key.device, key.threads)?;

        Ok(Self {
            key,
            cfgs,
            execution_provider: ep_name,
            fallback_warning: warn,
            text_processor,
            dp_ort,
            text_enc_ort,
            vector_est_ort,
            vocoder_ort,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfgs.ae.sample_rate as u32
    }

    /// Synthesize one batch/chunk (`text_list.len() == style.ttl.shape()[0]`).
    /// Returns `(pcm_per_item, durations_sec)`.
    pub fn infer_batch(
        &mut self,
        text_list: &[String],
        lang_list: &[String],
        style: &VoiceStyle,
        steps: usize,
        speed: f32,
        seed: Option<u64>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), Failure> {
        let bsz = text_list.len();
        if bsz == 0 {
            return Err(Failure::new(Code::EmptyText, "text list is empty"));
        }
        if cancelled() {
            return Err(Failure::new(Code::Cancelled, "job cancelled"));
        }

        let (text_ids, text_mask) = self.text_processor.encode(text_list, lang_list)?;
        let t_len = text_ids[0].len();
        let mut flat_ids = Vec::with_capacity(bsz * t_len);
        for row in &text_ids {
            flat_ids.extend_from_slice(row);
        }
        let text_ids_arr = Array::from_shape_vec((bsz, t_len), flat_ids)
            .map_err(|e| Failure::new(Code::InternalError, format!("shape error: {e}")))?;

        let text_ids_val = Value::from_array(text_ids_arr)
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
        let text_mask_val = Value::from_array(text_mask.clone())
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
        let style_dp_val = Value::from_array(style.dp.clone())
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;

        let dp_outputs = self
            .dp_ort
            .run(ort::inputs! {
                "text_ids" => &text_ids_val,
                "style_dp" => &style_dp_val,
                "text_mask" => &text_mask_val
            })
            .map_err(|e| Failure::new(Code::BackendError, format!("duration_predictor failed: {e}")))?;

        let (_, duration_data) = dp_outputs["duration"]
            .try_extract_tensor::<f32>()
            .map_err(|e| Failure::new(Code::BackendError, format!("duration extract failed: {e}")))?;
        let mut duration: Vec<f32> = duration_data.iter().map(|&d| (d / speed).max(0.05)).collect();
        drop(dp_outputs);

        let style_ttl_val = Value::from_array(style.ttl.clone())
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
        let text_enc_outputs = self
            .text_enc_ort
            .run(ort::inputs! {
                "text_ids" => &text_ids_val,
                "style_ttl" => &style_ttl_val,
                "text_mask" => &text_mask_val
            })
            .map_err(|e| Failure::new(Code::BackendError, format!("text_encoder failed: {e}")))?;
        let (te_shape, te_data) = text_enc_outputs["text_emb"]
            .try_extract_tensor::<f32>()
            .map_err(|e| Failure::new(Code::BackendError, format!("text_emb extract failed: {e}")))?;
        let text_emb = Array3::from_shape_vec(
            (te_shape[0] as usize, te_shape[1] as usize, te_shape[2] as usize),
            te_data.to_vec(),
        )
        .map_err(|e| Failure::new(Code::InternalError, format!("text_emb shape error: {e}")))?;
        drop(text_enc_outputs);

        if cancelled() {
            return Err(Failure::new(Code::Cancelled, "job cancelled"));
        }

        let (mut xt, latent_mask) = sample_noisy_latent(
            &duration,
            self.cfgs.ae.sample_rate,
            self.cfgs.ae.base_chunk_size,
            self.cfgs.ttl.chunk_compress_factor,
            self.cfgs.ttl.latent_dim,
            seed,
        );

        let total_step_val = Value::from_array(Array::from_elem(bsz, steps as f32))
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
        let text_emb_val = Value::from_array(text_emb)
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
        let latent_mask_val = Value::from_array(latent_mask)
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;

        for step in 0..steps {
            if cancelled() {
                return Err(Failure::new(Code::Cancelled, "job cancelled"));
            }
            let xt_val = Value::from_array(xt)
                .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
            let current_step_val = Value::from_array(Array::from_elem(bsz, step as f32))
                .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;

            let est_outputs = self
                .vector_est_ort
                .run(ort::inputs! {
                    "noisy_latent" => &xt_val,
                    "text_emb" => &text_emb_val,
                    "style_ttl" => &style_ttl_val,
                    "latent_mask" => &latent_mask_val,
                    "text_mask" => &text_mask_val,
                    "current_step" => &current_step_val,
                    "total_step" => &total_step_val
                })
                .map_err(|e| Failure::new(Code::BackendError, format!("vector_estimator failed: {e}")))?;
            let (d_shape, d_data) = est_outputs["denoised_latent"]
                .try_extract_tensor::<f32>()
                .map_err(|e| Failure::new(Code::BackendError, format!("denoised_latent extract failed: {e}")))?;
            xt = Array3::from_shape_vec(
                (d_shape[0] as usize, d_shape[1] as usize, d_shape[2] as usize),
                d_data.to_vec(),
            )
            .map_err(|e| Failure::new(Code::InternalError, format!("denoised_latent shape error: {e}")))?;
        }

        if cancelled() {
            return Err(Failure::new(Code::Cancelled, "job cancelled"));
        }

        let final_latent_val = Value::from_array(xt)
            .map_err(|e| Failure::new(Code::BackendError, format!("ORT tensor error: {e}")))?;
        let vocoder_outputs = self
            .vocoder_ort
            .run(ort::inputs! { "latent" => &final_latent_val })
            .map_err(|e| Failure::new(Code::BackendError, format!("vocoder failed: {e}")))?;

        let (_, wav_data) = vocoder_outputs["wav_tts"]
            .try_extract_tensor::<f32>()
            .map_err(|e| Failure::new(Code::BackendError, format!("wav_tts extract failed: {e}")))?;
        let sr = self.cfgs.ae.sample_rate as f32;
        let per_item_total = wav_data.len() / bsz;
        let mut items = Vec::with_capacity(bsz);
        for (i, dur) in duration.iter_mut().enumerate() {
            let start = i * per_item_total;
            let actual_len = ((sr * *dur) as usize).min(per_item_total);
            *dur = actual_len as f32 / sr;
            items.push(wav_data[start..start + actual_len].to_vec());
        }
        Ok((items, duration))
    }
}

fn sample_noisy_latent(
    duration: &[f32],
    sample_rate: i32,
    base_chunk_size: i32,
    chunk_compress: i32,
    latent_dim: i32,
    seed: Option<u64>,
) -> (Array3<f32>, Array3<f32>) {
    let bsz = duration.len();
    let max_dur = duration.iter().fold(0.0f32, |a, &b| a.max(b));
    let wav_len_max = (max_dur * sample_rate as f32) as usize;
    let wav_lengths: Vec<usize> = duration
        .iter()
        .map(|&d| (d * sample_rate as f32) as usize)
        .collect();

    let chunk_size = (base_chunk_size * chunk_compress) as usize;
    let latent_len = ((wav_len_max + chunk_size - 1) / chunk_size).max(1);
    let latent_dim_val = (latent_dim * chunk_compress) as usize;

    let mut noisy_latent = Array3::<f32>::zeros((bsz, latent_dim_val, latent_len));
    let normal = Normal::new(0.0f32, 1.0f32).unwrap();

    if let Some(s) = seed {
        let mut rng = StdRng::seed_from_u64(s);
        for b in 0..bsz {
            for d in 0..latent_dim_val {
                for t in 0..latent_len {
                    noisy_latent[[b, d, t]] = normal.sample(&mut rng);
                }
            }
        }
    } else {
        let mut rng = thread_rng();
        for b in 0..bsz {
            for d in 0..latent_dim_val {
                for t in 0..latent_len {
                    noisy_latent[[b, d, t]] = normal.sample(&mut rng);
                }
            }
        }
    }

    let latent_lengths: Vec<usize> = wav_lengths
        .iter()
        .map(|&len| ((len + chunk_size - 1) / chunk_size).max(1))
        .collect();
    let latent_mask = length_to_mask(&latent_lengths, Some(latent_len));

    for b in 0..bsz {
        for d in 0..latent_dim_val {
            for t in 0..latent_len {
                noisy_latent[[b, d, t]] *= latent_mask[[b, 0, t]];
            }
        }
    }
    (noisy_latent, latent_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expression_tags_keep_strip_and_warn() {
        let (kept, warns) = process_expression_tags("Hello <laugh> world <unknown>", TagMode::Keep);
        assert_eq!(kept, "Hello <laugh> world <unknown>");
        assert_eq!(warns.len(), 1);

        let (stripped, warns2) = process_expression_tags("Hello <laugh> world <sigh>", TagMode::Strip);
        assert_eq!(stripped, "Hello world");
        assert!(warns2.is_empty());

        let (_, warns3) = process_expression_tags("Oops <laugh unclosed", TagMode::Keep);
        assert!(!warns3.is_empty());
    }

    #[test]
    fn chunker_respects_languages_and_tags() {
        let en = "Dr. Smith went to Washington. It was raining! How are you? Fine.";
        let chunks = chunk_text(en, "en", Some(38));
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.chars().count() <= 38));
        assert!(chunks[0].starts_with("Dr. Smith"));

        let ja = "今日はとても良い天気ですね。公園を散歩しました！<laugh> とても楽しかったです。";
        let ja_chunks = chunk_text(ja, "ja", Some(22));
        assert!(ja_chunks.len() >= 2);
        assert!(ja_chunks.iter().all(|c| !c.is_empty()));
        assert!(ja_chunks.iter().any(|c| c.contains("<laugh>")));
        assert!(!ja_chunks.iter().any(|c| c.contains("<lau") && !c.contains("<laugh>")));

        let ko = "안녕하세요. 오늘 날씨가 정말 좋네요! 산책하러 갈까요?";
        let ko_chunks = chunk_text(ko, "ko", Some(18));
        assert!(ko_chunks.len() >= 2);
        assert!(ko_chunks.iter().all(|c| c.chars().count() <= 18));
    }

    #[test]
    fn preprocess_validates_language_without_fallback() {
        assert_eq!(preprocess_text("Hi", "xx").unwrap_err().code, Code::UnsupportedLanguage);
        assert_eq!(preprocess_text("こんにちは", "ja").unwrap(), "<ja>こんにちは.</ja>");
        assert_eq!(preprocess_text("Hi", "na").unwrap(), "<na>Hi.</na>");
    }
}
