//! Model asset management, pinned Hugging Face download, SHA-256 verification, and cache layout.

use crate::engine::AVAILABLE_LANGS;
use crate::protocol::{Code, Events, Failure, LogLevel};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use uuid::Uuid;

pub const DEFAULT_MODEL_ID: &str = "hf://Supertone/supertonic-3";
pub const PINNED_OWNER: &str = "Supertone";
pub const PINNED_REPO: &str = "supertonic-3";
pub const PINNED_REVISION: &str = "3cadd1ee6394adea1bd021217a0e650ede09a323";
pub const MODEL_LICENSE_ID: &str = "OpenRAIL-M";
pub const MODEL_LICENSE_NAME: &str = "BigScience Open RAIL-M License";
pub const MODEL_LICENSE_URL: &str = "https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE";

#[derive(Clone, Copy, Debug)]
pub struct PinnedAsset {
    pub path: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    #[allow(dead_code)]
    pub required_for_inference: bool,
}

pub const PINNED_ASSETS: &[PinnedAsset] = &[
    PinnedAsset {
        path: "LICENSE",
        size: 15007,
        sha256: "0d944a9110fed9a9602d60e0423a272903e7bd21ab060490774efc77c2275e9f",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "onnx/duration_predictor.onnx",
        size: 3700147,
        sha256: "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
        required_for_inference: true,
    },
    PinnedAsset {
        path: "onnx/text_encoder.onnx",
        size: 36416150,
        sha256: "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
        required_for_inference: true,
    },
    PinnedAsset {
        path: "onnx/vector_estimator.onnx",
        size: 256534781,
        sha256: "883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c",
        required_for_inference: true,
    },
    PinnedAsset {
        path: "onnx/vocoder.onnx",
        size: 101424195,
        sha256: "085de76dd8e8d5836d6ca66826601f615939218f90e519f70ee8a36ed2a4c4ba",
        required_for_inference: true,
    },
    PinnedAsset {
        path: "onnx/tts.json",
        size: 8253,
        sha256: "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09",
        required_for_inference: true,
    },
    PinnedAsset {
        path: "onnx/unicode_indexer.json",
        size: 277676,
        sha256: "9bf7346e43883a81f8645c81224f786d43c5b57f3641f6e7671a7d6c493cb24f",
        required_for_inference: true,
    },
    PinnedAsset {
        path: "voice_styles/M1.json",
        size: 291748,
        sha256: "e35604687f5d23694b8e91593a93eec0e4eca6c0b02bb8ed69139ab2ea6b0a5b",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/M2.json",
        size: 292055,
        sha256: "b76cbf62bac707c710cf0ae5aba5e31eea1a6339a9734bfae33ab98499534a50",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/M3.json",
        size: 290198,
        sha256: "ea1ac35ccb91b0d7ecad533a2fbd0eec10c91513d8951e3b25fbba99954e159b",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/M4.json",
        size: 291522,
        sha256: "ca8eefad4fcd989c9379032ff3e50738adc547eeb5e221b82593a6d7b3bac303",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/M5.json",
        size: 291469,
        sha256: "dd22b92740314321f8ae11c5e87f8dd60d060f15dd3a632b5adf77f471f77af2",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/F1.json",
        size: 292046,
        sha256: "bbdec6ee00231c2c742ad05483df5334cab3b52fda3ba38e6a07059c4563dbc2",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/F2.json",
        size: 292423,
        sha256: "7c722c6a72707b1a77f035d67f0d1351ba187738e06f7683e8c72b1df3477fc6",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/F3.json",
        size: 290794,
        sha256: "12f6ef2573baa2defa1128069cb59f203e3ab67c92af77b42df8a0e3a2f7c6ab",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/F4.json",
        size: 291808,
        sha256: "c2fa764c1225a76dfc3e2c73e8aa4f70d9ee48793860eb34c295fff01c2e032b",
        required_for_inference: false,
    },
    PinnedAsset {
        path: "voice_styles/F5.json",
        size: 291479,
        sha256: "45966e73316415626cf41a7d1c6f3b4c70dbc1ba2bee5c1978ef0ce33244fc8d",
        required_for_inference: false,
    },
];

pub const REQUIRED_ONNX_FILES: &[&str] = &[
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema: u32,
    pub model: String,
    pub revision: String,
    pub license: String,
    pub assets: Vec<ManifestAsset>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifestAsset {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelSource {
    PinnedHub,
    LocalDir(PathBuf),
}

pub fn default_cache_folder() -> Result<PathBuf, Failure> {
    if let Some(env_dir) = std::env::var_os("SUPERTONIC_CACHE_FOLDER") {
        let p = PathBuf::from(env_dir);
        if !p.as_os_str().is_empty() {
            return Ok(p);
        }
    }
    if cfg!(target_os = "macos") {
        let home = std::env::var_os("HOME").ok_or_else(|| {
            Failure::new(Code::InternalError, "cannot determine HOME directory for default cache")
        })?;
        Ok(PathBuf::from(home).join("Library").join("Application Support").join("Supertonic"))
    } else if cfg!(target_os = "windows") {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return Ok(PathBuf::from(local).join("Supertonic"));
        }
        let profile = std::env::var_os("USERPROFILE").ok_or_else(|| {
            Failure::new(Code::InternalError, "cannot determine LOCALAPPDATA or USERPROFILE for default cache")
        })?;
        Ok(PathBuf::from(profile).join("AppData").join("Local").join("Supertonic"))
    } else {
        let home = std::env::var_os("HOME").ok_or_else(|| {
            Failure::new(Code::InternalError, "cannot determine HOME directory for default cache")
        })?;
        Ok(PathBuf::from(home).join(".cache").join("Supertonic"))
    }
}

pub fn ensure_cache_layout(cache_folder: &Path) -> Result<(), Failure> {
    for sub in ["models", "voices", "temp", "logs"] {
        fs::create_dir_all(cache_folder.join(sub)).map_err(|e| {
            Failure::new(Code::OutputFileError, format!("cannot create cache directory: {e}"))
                .with("field", "cache_folder")
                .with("value", cache_folder.display().to_string())
        })?;
    }
    Ok(())
}

pub fn pinned_model_dir(cache_folder: &Path) -> PathBuf {
    cache_folder.join("models").join(PINNED_REPO)
}

pub fn parse_model_spec(model_spec: Option<&str>) -> Result<ModelSource, Failure> {
    let raw = model_spec.unwrap_or(DEFAULT_MODEL_ID).trim();
    if raw.is_empty() {
        return Ok(ModelSource::PinnedHub);
    }
    if let Some(rest) = raw.strip_prefix("hf://") {
        let (repo, rev) = match rest.split_once('@') {
            Some((r, v)) => (r, Some(v)),
            None => (rest, None),
        };
        if repo != format!("{PINNED_OWNER}/{PINNED_REPO}") {
            return Err(Failure::new(
                Code::ModelNotFound,
                format!("unsupported model identifier '{raw}'; only '{DEFAULT_MODEL_ID}' or a local model directory is supported"),
            )
            .with("field", "model")
            .with("value", raw));
        }
        if let Some(r) = rev {
            if r != PINNED_REVISION {
                return Err(Failure::new(
                    Code::ModelNotFound,
                    format!("model revision '{r}' does not match pinned revision '{PINNED_REVISION}'"),
                )
                .with("field", "model")
                .with("value", raw));
            }
        }
        return Ok(ModelSource::PinnedHub);
    }
    Ok(ModelSource::LocalDir(PathBuf::from(raw)))
}

pub fn validate_local_model_dir(dir: &Path) -> Result<(), Failure> {
    if !dir.is_dir() {
        return Err(Failure::new(
            Code::ModelNotFound,
            format!("model directory does not exist: {}", dir.display()),
        )
        .with("field", "model")
        .with("value", dir.display().to_string()));
    }
    for rel in REQUIRED_ONNX_FILES {
        let p = dir.join(rel);
        if !p.is_file() {
            return Err(Failure::new(
                Code::ModelLoadFailed,
                format!("missing required model asset: {rel}"),
            )
            .with("path", p.display().to_string()));
        }
    }
    Ok(())
}

pub fn is_pinned_model_cached(cache_folder: &Path) -> bool {
    let dir = pinned_model_dir(cache_folder);
    if !dir.join("manifest.json").is_file() {
        return false;
    }
    REQUIRED_ONNX_FILES.iter().all(|rel| dir.join(rel).is_file())
}

pub fn resolve_model_dir(
    model_spec: Option<&str>,
    cache_folder: &Path,
    offline: bool,
    events: Option<&Events>,
    job_id: Option<&str>,
) -> Result<PathBuf, Failure> {
    match parse_model_spec(model_spec)? {
        ModelSource::LocalDir(dir) => {
            validate_local_model_dir(&dir)?;
            Ok(dir)
        }
        ModelSource::PinnedHub => {
            let dir = pinned_model_dir(cache_folder);
            if is_pinned_model_cached(cache_folder) {
                return Ok(dir);
            }
            if offline {
                return Err(Failure::new(
                    Code::ModelNotCached,
                    format!(
                        "model '{DEFAULT_MODEL_ID}' is not cached in '{}' and --offline is set",
                        dir.display()
                    ),
                )
                .with("model", DEFAULT_MODEL_ID)
                .with("cache_folder", cache_folder.display().to_string()));
            }
            download_pinned_model(cache_folder, events, job_id)?;
            Ok(dir)
        }
    }
}

#[allow(dead_code)]
pub fn sha256_file(path: &Path) -> Result<String, Failure> {
    let mut file = File::open(path).map_err(|e| {
        Failure::new(Code::ModelLoadFailed, format!("cannot open {}: {e}", path.display()))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            Failure::new(Code::ModelLoadFailed, format!("cannot read {}: {e}", path.display()))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

pub fn download_pinned_model(
    cache_folder: &Path,
    events: Option<&Events>,
    job_id: Option<&str>,
) -> Result<Value, Failure> {
    ensure_cache_layout(cache_folder)?;
    let temp_root = cache_folder.join("temp");
    let stage = temp_root.join(format!("download-{}", Uuid::new_v4()));
    fs::create_dir_all(&stage).map_err(|e| {
        Failure::new(Code::ModelDownloadFailed, format!("cannot create staging directory: {e}"))
    })?;

    let result = (|| -> Result<Value, Failure> {
        let total_bytes: u64 = PINNED_ASSETS.iter().map(|a| a.size).sum();
        let mut downloaded_bytes: u64 = 0;

        if let Some(ev) = events {
            ev.emit(
                "accepted",
                job_id,
                None,
                json!({
                    "operation": "download-model",
                    "model": DEFAULT_MODEL_ID,
                    "revision": PINNED_REVISION,
                    "total_bytes": total_bytes,
                    "files": PINNED_ASSETS.len(),
                }),
            );
        }

        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .tls_config(
                    ureq::tls::TlsConfig::builder()
                        .provider(ureq::tls::TlsProvider::NativeTls)
                        .build(),
                )
                .timeout_global(Some(std::time::Duration::from_secs(600)))
                .build(),
        );

        let mut manifest_assets = Vec::with_capacity(PINNED_ASSETS.len());

        for (index, asset) in PINNED_ASSETS.iter().enumerate() {
            let dest = stage.join(asset.path);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    Failure::new(Code::ModelDownloadFailed, format!("cannot create staging dir: {e}"))
                })?;
            }
            let url = format!(
                "https://huggingface.co/{PINNED_OWNER}/{PINNED_REPO}/resolve/{PINNED_REVISION}/{}",
                asset.path
            );
            if let Some(ev) = events {
                ev.diag(LogLevel::Info, &format!("Downloading {}", asset.path));
            }

            let resp = agent.get(&url).call().map_err(|e| {
                Failure::new(
                    Code::ModelDownloadFailed,
                    format!("failed to download '{}': {e}", asset.path),
                )
                .with("asset", asset.path)
            })?;

            let mut reader = resp.into_body().into_reader();
            let mut file = File::create(&dest).map_err(|e| {
                Failure::new(Code::ModelDownloadFailed, format!("cannot write {}: {e}", dest.display()))
            })?;
            let mut hasher = Sha256::new();
            let mut file_bytes: u64 = 0;
            let mut buf = [0u8; 64 * 1024];
            loop {
                let n = reader.read(&mut buf).map_err(|e| {
                    Failure::new(
                        Code::ModelDownloadFailed,
                        format!("network read error for '{}': {e}", asset.path),
                    )
                    .with("asset", asset.path)
                })?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                file.write_all(&buf[..n]).map_err(|e| {
                    Failure::new(Code::ModelDownloadFailed, format!("write error: {e}"))
                })?;
                file_bytes += n as u64;
                downloaded_bytes += n as u64;
            }
            file.flush().map_err(|e| {
                Failure::new(Code::ModelDownloadFailed, format!("flush error: {e}"))
            })?;

            if file_bytes != asset.size {
                return Err(Failure::new(
                    Code::ModelDownloadFailed,
                    format!(
                        "size mismatch for '{}': expected {} bytes, got {}",
                        asset.path, asset.size, file_bytes
                    ),
                )
                .with("asset", asset.path));
            }
            let digest = hex_lower(&hasher.finalize());
            if digest != asset.sha256 {
                return Err(Failure::new(
                    Code::ModelDownloadFailed,
                    format!(
                        "SHA-256 mismatch for '{}': expected {}, got {}",
                        asset.path, asset.sha256, digest
                    ),
                )
                .with("asset", asset.path));
            }

            manifest_assets.push(ManifestAsset {
                path: asset.path.to_string(),
                size: file_bytes,
                sha256: digest,
            });

            if let Some(ev) = events {
                ev.emit(
                    "progress",
                    job_id,
                    None,
                    json!({
                        "file": asset.path,
                        "index": index + 1,
                        "total_files": PINNED_ASSETS.len(),
                        "downloaded_bytes": downloaded_bytes,
                        "total_bytes": total_bytes,
                    }),
                );
            }
        }

        // Validate JSON configs and structure before atomic swap.
        let tts_raw = fs::read_to_string(stage.join("onnx/tts.json")).map_err(|e| {
            Failure::new(Code::ModelDownloadFailed, format!("cannot read tts.json: {e}"))
        })?;
        serde_json::from_str::<Value>(&tts_raw).map_err(|e| {
            Failure::new(Code::ModelDownloadFailed, format!("invalid tts.json: {e}"))
        })?;
        let indexer_raw = fs::read_to_string(stage.join("onnx/unicode_indexer.json")).map_err(|e| {
            Failure::new(Code::ModelDownloadFailed, format!("cannot read unicode_indexer.json: {e}"))
        })?;
        serde_json::from_str::<Vec<i64>>(&indexer_raw).map_err(|e| {
            Failure::new(Code::ModelDownloadFailed, format!("invalid unicode_indexer.json: {e}"))
        })?;

        let manifest = ModelManifest {
            schema: 1,
            model: DEFAULT_MODEL_ID.to_string(),
            revision: PINNED_REVISION.to_string(),
            license: MODEL_LICENSE_ID.to_string(),
            assets: manifest_assets,
        };
        let manifest_text = serde_json::to_string_pretty(&manifest).map_err(|e| {
            Failure::new(Code::InternalError, format!("cannot serialize manifest: {e}"))
        })?;
        fs::write(stage.join("manifest.json"), manifest_text + "\n").map_err(|e| {
            Failure::new(Code::ModelDownloadFailed, format!("cannot write manifest.json: {e}"))
        })?;

        // Atomic swap preserving any previous valid model if rename fails.
        let final_dir = pinned_model_dir(cache_folder);
        let backup_dir = temp_root.join(format!("backup-{}", Uuid::new_v4()));
        let had_existing = final_dir.exists();
        if had_existing {
            fs::rename(&final_dir, &backup_dir).map_err(|e| {
                Failure::new(Code::ModelDownloadFailed, format!("cannot rotate existing model dir: {e}"))
            })?;
        }
        if let Err(e) = fs::rename(&stage, &final_dir) {
            if had_existing {
                let _ = fs::rename(&backup_dir, &final_dir);
            }
            return Err(Failure::new(
                Code::ModelDownloadFailed,
                format!("cannot move completed model into cache: {e}"),
            ));
        }
        if had_existing {
            let _ = fs::remove_dir_all(&backup_dir);
        }

        let summary = json!({
            "model": DEFAULT_MODEL_ID,
            "revision": PINNED_REVISION,
            "path": final_dir.display().to_string(),
            "license": MODEL_LICENSE_ID,
            "bytes": total_bytes,
            "files": PINNED_ASSETS.len(),
            "verified": true,
        });
        Ok(summary)
    })();

    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    result
}

pub fn model_license_json() -> Value {
    json!({
        "id": MODEL_LICENSE_ID,
        "name": MODEL_LICENSE_NAME,
        "url": MODEL_LICENSE_URL,
        "commercial": true,
        "notes": "Subject to BigScience Open RAIL-M use-based restrictions"
    })
}

pub fn validate_cached_assets(dir: &Path) -> Value {
    let mut missing = Vec::new();
    let mut mismatched = Vec::new();
    for asset in PINNED_ASSETS {
        let p = dir.join(asset.path);
        if !p.is_file() {
            missing.push(asset.path);
            continue;
        }
        match fs::metadata(&p) {
            Ok(meta) if meta.len() == asset.size => {}
            _ => {
                mismatched.push(asset.path);
            }
        }
    }
    let valid = missing.is_empty() && mismatched.is_empty() && dir.join("manifest.json").is_file();
    json!({
        "valid": valid,
        "missing": missing,
        "size_mismatched": mismatched
    })
}

pub fn list_models_info(cache_folder: &Path, filter: Option<&str>, cached_only: bool) -> Result<Value, Failure> {
    if let Some(spec) = filter {
        let _ = parse_model_spec(Some(spec))?;
    }
    let dir = pinned_model_dir(cache_folder);
    let cached = is_pinned_model_cached(cache_folder);
    let total_size: u64 = PINNED_ASSETS.iter().map(|a| a.size).sum();
    let langs: Vec<&str> = AVAILABLE_LANGS.iter().map(|(c, _)| *c).collect();
    let validation = if dir.exists() {
        validate_cached_assets(&dir)
    } else {
        json!({"valid": false, "missing": [], "size_mismatched": []})
    };

    let mut entries = Vec::new();
    if !cached_only || cached {
        entries.push(json!({
            "model": DEFAULT_MODEL_ID,
            "revision": PINNED_REVISION,
            "path": dir.display().to_string(),
            "cached": cached,
            "available": cached,
            "validation": validation,
            "quantizations": ["fp32"],
            "languages": langs,
            "sample_rate": 44100,
            "license": model_license_json(),
            "size_bytes": total_size,
        }));
    }

    Ok(json!({
        "protocol": 1,
        "cache_folder": cache_folder.display().to_string(),
        "models": entries,
    }))
}

pub fn clear_model_cache(cache_folder: &Path, model_spec: Option<&str>) -> Result<Value, Failure> {
    if let Some(spec) = model_spec {
        match parse_model_spec(Some(spec))? {
            ModelSource::PinnedHub => {
                let dir = pinned_model_dir(cache_folder);
                if dir.exists() {
                    fs::remove_dir_all(&dir).map_err(|e| {
                        Failure::new(Code::OutputFileError, format!("cannot remove cached model: {e}"))
                    })?;
                }
                return Ok(json!({"protocol": 1, "cleared": DEFAULT_MODEL_ID}));
            }
            ModelSource::LocalDir(_) => {
                return Err(Failure::new(
                    Code::InvalidArgument,
                    "clear-cache only removes models managed in the component cache",
                )
                .with("field", "model")
                .with("value", spec));
            }
        }
    }
    let models_dir = cache_folder.join("models");
    if models_dir.exists() {
        fs::remove_dir_all(&models_dir).map_err(|e| {
            Failure::new(Code::OutputFileError, format!("cannot clear models cache: {e}"))
        })?;
    }
    fs::create_dir_all(&models_dir).map_err(|e| {
        Failure::new(Code::OutputFileError, format!("cannot recreate models cache dir: {e}"))
    })?;
    Ok(json!({"protocol": 1, "cleared": "all"}))
}
