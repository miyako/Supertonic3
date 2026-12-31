//! Voice discovery, resolution, and schema/version validation.

use crate::protocol::{Code, Failure};
use ndarray::Array3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub const PRESET_VOICES: &[&str] = &[
    "M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5",
];

pub const EXPECTED_TTL_DIMS: [usize; 3] = [1, 50, 256];
pub const EXPECTED_DP_DIMS: [usize; 3] = [1, 8, 16];

#[derive(Clone, Debug)]
pub enum VoiceSpec {
    NameOrPath(String),
    Inline(Value),
}

#[derive(Clone, Debug)]
pub struct VoiceStyle {
    pub ttl: Array3<f32>,
    pub dp: Array3<f32>,
}

#[derive(Clone, Debug)]
pub struct ResolvedVoice {
    pub name: String,
    pub kind: String,
    pub path: Option<String>,
    pub style: VoiceStyle,
}

#[derive(Debug, Deserialize)]
struct VoiceStyleData {
    style_ttl: StyleComponent,
    style_dp: StyleComponent,
}

#[derive(Debug, Deserialize)]
struct StyleComponent {
    data: Vec<Vec<Vec<f32>>>,
    dims: Vec<usize>,
    #[serde(rename = "type")]
    dtype: String,
}

pub fn is_preset_name(name: &str) -> bool {
    PRESET_VOICES.contains(&name)
}

fn validate_and_build_style(value: &Value, source_label: &str) -> Result<VoiceStyle, Failure> {
    let obj = value.as_object().ok_or_else(|| {
        Failure::new(
            Code::VoiceStyleInvalid,
            format!("voice style '{source_label}' must be a JSON object"),
        )
        .with("voice", source_label)
    })?;
    if !obj.contains_key("style_ttl") || !obj.contains_key("style_dp") {
        return Err(Failure::new(
            Code::VoiceStyleInvalid,
            format!("voice style '{source_label}' must contain style_ttl and style_dp"),
        )
        .with("voice", source_label));
    }

    let parsed: VoiceStyleData = serde_json::from_value(value.clone()).map_err(|e| {
        Failure::new(
            Code::VoiceStyleInvalid,
            format!("voice style '{source_label}' has invalid structure or non-numeric data: {e}"),
        )
        .with("voice", source_label)
    })?;

    if parsed.style_ttl.dtype != "float32" || parsed.style_dp.dtype != "float32" {
        return Err(Failure::new(
            Code::VoiceVersionMismatch,
            format!(
                "voice style '{source_label}' has incompatible tensor type (expected float32)"
            ),
        )
        .with("voice", source_label));
    }

    if parsed.style_ttl.dims != EXPECTED_TTL_DIMS || parsed.style_dp.dims != EXPECTED_DP_DIMS {
        return Err(Failure::new(
            Code::VoiceVersionMismatch,
            format!(
                "voice style '{source_label}' dimensions {:?}/{:?} do not match Supertonic 3 ({:?}/{:?})",
                parsed.style_ttl.dims,
                parsed.style_dp.dims,
                EXPECTED_TTL_DIMS,
                EXPECTED_DP_DIMS
            ),
        )
        .with("voice", source_label)
        .with("style_ttl_dims", json!(parsed.style_ttl.dims))
        .with("style_dp_dims", json!(parsed.style_dp.dims)));
    }

    let ttl = flatten_component(&parsed.style_ttl, EXPECTED_TTL_DIMS, "style_ttl", source_label)?;
    let dp = flatten_component(&parsed.style_dp, EXPECTED_DP_DIMS, "style_dp", source_label)?;
    Ok(VoiceStyle { ttl, dp })
}

fn flatten_component(
    comp: &StyleComponent,
    dims: [usize; 3],
    field: &str,
    source_label: &str,
) -> Result<Array3<f32>, Failure> {
    if comp.data.len() != dims[0] {
        return Err(Failure::new(
            Code::VoiceStyleInvalid,
            format!("voice '{source_label}' {field} outer dimension mismatch"),
        )
        .with("voice", source_label));
    }
    let mut flat = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
    for batch in &comp.data {
        if batch.len() != dims[1] {
            return Err(Failure::new(
                Code::VoiceStyleInvalid,
                format!("voice '{source_label}' {field} row dimension mismatch"),
            )
            .with("voice", source_label));
        }
        for row in batch {
            if row.len() != dims[2] {
                return Err(Failure::new(
                    Code::VoiceStyleInvalid,
                    format!("voice '{source_label}' {field} column dimension mismatch"),
                )
                .with("voice", source_label));
            }
            for &v in row {
                if !v.is_finite() {
                    return Err(Failure::new(
                        Code::VoiceStyleInvalid,
                        format!("voice '{source_label}' {field} contains non-finite float"),
                    )
                    .with("voice", source_label));
                }
                flat.push(v);
            }
        }
    }
    Array3::from_shape_vec((dims[0], dims[1], dims[2]), flat).map_err(|e| {
        Failure::new(
            Code::VoiceStyleInvalid,
            format!("cannot build tensor for '{source_label}': {e}"),
        )
    })
}

fn load_voice_file(path: &Path) -> Result<VoiceStyle, Failure> {
    let raw = fs::read_to_string(path).map_err(|e| {
        Failure::new(
            Code::VoiceNotFound,
            format!("cannot read voice file '{}': {e}", path.display()),
        )
        .with("path", path.display().to_string())
    })?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| {
        Failure::new(
            Code::VoiceStyleInvalid,
            format!("invalid JSON in voice file '{}': {e}", path.display()),
        )
        .with("path", path.display().to_string())
    })?;
    validate_and_build_style(&val, &path.display().to_string())
}

/// Resolve voice in strict lookup order:
/// 1. Built-in preset (M1..M5, F1..F5)
/// 2. Explicit filesystem path
/// 3. Named custom voice in <cache_folder>/voices/<name>.json
/// 4. Inline style JSON object
pub fn resolve_voice(
    spec: &VoiceSpec,
    model_dir: &Path,
    cache_folder: &Path,
) -> Result<ResolvedVoice, Failure> {
    match spec {
        VoiceSpec::Inline(val) => {
            let style = validate_and_build_style(val, "inline")?;
            Ok(ResolvedVoice {
                name: "inline".to_string(),
                kind: "inline".to_string(),
                path: None,
                style,
            })
        }
        VoiceSpec::NameOrPath(raw) => {
            let name = raw.trim();
            if name.is_empty() {
                return Err(
                    Failure::new(Code::VoiceNotFound, "voice name cannot be empty")
                        .with("field", "voice")
                        .with("value", raw.as_str()),
                );
            }
            if is_preset_name(name) {
                let p = model_dir.join("voice_styles").join(format!("{name}.json"));
                if !p.is_file() {
                    return Err(Failure::new(
                        Code::VoiceNotFound,
                        format!("preset voice '{name}' is missing from model directory"),
                    )
                    .with("field", "voice")
                    .with("value", name)
                    .with("path", p.display().to_string()));
                }
                let style = load_voice_file(&p)?;
                return Ok(ResolvedVoice {
                    name: name.to_string(),
                    kind: "preset".to_string(),
                    path: Some(p.display().to_string()),
                    style,
                });
            }

            let looks_like_path = name.contains('/')
                || name.contains('\\')
                || name.ends_with(".json")
                || Path::new(name).is_file();
            if looks_like_path {
                let p = PathBuf::from(name);
                if !p.is_file() {
                    return Err(Failure::new(
                        Code::VoiceNotFound,
                        format!("custom voice file does not exist: {name}"),
                    )
                    .with("field", "voice")
                    .with("value", name));
                }
                let style = load_voice_file(&p)?;
                let label = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("custom")
                    .to_string();
                return Ok(ResolvedVoice {
                    name: label,
                    kind: "custom".to_string(),
                    path: Some(p.display().to_string()),
                    style,
                });
            }

            // Named custom voice in <cache_folder>/voices/<name>.json
            if name.contains("..") {
                return Err(Failure::new(
                    Code::InvalidArgument,
                    "voice name must not contain '..'",
                )
                .with("field", "voice")
                .with("value", name));
            }
            let p = cache_folder.join("voices").join(format!("{name}.json"));
            if !p.is_file() {
                return Err(Failure::new(
                    Code::VoiceNotFound,
                    format!("voice '{name}' not found in presets or custom voices"),
                )
                .with("field", "voice")
                .with("value", name));
            }
            let style = load_voice_file(&p)?;
            Ok(ResolvedVoice {
                name: name.to_string(),
                kind: "custom".to_string(),
                path: Some(p.display().to_string()),
                style,
            })
        }
    }
}

pub fn list_voices_info(model_dir: Option<&Path>, cache_folder: &Path) -> Value {
    let mut voices = Vec::new();
    for &preset in PRESET_VOICES {
        let p = model_dir.map(|d| d.join("voice_styles").join(format!("{preset}.json")));
        let available = p.as_ref().is_some_and(|path| path.is_file());
        voices.push(json!({
            "name": preset,
            "kind": "preset",
            "available": available,
            "path": p.map(|path| path.display().to_string()),
        }));
    }

    let custom_dir = cache_folder.join("voices");
    if let Ok(entries) = fs::read_dir(&custom_dir) {
        let mut custom_paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        custom_paths.sort();
        for p in custom_paths {
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            // Custom voice names must not overwrite preset names.
            if is_preset_name(stem) {
                continue;
            }
            let valid = load_voice_file(&p).is_ok();
            voices.push(json!({
                "name": stem,
                "kind": "custom",
                "available": valid,
                "valid": valid,
                "path": p.display().to_string(),
            }));
        }
    }

    json!({
        "protocol": 1,
        "voices": voices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_voice_json(ttl_n: usize, ttl_d: usize) -> Value {
        json!({
            "style_ttl": {
                "dims": [1, ttl_n, ttl_d],
                "type": "float32",
                "data": vec![vec![vec![0.1f32; ttl_d]; ttl_n]; 1]
            },
            "style_dp": {
                "dims": [1, 8, 16],
                "type": "float32",
                "data": vec![vec![vec![0.1f32; 16]; 8]; 1]
            }
        })
    }

    #[test]
    fn validates_inline_voice_schema_and_version() {
        let ok = valid_voice_json(50, 256);
        assert!(validate_and_build_style(&ok, "ok").is_ok());

        let wrong_dims = valid_voice_json(32, 256);
        assert_eq!(
            validate_and_build_style(&wrong_dims, "v2").unwrap_err().code,
            Code::VoiceVersionMismatch
        );

        let missing = json!({"style_ttl": {}});
        assert_eq!(
            validate_and_build_style(&missing, "bad").unwrap_err().code,
            Code::VoiceStyleInvalid
        );
    }

    #[test]
    fn custom_voices_cannot_override_presets() {
        let dir = std::env::temp_dir().join(format!("st-voice-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("model/voice_styles")).unwrap();
        fs::create_dir_all(dir.join("cache/voices")).unwrap();
        let data = serde_json::to_string(&valid_voice_json(50, 256)).unwrap();
        fs::write(dir.join("model/voice_styles/M1.json"), &data).unwrap();
        fs::write(dir.join("cache/voices/M1.json"), &data).unwrap();
        fs::write(dir.join("cache/voices/narrator.json"), &data).unwrap();

        let m1 = resolve_voice(&VoiceSpec::NameOrPath("M1".into()), &dir.join("model"), &dir.join("cache")).unwrap();
        assert_eq!(m1.kind, "preset");

        let custom = resolve_voice(&VoiceSpec::NameOrPath("narrator".into()), &dir.join("model"), &dir.join("cache")).unwrap();
        assert_eq!(custom.kind, "custom");

        let listed = list_voices_info(Some(&dir.join("model")), &dir.join("cache"));
        let names: Vec<&str> = listed["voices"].as_array().unwrap().iter().map(|v| v["name"].as_str().unwrap()).collect();
        assert_eq!(names.iter().filter(|&&n| n == "M1").count(), 1);
        assert!(names.contains(&"narrator"));
        let _ = fs::remove_dir_all(&dir);
    }
}
