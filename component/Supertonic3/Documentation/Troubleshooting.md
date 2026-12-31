# Troubleshooting

- **`model_not_cached`**: Run `supertonic-tts download-model` (or `$tts.downloadModel()`) while online before using `--offline` / `offline: True`.
- **`quantization_unavailable`**: Only `fp32` ONNX weights exist in `Supertone/supertonic-3`. Leave `quantization` at `"fp32"`.
- **`voice_version_mismatch`**: Voice JSON must match Supertonic 3 tensor dimensions (`style_ttl: [1, 50, 256]`, `style_dp: [1, 8, 16]`, `float32`). Supertonic 2 styles are not silently converted.
- **`unsupported_architecture` on Windows**: Pass `"target": "Windows-x64"` explicitly; Windows ARM64 is not supported.
- **`device_not_found`**: Call `listDevices()` / `supertonic-tts devices` to inspect current audio output device IDs.
- **Dangling worker on host quit**: Call `$tts.terminate()` in `On Exit`; a fresh `cs.Supertonic.TTS.new()` sharing the host's `stateFolder` stops the worker cleanly via control files.
