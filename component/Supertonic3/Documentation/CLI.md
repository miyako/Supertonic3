# CLI Reference (`supertonic-tts`)

```text
supertonic-tts [GLOBAL OPTIONS] <COMMAND> [OPTIONS]
```

## Global Options

- `--model <MODEL>`: `hf://Supertone/supertonic-3` (default) or local directory path.
- `--cache-folder <PATH>` (`--cache-dir`): Explicit cache folder (`~/Library/Application Support/Supertonic` on macOS, `%LOCALAPPDATA%\Supertonic` on Windows).
- `--offline`: Never attempt network connections; uncached models fail with `model_not_cached`.
- `--device <cpu|gpu|auto>`: Inference execution provider (default `cpu`).
- `--threads <N>`: ONNX intra-op thread count (`0` = default).
- `--quantization <fp32|fp16|int8>`: Model precision (`fp32` only for Supertonic 3).
- `--format <jsonl|text>`: Event output format (default `jsonl`).
- `--log-level <error|warn|info|debug>`: Diagnostic stderr level.
- `--request <FILE|->`: JSON request file or `-` for stdin.
- `--version`: Print `{"protocol":1,"version":"0.1.0"}` and exit.

## Commands

- `synthesize [TEXT] [OUTPUT.wav]`: Generate WAV (`mode: "file"`).
- `speak [TEXT]`: Generate and play audio (`mode: "device"`).
- `speak-to-file [TEXT] [OUTPUT.wav]`: Streaming file synthesis (`mode: "file"`).
- `speak-and-record [TEXT] [OUTPUT.wav]`: Play and record from a single inference (`mode: "both"`).
- `play [FILE.wav]`: Play an existing WAV file via CPAL without TTS inference.
- `synthesize-batch`: Synthesize multiple items from `--request`.
- `serve --state-dir <DIR> [--events all|none]`: Persistent worker keeping ONNX sessions loaded.
- `voices [--voice <NAME|PATH>]`: List or validate voices.
- `languages`: List supported languages.
- `devices`: List CPAL output devices.
- `models [--cached] [MODEL]`: Inspect model availability and license.
- `download-model [MODEL]`: Download and SHA-256 verify pinned model assets.
- `clear-cache [MODEL]`: Remove cached model files.
- `status --state-dir <DIR> [--job-id <ID>]`: Inspect worker or job state.
- `version`: Detailed version and model license metadata.
- `doctor`: Check runtime, cache, model files, execution providers, and audio devices.
