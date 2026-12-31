# TTS

`cs.Supertonic.TTS` provides local on-device text-to-speech synthesis powered by Supertonic 3 ONNX Runtime. Inference, model management, audio playback through CPAL, and WAV encoding execute in the bundled `supertonic-tts` native executable; this class configures it, dispatches jobs, and reports structured results.

```4d
var $tts : cs.Supertonic.TTS
var $result : Object
var $job : cs._Job
var $target : Text
$target:="macOS-universal"
If (Is Windows)
  $target:="Windows-x64"
End if
$tts:=cs.Supertonic.TTS.new(New object("target"; $target; "voice"; "M1"; "rate"; 1.05))
$result:=$tts.synthesize("Hello <laugh> from Supertonic 3."; Folder(fk desktop folder).file("speech.wav"); New object("overwrite"; True))
If (Not($result.ok))
  ALERT($result.error.code+": "+$result.error.message)
End if
$job:=$tts.speakAndRecord("Played and recorded from one inference."; Folder(fk desktop folder).file("both.wav"); New object("overwrite"; True))
$result:=$job.wait()
$tts.terminate()
```

## Constructor

`cs.Supertonic.TTS.new($options)` accepts an optional options Object or target Text (`"macOS-universal"` on macOS, `"Windows-x64"` on Windows; Windows ARM64 is unsupported). Invalid options are recorded in `configurationError` and returned by subsequent calls.

| Option | Default | Scope | Description |
| --- | --- | --- | --- |
| `backend` | `"server"` | 4D | `"server"` persistent worker, or `"cli"` one-shot process per job |
| `model` | `"hf://Supertone/supertonic-3"` | Session | Pinned Hugging Face model or local directory path |
| `language` | `"en"` | Call | One of 31 supported languages or `"na"` (language-agnostic) |
| `voice` | `"M1"` | Call | Preset (`M1`–`M5`, `F1`–`F5`), custom JSON path, custom name, or inline style Object |
| `rate` | `1.05` | Call | Speech speed factor (`0.5`–`2.0`; normal range `0.9`–`1.5`; `speed` accepted as alias) |
| `steps` | `8` | Call | Flow-matching denoising steps (`1`–`64`) |
| `chunking` | `True` | Call | Language-aware incremental text-chunk synthesis |
| `tags` | `"keep"` | Call | Expression tag mode: `"keep"` or `"strip"` |
| `quantization` | `"fp32"` | Session | `"fp32"` (`"fp16"`/`"int8"` return `quantization_unavailable`) |
| `device` | `"cpu"` | Session | Inference provider: `"cpu"`, `"gpu"` (CoreML/DirectML), or `"auto"` |
| `outputDevice` | `"default"` | Call | CPAL audio output device ID or name |
| `threads` | `0` | Session | ONNX intra-op CPU threads (`0` = runtime default) |
| `cacheFolder` | Platform default | Session | Component model/voice cache (`4D.Folder`) |
| `stateFolder` | Temp host key | 4D | Persistent worker job/control directory (`4D.Folder`) |
| `offline` | `False` | Session | Disable network access; uncached models fail with `model_not_cached` |
| `timeout` | `300` | Call | Request/process timeout in seconds |

## Configuration

All setters validate input, record any validation failure in `configurationError`, and return `This` for chaining:
`setBackend()`, `setModel()`, `setLanguage()`, `setVoice()`, `setRate()`, `setSpeed()`, `setSteps()`, `setChunking()`, `setTags()`, `setQuantization()`, `setThreads()`, `setDevice()`, `setOutputDevice()`, `setCacheFolder()`, `setStateFolder()`, `setOffline()`.
`setRate()` and `setSpeed()` update the same underlying rate setting.

## Synthesis and playback

| Method | Mode | Returns |
| --- | --- | --- |
| `synthesize(text; file; options)` | `file` (blocking) | `{ok; value; error}` |
| `speak(text; options)` | `device` (async, or blocking with `wait:True`) | `cs._Job` (or envelope) |
| `speakToFile(text; file; options)` | `file` (async) | `cs._Job` |
| `speakAndRecord(text; file; options)` | `both` (async, single inference) | `cs._Job` |
| `play(file; options)` | `device` (async, no TTS inference) | `cs._Job` |
| `synthesizeBatch(items; options)` | batch WAVs (blocking, or `async:True` for `cs._Job`) | `{ok; value; error}` |
| `validate(text; options)` | dry-run validation (`--dry-run`) | `{ok; value; error}` |

## Jobs, discovery, and maintenance

- Job handles (`cs._Job`): `id`, `mode`, `ok`, `value`, `error`, `status()`, `isFinished()`, `wait($timeout)`, `cancel()`, `stop()`, `result()`.
- Instance job control: `getStatus($id)`, `stop($id)`, `stopAll()`.
- Discovery & cache: `listVoices($options)`, `listDevices()`, `listLanguages()`, `listModels($options)`, `downloadModel($uri; $options)`, `isModelCached($uri)`, `clearModelCache($uri)`, `version()`, `doctor()`, `terminate()`.

## Runtime protocol

`supertonic-tts --version` returns `{"protocol":1,"version":"0.1.0"}`.
stdout carries version 1 JSON Lines events (`accepted`, `loading_model`, `model_loaded`, `voice_style_loaded`, `synthesis_started`, `first_audio`, `playing`, `progress`, `warning`, `completed`, `cancelled`, `error`); stderr carries human-readable diagnostics or a single error envelope on CLI failure.

Failures return `{ok:false, value:null, error:{code, message, details}}` with stable error codes (`invalid_argument`, `invalid_request`, `empty_text`, `unsupported_platform`, `unsupported_architecture`, `missing_executable`, `launch_failed`, `protocol_mismatch`, `model_not_found`, `model_not_cached`, `model_download_failed`, `model_load_failed`, `voice_not_found`, `voice_style_invalid`, `voice_version_mismatch`, `unsupported_language`, `quantization_unavailable`, `gpu_unavailable`, `unsupported_format`, `output_file_error`, `device_not_found`, `device_error`, `audio_backpressure`, `cancelled`, `timeout`, `process_terminated`, `engine_mismatch`, `backend_error`, `internal_error`).
