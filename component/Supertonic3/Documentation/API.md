# Supertonic3 4D Component API

`Supertonic3` exposes `cs.Supertonic.TTS` to host projects (using namespace `Supertonic`). All ONNX inference, Hugging Face model downloads, CPAL audio playback, and WAV encoding run in the bundled `supertonic-tts` CLI inside component `Resources/bin/`.

For detailed class references, see:
- [Classes/TTS.md](./Classes/TTS.md)
- [Classes/_Job.md](./Classes/_Job.md)
- [Architecture.md](./Architecture.md)
- [CLI.md](./CLI.md)
- [Licensing.md](./Licensing.md)
- [Troubleshooting.md](./Troubleshooting.md)

## Quick Start

```4d
var $tts : cs.Supertonic.TTS
var $res : Object
var $job : cs._Job

$tts:=cs.Supertonic.TTS.new(New object("voice"; "M1"; "language"; "en"; "rate"; 1.05))
$res:=$tts.synthesize("Hello from Supertonic 3."; Folder(fk desktop folder).file("hello.wav"); New object("overwrite"; True))
If (Not($res.ok))
	ALERT($res.error.code+": "+$res.error.message)
End if

$job:=$tts.speakAndRecord("Speaking and recording simultaneously."; Folder(fk desktop folder).file("both.wav"); New object("overwrite"; True))
$res:=$job.wait()

// Always shut down the persistent worker in On Exit:
cs.Supertonic.TTS.new().terminate()
```

## Return Envelope

Every synchronous method and `$job.wait()` returns an Object:

```json
{
  "ok": true,
  "value": { ... },
  "error": null
}
```

On failure:

```json
{
  "ok": false,
  "value": null,
  "error": {
    "code": "model_not_cached",
    "message": "Model is not cached and offline mode is enabled",
    "details": { "model": "hf://Supertone/supertonic-3" }
  }
}
```

Notice that `speak()`, `speakToFile()`, `speakAndRecord()`, `play()`, and `synthesizeBatch(...; {async: true})` return a `cs._Job` handle immediately (unless `wait: true` is passed to `speak()`). When validation fails before launch, the returned `cs._Job` has `$job.ok = False`, `$job.error` populated, and `$job.isFinished() = True`.

## Constructor & Configuration

- `cs.Supertonic.TTS.new($options)` — accepts `Null`, a target string (`"macOS-universal"` / `"Windows-x64"`), or an options Object. Validation failures are captured in `$tts.configurationError`.
- `$tts.configure($options)` — validates and applies multiple settings at once; returns `{ok, value, error}`.
- Chainable setters (each validates, sets `$tts.configurationError` on error, and returns `This`):
  - `setBackend("server" | "cli")` (default `"server"`)
  - `setModel($uriOrPath)` (default `"hf://Supertone/supertonic-3"`)
  - `setLanguage($code)` (default `"en"`; 31 languages + `"na"`)
  - `setVoice($presetOrPathOrNameOrObject)` (default `"M1"`; presets `M1`–`M5`, `F1`–`F5`)
  - `setRate($factor)` / `setSpeed($factor)` (default `1.05`; valid `0.5`–`2.0`)
  - `setSteps($n)` (default `8`; valid integer `1`–`64`)
  - `setChunking($enabled)` (default `True`)
  - `setTags("keep" | "strip")` (default `"keep"`)
  - `setQuantization("fp32")` (`"fp16"` and `"int8"` return `quantization_unavailable`)
  - `setDevice("cpu" | "gpu" | "auto")` (default `"cpu"`)
  - `setOutputDevice($deviceIdOrName)` (default `"default"`)
  - `setThreads($n)` (default `0`, runtime auto)
  - `setCacheFolder($folder)` (`4D.Folder`)
  - `setStateFolder($folder)` (`4D.Folder`)
  - `setOffline($enabled)` (default `False`)

## Synthesis, Playback & Batch Methods

- `synthesize($text : Text; $file : 4D.File; $options : Object) -> Object` — blocking file synthesis (`sampleRate`, `overwrite`, `createFolders`, `partialFilePolicy`, `seed`, plus per-call overrides).
- `speak($text : Text; $options : Object) -> Variant` — plays audio to CPAL output device (`cs._Job`, or result Object if `wait: True`).
- `speakToFile($text : Text; $file : 4D.File; $options : Object) -> cs._Job` — non-blocking file synthesis.
- `speakAndRecord($text : Text; $file : 4D.File; $options : Object) -> cs._Job` — single-inference simultaneous device playback and WAV recording.
- `play($file : 4D.File; $options : Object) -> cs._Job` — plays an existing WAV file through CPAL without running ONNX inference.
- `synthesizeBatch($items : Collection; $options : Object) -> Variant` — synthesizes multiple items (`{text, file, ...}`) in one invocation; pass `{async: True}` for a `cs._Job`.
- `validate($text : Text; $options : Object) -> Object` — runs `supertonic-tts synthesize --dry-run` and returns normalized request validation output.

## Job Control, Discovery & Lifecycle

- `getStatus($jobID : Text) -> Object`
- `stop($jobID : Text) -> Object`
- `stopAll() -> Object`
- `terminate() -> Object` — gracefully stops the persistent worker (`server` mode) for the configured `stateFolder`, safe to call from a fresh `cs.Supertonic.TTS.new(...)` instance inside `On Exit`.
- `version() -> Object`
- `doctor() -> Object`
- `listLanguages() -> Object`
- `listVoices($options : Object) -> Object`
- `listDevices() -> Object`
- `listModels($options : Object) -> Object` (`{cached: True}` to inspect local cache status)
- `downloadModel($uri : Text; $options : Object) -> Object`
- `isModelCached($uri : Text) -> Object`
- `clearModelCache($uri : Text) -> Object`
