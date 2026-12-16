# Supertonic 3 for 4D

## Complete Architecture, Design and Developer Implementation Specification

**Proposed repository:** `Supertonic3`\
**4D component:** `Supertonic.4dbase`\
**Public 4D class:** `cs.Supertonic.TTS`\
**Native executable:** `supertonic-tts`\
**Inference engine:** ONNX Runtime\
**Implementation language:** Rust\
**Target platforms:** macOS Universal (arm64 + x86_64), Windows x64\
**Reference architecture:** `miyako/Phonon`\
**4D project template:** `miyako/4d-component-template`\
**Specification:** Developer implementation baseline

---

# 1. Project objective

Develop a production-quality 4D component that provides local, on-device text-to-speech synthesis using the Supertonic 3 model.

The component must expose a straightforward, consistent 4D object API while delegating inference, model management, audio generation, playback and WAV encoding to a standalone native executable.

The native executable must also be independently usable from a terminal.

The project consists of two closely integrated deliverables:

1. A native Rust executable named `supertonic-tts`.
2. A 4D component named `Supertonic.4dbase`.

Both must use the same underlying request schema, processing engine, job lifecycle and error definitions.

The 4D component must not implement a separate inference pipeline or maintain a separate set of synthesis options.

The executable is the authoritative implementation of the Supertonic 3 functionality. The 4D component is a lightweight interface and process-management layer.

## 1.1 Primary requirements

The implementation must provide:

- Local Supertonic 3 ONNX inference.
- Multilingual speech synthesis.
- Preset and custom voice styles.
- Inline expression tags.
- Configurable synthesis speed.
- Configurable denoising steps.
- Automatic text chunking.
- WAV file generation.
- Direct playback through an audio output device.
- Simultaneous playback and recording from one inference.
- Asynchronous jobs.
- Job progress and status.
- Job cancellation.
- Persistent inference sessions.
- Model downloading and caching.
- Offline operation.
- Voice and device discovery.
- Batch synthesis.
- Structured JSONL communication.
- Consistent errors and result objects.
- macOS Universal and Windows x64 support.

## 1.2 Non-goals for version 1

Do not implement the following unless they are required by the actual upstream ONNX interface:

- A Python runtime or Python-based wrapper.
- A separate HTTP server architecture.
- A general-purpose SSML engine.
- Arbitrary phoneme injection.
- A pronunciation dictionary.
- Unsupported voice cloning functionality.
- Multi-user network serving.
- Audio editing or post-production.
- Multiple simultaneous playback streams mixed together.
- An independent GUI.

Custom voices must use the supported Supertonic Voice Builder style format.

---

# 2. Reference projects and upstream dependencies

The developer must study the following repositories and documentation before implementation.

| Reference                                                                                                    | Purpose                                                  |
| ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| [https://github.com/miyako/Phonon/blob/main/DESIGN.md](https://github.com/miyako/Phonon/blob/main/DESIGN.md) | CLI conventions, API, protocol, jobs, audio architecture |
| [https://github.com/miyako/4d-component-template](https://github.com/miyako/4d-component-template)           | 4D component structure and build conventions             |
| [https://huggingface.co/Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3)               | Model card, assets, supported languages and license      |
| [https://github.com/supertone-inc/supertonic](https://github.com/supertone-inc/supertonic)                   | Official Supertonic implementation and ONNX examples     |

The implementation must follow the actual upstream Supertonic 3 assets and tensor interfaces. Do not infer tensor names, graph inputs, model paths or voice-style formats from the model description alone.

## 2.1 Supertonic 3 characteristics

The design is based on the following published characteristics, subject to verification against the pinned model revision:

- Approximately 99 million parameters.
- ONNX-based inference.
- Four principal inference graphs:
  - `duration_predictor`
  - `text_encoder`
  - `vector_estimator`
  - `vocoder`
- 31 supported languages.
- Additional `na` language mode.
- Ten standard voice styles:
  - M1, M2, M3, M4, M5
  - F1, F2, F3, F4, F5
- Custom voice-style JSON files.
- Inline expression tags.
- Flow-matching synthesis.
- Configurable denoising steps.
- Configurable speech speed.
- Native audio output documented at 44.1 kHz.

The expected default model identifier is:

`hf://Supertone/supertonic-3`

The implementation must pin a specific model revision rather than automatically following an unpinned upstream revision.

---

# 3. Architectural design

## 3.1 Overall architecture

The architecture should closely follow Phonon.

```
                         4D APPLICATION
                               |
                               |
                      cs.Supertonic.TTS
                               |
              +----------------+----------------+
              |                                 |
          _CLI backend                    _WorkerController
              |                                 |
       One process per job               Persistent process
              |                                 |
              +----------------+----------------+
                               |
                         4D.SystemWorker
                               |
                               |
                     supertonic-tts
                         Rust binary
                               |
              +----------------+----------------+
              |                |                |
          Model Manager   Synthesis Engine   Job Manager
              |                |                |
              |            ONNX Runtime         |
              |                |                |
              |       Supertonic 3 graphs       |
              |                |                |
              +----------------+----------------+
                               |
                          PCM Distributor
                               |
                +--------------+--------------+
                |              |              |
             WAV Writer    Playback Queue   Metrics
                |              |
             PCM WAV         CPAL
                |
              File
```

The CLI and the 4D component must share one implementation.

A terminal user and a 4D application must be able to submit equivalent synthesis requests and obtain equivalent results.

## 3.2 Architectural principles

1. The native executable owns all inference and audio operations.
2. The 4D component does not load ONNX models itself.
3. The executable must be usable without 4D.
4. The persistent worker must keep model sessions loaded.
5. A synthesis operation must generate audio only once, even when multiple output destinations are requested.
6. All communication between 4D and the executable must be structured.
7. stdout is reserved for machine-readable events.
8. stderr is reserved for diagnostics.
9. User text must never be placed into a shell command by string concatenation.
10. The component must be usable without network connectivity after model acquisition.

---

# 4. Native implementation technology

## 4.1 Recommended implementation language

Use Rust.

This is the preferred choice because:

- It is suitable for a standalone native executable.
- It has established ONNX Runtime bindings.
- It provides strong process and concurrency primitives.
- It can use CPAL for cross-platform audio output.
- It supports efficient JSON and JSONL processing.
- It allows shared implementation across macOS and Windows.
- It avoids introducing a Python installation or runtime dependency.

The implementation should reuse the same general technology choices as Phonon wherever appropriate.

## 4.2 Recommended Rust dependencies

| Purpose              | Recommended library                                                      |
| -------------------- | ------------------------------------------------------------------------ |
| ONNX Runtime         | `ort`                                                                    |
| ONNX tensor handling | `ndarray` where appropriate                                              |
| JSON serialization   | `serde`                                                                  |
| JSON parsing         | `serde_json`                                                             |
| CLI parsing          | `clap`                                                                   |
| Audio output         | `cpal`                                                                   |
| WAV writing          | `hound`                                                                  |
| Audio resampling     | `rubato`                                                                 |
| HTTP downloads       | `reqwest`                                                                |
| Hash verification    | `sha2`                                                                   |
| Progress reporting   | Internal event system                                                    |
| Logging              | `tracing`                                                                |
| Error handling       | `thiserror`                                                              |
| Temporary files      | `tempfile`                                                               |
| Concurrent queues    | `crossbeam-channel` or an appropriate bounded ring-buffer implementation |
| UUIDs                | `uuid`                                                                   |

Versions must be pinned in `Cargo.lock`.

The developer may substitute a dependency when a technical reason exists, but the architecture and external contracts must remain unchanged.

## 4.3 ONNX Runtime

Use ONNX Runtime as the inference backend.

CPU execution is mandatory for version 1.

Optional acceleration:

- CoreML on macOS.
- DirectML on Windows.
- CUDA where available and practical.

Do not make hardware acceleration a release dependency.

If an acceleration provider is unavailable:

- Explicit GPU selection must produce a clear error.
- Automatic selection may fall back to CPU.
- A `warning` event must report the fallback.

The executable must report the actual execution provider in its diagnostics and model information.

---

# 5. Model architecture and management

## 5.1 Model asset structure

The model manager must understand the upstream Supertonic 3 asset layout.

Expected assets include:

```
supertonic-3/
    onnx/
        duration_predictor.onnx
        text_encoder.onnx
        vector_estimator.onnx
        vocoder.onnx
        tts.json
        unicode_indexer.json

    voice_styles/
        M1.json
        M2.json
        M3.json
        M4.json
        M5.json
        F1.json
        F2.json
        F3.json
        F4.json
        F5.json

    manifest.json
```

This is the target logical structure. The developer must adapt it to the actual upstream revision if filenames or directory arrangements differ.

## 5.2 Model identifiers

The default model is:

`hf://Supertone/supertonic-3`

Also support a local model directory:

```
supertonic-tts synthesize \
  --model "/path/to/supertonic-3" \
  --text "Hello"
```

The model manager must never silently substitute a different model.

Alternative repositories and quantized checkpoints may be supported later, subject to compatibility and licensing verification.

## 5.3 Cache location

The executable must use an explicit cache directory.

Default:

- macOS: user Application Support or an equivalent application-specific cache location.
- Windows: user Local AppData.

Recommended directory structure:

```
Supertonic/
    models/
        supertonic-3/
            onnx/
            voice_styles/
            manifest.json

    voices/
        narrator.json

    temp/
    logs/
```

Allow an explicit override:

```
--cache-folder <PATH>
```

The cache directory must not depend on an uncontrolled global Hugging Face cache.

The component must pass its configured cache directory to the executable.

## 5.4 Download and verification

Implement:

```
supertonic-tts download-model hf://Supertone/supertonic-3
```

Requirements:

- Download the pinned revision.
- Retrieve all required model graphs.
- Retrieve configuration and Unicode indexer files.
- Retrieve preset voice styles.
- Verify SHA-256 hashes against trusted revision metadata.
- Write into a temporary directory.
- Validate the resulting asset structure.
- Atomically move the completed model into its final cache location.
- Preserve the previous valid model if an update fails.
- Report download progress through JSONL.

Never leave a partially downloaded model marked as available.

## 5.5 Offline operation

Support:

```
--offline
```

When offline:

- No network connections may be attempted.
- A cached model must work normally.
- A missing model must fail immediately with `model_not_cached`.
- No implicit download may occur.
- Custom voice paths must be resolved locally.

The same behaviour must apply through the 4D component.

## 5.6 Model inspection

Implement:

```
supertonic-tts models
supertonic-tts models --cached
supertonic-tts models --cached hf://Supertone/supertonic-3
```

Model information should include:

- Model identifier.
- Revision.
- Local path.
- Availability.
- Asset validation status.
- Supported quantization variants.
- Supported languages.
- Model license identifier.
- Download size, where known.

---

# 6. Voice management

## 6.1 Built-in voices

Support all ten standard voices:

```
M1
M2
M3
M4
M5

F1
F2
F3
F4
F5
```

Do not hard-code assumptions about voice characteristics beyond what upstream documentation supports.

## 6.2 Custom voices

Support custom voice styles exported by Supertonic Voice Builder.

A voice may be specified in three ways:

**Preset:**

```
--voice M1
```

**Custom voice file:**

```
--voice ./voices/narrator.json
```

**Inline style object:**

The JSON request may carry the style object directly.

Inline style support must validate the object against the actual upstream schema.

## 6.3 Voice lookup order

Recommended resolution order:

1. Built-in preset.
2. Explicit filesystem path.
3. Named custom voice in the component voice directory.
4. Otherwise return `voice_not_found`.

Custom voice names must not overwrite preset names.

## 6.4 Voice validation

Validate:

- JSON syntax.
- Required fields.
- Tensor dimensions and data types.
- Model/version compatibility.
- Required style metadata.

A voice created for an incompatible Supertonic model version must fail with `voice_version_mismatch`.

Do not attempt to silently convert incompatible styles.

## 6.5 Voice discovery

Implement:

```
supertonic-tts voices
```

Support JSON output containing:

```
{
  "protocol": 1,
  "voices": [
    {
      "name": "M1",
      "kind": "preset",
      "path": "/model/voice_styles/M1.json"
    },
    {
      "name": "narrator",
      "kind": "custom",
      "path": "/cache/voices/narrator.json"
    }
  ]
}
```

The 4D method `listVoices()` must return an equivalent collection.

---

# 7. Language support

Support the complete language set published for the pinned Supertonic 3 model.

The expected codes are:

```
en ko ja ar bg cs da de el es et fi fr hi hr
hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi
```

Also support:

```
na
```

The `na` option represents the upstream language-agnostic mode.

The developer must verify the complete language list against the pinned model revision.

Do not assume that all language codes necessarily have identical text normalization behaviour.

Implement:

```
supertonic-tts languages
```

The output should contain:

- Language code.
- Display name.
- Availability.
- Model compatibility.

An unsupported language must produce:

`unsupported_language`

Do not silently substitute English.

---

# 8. Speech controls

## 8.1 Speed

Expose a user-facing `rate`/`speed` parameter.

The native Supertonic parameter is `speed`.

Recommended public default:

`1.05`

Recommended normal operating range:

`0.9–1.5`

Accept a broader validated range only if supported by the upstream implementation.

The mapping must be implemented in one adapter function.

Do not create inconsistent interpretations of `rate` and `speed` across the CLI and 4D APIs.

For Phonon compatibility, `rate` may be accepted as an alias for `speed`.

If both are specified in one request, return `invalid_request`.

Document the mapping explicitly. A value of 1.0 must not be assumed to mean the same thing across different TTS engines.

## 8.2 Denoising steps

Expose:

```
steps
```

Map internally to the upstream `total_step` parameter.

Default:

`8`

Higher values generally trade inference time for synthesis quality.

The exact accepted range must be verified against the pinned upstream implementation.

Do not silently clamp invalid values.

## 8.3 Text chunking

Expose:

```
chunking
```

Default:

`true`

Long text should be split into manageable linguistic units before inference.

The chunker should:

- Prefer sentence boundaries.
- Preserve punctuation.
- Preserve expression tags.
- Avoid splitting inside a tag.
- Respect language-specific text boundaries.
- Avoid creating empty chunks.
- Preserve the original text order.
- Minimize unnatural pauses.

The implementation should support a configurable maximum chunk length, subject to the upstream API.

An optional silence duration between chunks may be exposed.

Recommended initial default:

`0.3` seconds.

The exact chunking algorithm must be tested with Japanese, Korean, English and other supported languages.

## 8.4 Expression tags

Pass supported Supertonic expression tags through to the model.

Examples:

```
<laugh>
<breath>
<sigh>
```

Do not advertise full SSML support.

Provide:

```
tags = keep | strip
```

Default:

`keep`

`keep` preserves supported expression tags.

`strip` removes recognized expression tags before synthesis.

Unknown or malformed tags must be handled consistently and reported through warnings or a stable validation error.

Never silently reinterpret an unsupported tag as a supported one.

---

# 9. Audio architecture

## 9.1 Canonical audio format

Use the actual model output as the canonical internal audio representation.

The expected format is:

- Mono.
- Float32 PCM internally.
- 44,100 Hz.

Verify this using a real ONNX inference, rather than assuming the model card's WAV format describes the intermediate vocoder output.

## 9.2 Output formats

Version 1 must support WAV output:

- PCM16.
- Mono.
- 44.1 kHz by default.

Allow an optional output sample-rate conversion.

For example:

```
--output-sample-rate 24000
```

This is useful when combining generated audio with existing Phonon output.

Resampling must happen once per output branch, not repeatedly between chunks.

Additional WAV formats can be considered later.

## 9.3 Output modes

Three output modes are mandatory.

| Mode     | Behaviour                                    |
| -------- | -------------------------------------------- |
| `file`   | Write generated audio to a WAV file          |
| `device` | Play generated audio through an audio device |
| `both`   | Write and play the same generated audio      |

The `both` mode must use one inference operation.

It must not synthesize twice.

## 9.4 PCM distribution

Implement a PCM distributor that forwards generated samples to independent sinks.

```
                  ONNX VOCODER
                       |
                       |
                   PCM stream
                       |
                 Distributor
                       |
              +--------+--------+
              |                 |
           WAV Writer       Playback Queue
              |                 |
           WAV file            CPAL
```

The distributor must support:

- Independent sink lifecycles.
- Bounded playback queues.
- Back-pressure handling.
- Device-format conversion.
- Resampling.
- Cancellation.
- Accurate output metrics.

If the playback queue remains blocked beyond the configured limit, fail with:

`audio_backpressure`

Do not allow unbounded memory growth.

## 9.5 WAV writing

Write to a temporary file while synthesis is in progress.

Example:

```
speech.wav.tmp
```

After successful completion:

1. Finalize the WAV header.
2. Flush buffers.
3. Close the file.
4. Atomically rename it to the requested destination.

If synthesis fails, follow the configured partial-file policy.

Never delete or overwrite caller-owned files without explicit permission.

## 9.6 Audio device output

Use CPAL.

Implement:

- Device enumeration.
- Default-device selection.
- Explicit device selection.
- Sample-rate conversion.
- Channel mapping.
- Device-disconnection handling.
- Playback queue monitoring.
- Underrun reporting.

The playback implementation must not depend on 4D's `PLAY` command.

## 9.7 Playback and recording

The following must produce identical generated PCM data:

```
file
device
both
```

In `both` mode, the same generated PCM stream must feed the WAV writer and playback queue.

The file and device may require different resampling or channel conversion, but the underlying synthesis must occur only once.

---

# 10. Streaming and latency

This is an important architectural requirement.

Supertonic 3 must not be described as providing token-by-token or frame-by-frame streaming unless the underlying inference pipeline actually supports it.

The initial implementation should use **incremental text-chunk synthesis**.

## 10.1 Chunk-based streaming

The pipeline should operate as follows:

```
Long text
   |
   v
Language-aware text chunker
   |
   +---- Chunk 1
   |       |
   |       v
   |   ONNX inference
   |       |
   |       v
   |   First usable PCM
   |       |
   |       +---- WAV writer
   |       |
   |       +---- Playback queue
   |
   +---- Chunk 2
   |       |
   |       v
   |   ONNX inference
   |       |
   |       v
   |   PCM
   |
   +---- Chunk 3
           |
           v
       ONNX inference
           |
           v
          PCM
```

Playback should start as soon as the first chunk has been synthesized and enough audio is available to begin playback.

The next chunks should be synthesized while the previous chunks are being played, where resources permit.

## 10.2 First-audio event

Emit:

`first_audio`

when the first usable PCM samples have reached the output distributor.

Report:

- Time from request acceptance.
- First chunk index.
- Sample rate.
- Number of generated samples, if available.

This metric is effectively time to first audio (TTFA).

## 10.3 Latency requirements

Measure:

- Request acceptance latency.
- Model loading time.
- First-audio latency.
- Per-chunk synthesis time.
- Total synthesis time.
- Playback underruns.
- Real-time factor.

Do not claim that Supertonic is real-time capable on all devices until benchmarks demonstrate it.

## 10.4 Chunking limitations

The developer must investigate the actual upstream implementation to determine whether the ONNX pipeline can emit useful PCM before completing a complete text chunk.

If synthesis is only available after a chunk finishes, document this honestly.

The component must distinguish between:

- Incremental text-chunk streaming.
- Continuous audio-frame streaming.

Version 1 requires the former where technically possible. The latter is not to be fabricated through progress events.

---

# 11. CLI design

## 11.1 Executable

The native executable must be named:

`supertonic-tts`

It must work independently of 4D.

The CLI is the public native interface to the engine.

## 11.2 Command structure

Use the following command layout:

```
supertonic-tts [GLOBAL OPTIONS] <COMMAND> [OPTIONS]
```

Required commands:

| Command            | Purpose                                 |
| ------------------ | --------------------------------------- |
| `synthesize`       | Generate audio                          |
| `speak`            | Generate and play audio                 |
| `speak-to-file`    | Asynchronous file synthesis             |
| `speak-and-record` | Play and record from one inference      |
| `play`             | Play an existing audio file             |
| `synthesize-batch` | Batch synthesis                         |
| `serve`            | Start persistent worker                 |
| `voices`           | List voices                             |
| `languages`        | List languages                          |
| `devices`          | List audio devices                      |
| `models`           | List installed models                   |
| `download-model`   | Download model assets                   |
| `clear-cache`      | Clear cached model assets               |
| `status`           | Inspect job status                      |
| `version`          | Display version information             |
| `doctor`           | Diagnose runtime and model installation |

## 11.3 Global options

```
--model <MODEL>
--cache-folder <PATH>
--offline
--device <cpu|gpu|auto>
--threads <N>
--quantization <fp32|fp16|int8>
--format <jsonl|text>
--log-level <error|warn|info|debug>
--request <FILE|->
--help
--version
```

Quantization options must only be accepted when the corresponding ONNX assets actually exist and have been validated.

Do not create fake quantization support by passing an arbitrary label to ONNX Runtime.

## 11.4 Synthesis options

```
--language <CODE>
--voice <NAME|PATH>
--rate <FLOAT>
--speed <FLOAT>
--steps <INTEGER>
--chunking
--no-chunking
--tags <keep|strip>
--seed <INTEGER>
```

`--rate` and `--speed` are aliases.

## 11.5 Output options

```
--output-mode <file|device|both>
--output-file <PATH>
--output-device <NAME|ID>
--output-sample-rate <HZ>
--overwrite
```

Output options must be validated before starting inference.

## 11.6 Text input

Support three ways of supplying text.

**Literal:**

```
supertonic-tts synthesize "Hello world" output.wav
```

**Standard input:**

```
cat input.txt | supertonic-tts synthesize - output.wav
```

**File input:**

```
supertonic-tts synthesize @input.txt output.wav
```

The file must be decoded as UTF-8.

Long text must not depend on operating-system command-line length limits.

For programmatic use, prefer `--request` and JSON on stdin.

## 11.7 CLI examples

Japanese synthesis:

```
supertonic-tts synthesize \
  "こんにちは、世界。" \
  hello.wav \
  --language ja \
  --voice F1
```

Custom voice:

```
supertonic-tts synthesize \
  @intro.txt \
  intro.wav \
  --language en \
  --voice ./voices/narrator.json \
  --rate 1.2
```

Higher quality:

```
supertonic-tts synthesize \
  "Hello from Supertonic." \
  hello.wav \
  --steps 12
```

Playback:

```
supertonic-tts speak \
  "Hello from Supertonic." \
  --voice M1
```

Playback and recording:

```
supertonic-tts speak-and-record \
  "This audio is being played and recorded." \
  recording.wav
```

Offline:

```
supertonic-tts synthesize \
  "Offline synthesis." \
  output.wav \
  --offline
```

Persistent worker:

```
supertonic-tts serve \
  --model hf://Supertone/supertonic-3 \
  --device auto
```

## 11.8 Command aliases

The following commands should be aliases of the same underlying request implementation:

- `synthesize` sets output mode to `file`.
- `speak` sets output mode to `device`.
- `speak-and-record` sets output mode to `both`.

The native API must not contain three separate synthesis implementations.

---

# 12. JSON request protocol

The CLI and 4D component must share one request schema.

Use the Phonon protocol version:

`protocol: 1`

## 12.1 Request example

```
{
  "protocol": 1,
  "engine": "supertonic",
  "request_id": "request-uuid",
  "operation": "synthesize",
  "text": "Hello <laugh> world",
  "model": "hf://Supertone/supertonic-3",
  "language": "en",
  "voice": "M1",
  "rate": 1.05,
  "steps": 8,
  "chunking": true,
  "tags": "keep",
  "seed": null,
  "timeout": 300,
  "output": {
    "mode": "both",
    "file": "/tmp/output.wav",
    "device": null,
    "sampleRate": 44100
  }
}
```

## 12.2 Schema rules

- `protocol` is mandatory.
- `engine` identifies the synthesis backend.
- `request_id` uniquely identifies the request.
- `operation` identifies the operation.
- `text` contains UTF-8 input.
- `language` selects the model language.
- `voice` identifies a preset, path or inline style object.
- `rate` maps to the upstream speed parameter.
- `steps` maps to the upstream denoising step parameter.
- `chunking` controls automatic text splitting.
- `tags` controls expression tag handling.
- `seed` is optional and only supported when deterministic seeding is verified.
- `output` describes output destinations.

If `engine` is supplied and does not match, return:

`engine_mismatch`

Unknown optional fields should not be silently accepted if they can alter expected behaviour.

## 12.3 Configuration precedence

For CLI requests:

1. Built-in defaults.
2. `SUPERTONIC_*` environment variables.
3. JSON request.
4. Explicit command-line flags.

For the 4D class:

1. Built-in defaults.
2. Constructor options.
3. Setter methods.
4. Per-call options.

The CLI and 4D implementations must use the same validation rules.

---

# 13. JSONL event protocol

stdout must contain only JSON Lines.

Each event is a complete JSON object on one line.

Every event must include:

```
{
  "protocol": 1,
  "event": "event_name",
  "ts": 1765861200123
}
```

Use Unix epoch milliseconds for `ts`.

## 13.1 Events

| Event                | Purpose                    |
| -------------------- | -------------------------- |
| `accepted`           | Request accepted           |
| `model_loaded`       | ONNX model loaded          |
| `voice_style_loaded` | Voice resolved             |
| `synthesis_started`  | Inference started          |
| `first_audio`        | First usable PCM available |
| `playing`            | Playback started           |
| `progress`           | Chunk or batch progress    |
| `warning`            | Non-fatal issue            |
| `completed`          | Successful completion      |
| `cancelled`          | Job cancelled              |
| `error`              | Job failed                 |

## 13.2 Example

```
{"protocol":1,"event":"accepted","request_id":"r1","job_id":"j1","ts":1765861200000}
{"protocol":1,"event":"model_loaded","job_id":"j1","model":"supertonic-3","ms":1200,"ts":1765861201200}
{"protocol":1,"event":"synthesis_started","job_id":"j1","ts":1765861201210}
{"protocol":1,"event":"first_audio","job_id":"j1","ms":850,"chunk":1,"ts":1765861202060}
{"protocol":1,"event":"progress","job_id":"j1","chunk":1,"chunks":3,"ts":1765861202060}
{"protocol":1,"event":"progress","job_id":"j1","chunk":2,"chunks":3,"ts":1765861202500}
{"protocol":1,"event":"completed","job_id":"j1","duration":3.2,"samples":141120,"sampleRate":44100,"rtf":0.12,"ts":1765861203000}
```

Fields specific to a particular event may be omitted when unavailable.

Do not invent performance metrics.

## 13.3 stdout and stderr separation

stdout:

- JSONL events only.
- No startup banners.
- No human-readable progress bars.
- No debug output.
- No compiler or runtime diagnostics.

stderr:

- Human-readable diagnostics.
- Debug logs.
- Warnings for developers.
- ONNX Runtime diagnostics where appropriate.

## 13.4 Unknown events

Clients must ignore unknown events rather than terminate.

This allows backward-compatible protocol extensions.

---

# 14. Persistent worker

The persistent worker is the recommended 4D backend.

Command:

```
supertonic-tts serve
```

The worker must:

1. Start once.
2. Initialize the runtime.
3. Load the selected model.
4. Keep ONNX sessions alive.
5. Accept multiple requests.
6. Maintain job state.
7. Process cancellation requests.
8. Emit JSONL events.
9. Shut down cleanly.

## 14.1 Input protocol

One JSON object per line.

A synthesis request:

```
{
  "protocol": 1,
  "request_id": "r1",
  "operation": "synthesize",
  "text": "Hello world",
  "voice": "M1"
}
```

Cancellation:

```
{
  "protocol": 1,
  "operation": "cancel",
  "job_id": "j1"
}
```

Status:

```
{
  "protocol": 1,
  "operation": "status",
  "job_id": "j1"
}
```

Shutdown:

```
{
  "protocol": 1,
  "operation": "shutdown"
}
```

## 14.2 Worker concurrency

Version 1 should default to one active synthesis operation per worker.

Additional requests may be queued.

Playback must not overlap by default.

The implementation must avoid accidental contention between multiple jobs attempting to access the same audio device.

Design the internal job manager so that concurrency can be extended later.

## 14.3 Model switching

Session-level settings include:

- Model.
- Quantization.
- Device provider.
- Thread configuration.
- Cache directory.

If a session-level setting changes, reload the necessary runtime resources safely.

Do not restart the worker unnecessarily for per-request changes such as language, voice or speed.

---

# 15. Batch synthesis

Provide:

```
supertonic-tts synthesize-batch
```

The batch request must accept an array of items.

Example:

```
{
  "protocol": 1,
  "operation": "synthesize-batch",
  "items": [
    {
      "text": "Hello.",
      "language": "en",
      "voice": "M1",
      "file": "hello.wav"
    },
    {
      "text": "こんにちは。",
      "language": "ja",
      "voice": "F1",
      "file": "japanese.wav"
    }
  ]
}
```

Requirements:

- One job identifier for the batch.
- One model load per compatible session.
- Per-item language and voice overrides.
- Per-item output files.
- Progress events with item index.
- Cancellation.
- Structured item-level errors.
- Summary result.

Do not force all items to use the same language or voice.

Batch inference and long-text chunking are separate concerns. The implementation must preserve this distinction.

---

# 16. Public 4D API

The public namespace must be:

`cs.Supertonic.TTS`

The API should mirror Phonon method names and parameter ordering as closely as possible.

## 16.1 Constructor

```
var $tts : cs.Supertonic.TTS

$tts:=cs.Supertonic.TTS.new({
    backend: "server";
    model: "hf://Supertone/supertonic-3";
    language: "en";
    voice: "M1";
    rate: 1.05;
    steps: 8;
    chunking: True;
    tags: "keep";
    threads: 0;
    device: "cpu";
    offline: False;
    timeout: 300;
    cacheFolder: Folder(fk user preferences folder).folder("Supertonic")
})
```

The constructor must validate all options.

The default backend should be `server`.

## 16.2 Configuration methods

Implement:

```
setBackend($backend)
setModel($model)
setLanguage($language)
setVoice($voice)
setRate($rate)
setSpeed($speed)
setSteps($steps)
setChunking($enabled)
setTags($mode)
setQuantization($quantization)
setThreads($threads)
setDevice($device)
setCacheFolder($folder)
setOffline($enabled)
```

Each setter should return `This` to allow chaining.

`setRate()` and `setSpeed()` must share the same underlying value.

`setQuantization()` must validate actual model availability.

## 16.3 Synthesis methods

### File synthesis

```
$result:=$tts.synthesize(
    "Hello world";
    $file;
    {voice: "M1"; steps: 8}
)
```

Blocking method.

Returns a result envelope.

### Playback

```
$job:=$tts.speak(
    "Hello world";
    {language: "en"; voice: "M1"}
)
```

Asynchronous method.

Returns a job object.

### File synthesis asynchronously

```
$job:=$tts.speakToFile(
    "Hello world";
    $file;
    {voice: "F1"}
)
```

### Playback and recording

```
$job:=$tts.speakAndRecord(
    "Hello world";
    $file;
    {voice: "M1"}
)
```

This must perform one inference and distribute the generated audio to both outputs.

### Playback of an existing file

```
$job:=$tts.play($file; {device: "default"})
```

This operation must not invoke TTS inference.

## 16.4 Job object

Every asynchronous synthesis method must return a job handle.

Public properties:

```
id
```

Methods:

```
$job.status()
$job.wait($timeout)
$job.stop()
$job.cancel()
$job.isFinished()
$job.result()
```

The job must expose meaningful status information.

Suggested states:

```
queued
initializing
loading_model
running
playing
completed
cancelled
failed
```

Terminal states:

- `completed`
- `cancelled`
- `failed`

A terminal job must not transition back into an active state.

## 16.5 Component-level job management

Implement:

```
$tts.getStatus($id)
$tts.stop($id)
$tts.stopAll()
```

Cancellation must be sent to the worker by job ID.

Do not rely solely on terminating the entire worker process.

## 16.6 Discovery and maintenance

Implement:

```
$tts.listVoices()
$tts.listDevices()
$tts.listLanguages()
$tts.listModels()

$tts.downloadModel($uri)
$tts.isModelCached($uri)
$tts.clearModelCache()

$tts.version()
$tts.doctor()
$tts.terminate()
```

`terminate()` must stop active jobs according to the documented shutdown policy and release all worker resources.

---

# 17. Option schema

Maintain one authoritative option schema.

The 4D API, JSON request and CLI must agree on names and semantics.

| Option              | Type         | Default                       | Scope   |
| ------------------- | ------------ | ----------------------------- | ------- |
| `backend`           | text         | `server`                      | 4D      |
| `model`             | text         | `hf://Supertone/supertonic-3` | Session |
| `language`          | text         | `en`                          | Call    |
| `voice`             | text/object  | `M1`                          | Call    |
| `rate`              | real         | `1.05`                        | Call    |
| `steps`             | integer      | `8`                           | Call    |
| `chunking`          | boolean      | `true`                        | Call    |
| `tags`              | text         | `keep`                        | Call    |
| `quantization`      | text         | `fp32`                        | Session |
| `device`            | text         | `cpu`                         | Session |
| `threads`           | integer      | `0`                           | Session |
| `cacheFolder`       | text         | Platform default              | Session |
| `offline`           | boolean      | `false`                       | Session |
| `timeout`           | integer      | `300`                         | Call    |
| `output.mode`       | text         | Method dependent              | Call    |
| `output.file`       | text         | None                          | Call    |
| `output.device`     | text         | Default device                | Call    |
| `output.sampleRate` | integer      | `44100`                       | Call    |
| `seed`              | integer/null | Random                        | Call    |

A seed must only be accepted as deterministic when the upstream ONNX implementation exposes the required noise input and the implementation actually honours it.

Unsupported or irrelevant shared Phonon options must produce a warning where compatibility requires accepting them. They must not be silently represented as functional Supertonic features.

---

# 18. Result envelope

All synchronous operations must return a consistent envelope.

Success:

```
{
  "ok": true,
  "value": {
    "file": "/path/hello.wav",
    "duration": 2.41,
    "sampleRate": 44100,
    "channels": 1,
    "samples": 106281,
    "chunks": 1,
    "rtf": 0.06
  },
  "error": null
}
```

Failure:

```
{
  "ok": false,
  "value": null,
  "error": {
    "code": "unsupported_language",
    "message": "The requested language is not supported.",
    "details": {}
  }
}
```

The `ok` field must always be present.

The `value` field must be null on failure.

The `error` field must be null on success.

Never return inconsistent result shapes for different synthesis methods.

---

# 19. Error handling

Use stable, machine-readable error codes.

Preserve the established Phonon error conventions wherever applicable.

| Error                      | Meaning                                    |
| -------------------------- | ------------------------------------------ |
| `invalid_argument`         | Invalid argument                           |
| `invalid_request`          | Invalid request or JSON                    |
| `empty_text`               | Empty input                                |
| `unsupported_platform`     | Unsupported operating system               |
| `unsupported_architecture` | Unsupported CPU architecture               |
| `missing_executable`       | Native executable missing                  |
| `launch_failed`            | Failed to start process                    |
| `protocol_mismatch`        | Incompatible protocol                      |
| `model_not_found`          | Model identifier or path invalid           |
| `model_not_cached`         | Model unavailable offline                  |
| `model_download_failed`    | Model download failure                     |
| `model_load_failed`        | ONNX model loading failure                 |
| `voice_not_found`          | Voice unavailable                          |
| `voice_style_invalid`      | Invalid voice JSON                         |
| `voice_version_mismatch`   | Incompatible voice version                 |
| `unsupported_language`     | Unsupported language                       |
| `quantization_unavailable` | Requested ONNX variant unavailable         |
| `gpu_unavailable`          | Explicit acceleration provider unavailable |
| `unsupported_format`       | Unsupported output format                  |
| `output_file_error`        | File write failure                         |
| `device_not_found`         | Output device unavailable                  |
| `device_error`             | Audio device failure                       |
| `audio_backpressure`       | Playback queue blocked                     |
| `cancelled`                | Job cancelled                              |
| `timeout`                  | Job timed out                              |
| `process_terminated`       | Worker exited unexpectedly                 |
| `engine_mismatch`          | Incorrect engine identifier                |
| `backend_error`            | Backend failure                            |
| `internal_error`           | Unexpected internal failure                |

Error messages must be useful to developers.

Do not expose credentials, private tokens or unnecessary sensitive filesystem information.

---

# 20. Process management

Follow the Phonon process-management design.

The 4D component must use `4D.SystemWorker`.

## 20.1 Executable resolution

Resolve executables only from the component's bundled resource directories.

Do not search arbitrary system locations or execute an unrelated binary found on PATH.

## 20.2 Process communication

Use stdin and stdout pipes.

For one-shot execution, prefer a JSON request supplied through stdin.

Do not concatenate user text into a command string.

For persistent execution, send one JSON object per line.

## 20.3 JSONL parser

The process wrapper must:

- Handle partial lines.
- Handle multiple lines in one data callback.
- Handle CRLF.
- Handle UTF-8.
- Handle large events.
- Ignore unknown events.
- Detect malformed JSON.
- Route stderr separately.
- Detect unexpected process exit.

Do not assume that a single `SystemWorker` data callback contains exactly one JSON object.

## 20.4 Timeouts and cleanup

Implement:

- Request timeout.
- Process startup timeout.
- Model loading timeout.
- Graceful shutdown.
- Forced termination fallback.
- Temporary-file cleanup.
- Worker restart after unexpected termination.
- Orphan-process prevention.

---

# 21. 4D component structure

Use `miyako/4d-component-template`.

Proposed layout:

```
Supertonic.4dbase/
│
├── Project/
│   └── Sources/
│       ├── Classes/
│       │   ├── TTS.4dm
│       │   ├── _Settings.4dm
│       │   ├── _CLI.4dm
│       │   ├── _Process.4dm
│       │   ├── _WorkerController.4dm
│       │   ├── _Job.4dm
│       │   └── _ModelManager.4dm
│       │
│       └── Methods/
│           ├── TEST_TTS.4dm
│           └── _CaptureError.4dm
│
├── Resources/
│   ├── bin/
│   │   ├── macOS/
│   │   │   └── supertonic-tts
│   │   └── Windows/
│   │       └── supertonic-tts.exe
│   │
│   ├── models/
│   │   └── supertonic-3/
│   │
│   ├── voices/
│   │
│   └── licenses/
│       ├── OPENRAIL-M.txt
│       └── THIRD-PARTY-NOTICES.txt
│
├── rust/
│   ├── Cargo.toml
│   ├── Cargo.lock
│   └── src/
│       ├── main.rs
│       ├── cli/
│       ├── protocol/
│       ├── engine/
│       ├── model/
│       ├── voice/
│       ├── audio/
│       ├── jobs/
│       └── errors/
│
├── Documentation/
│   ├── Architecture.md
│   ├── CLI.md
│   ├── API.md
│   ├── Troubleshooting.md
│   └── Licensing.md
│
├── tests/
│   ├── cli/
│   ├── protocol/
│   ├── engine/
│   ├── audio/
│   └── host/
│
├── README.md
├── LICENSE
└── template.json
```

The final project metadata and directory names must follow the actual 4D template conventions.

The native Rust implementation should remain independently buildable.

---

# 22. Platform requirements

## 22.1 macOS

Build a Universal executable containing:

- arm64
- x86_64

Use a reproducible build process.

Verify both architectures with `lipo` and test each architecture independently.

Ensure that ONNX Runtime and any bundled native dependencies are compatible with both architectures.

The component must work on Apple Silicon and Intel Macs.

## 22.2 Windows

Target:

- Windows x64.
- MSVC toolchain.

The executable must be:

`supertonic-tts.exe`

Verify:

- ONNX Runtime loading.
- CPAL output.
- Unicode text input.
- Japanese filesystem paths.
- Long request input.
- Cancellation.
- Correct process termination.

## 22.3 Packaging

The normal component release must not include model weights by default.

The model is downloaded separately or supplied through an optional offline/bundled edition.

Release packages must include:

- Correct platform executable.
- Runtime dependencies.
- License notices.
- Version metadata.
- Documentation.

No network access should be required for synthesis after the required model assets are available.

---

# 23. Security and privacy

All inference should take place locally.

User text must not be transmitted to external services.

Network access is permitted only for explicitly requested model or asset acquisition.

Requirements:

- No automatic telemetry.
- No text logging by default.
- No hidden network requests.
- No credentials in diagnostic output.
- Validate downloaded files.
- Use atomic model installation.
- Restrict temporary files to the application cache.
- Clean up temporary files.
- Never execute user-supplied shell fragments.
- Avoid exposing a network listening socket.

The default worker communication must use local process pipes.

---

# 24. Licensing

Supertonic 3 model weights are distributed under OpenRAIL-M.

The Supertonic sample code is identified as MIT licensed.

These are separate licensing considerations.

The developer must:

1. Include the applicable model license notice.
2. Include relevant third-party notices.
3. Display model license metadata through `version()` and `doctor()`.
4. Preserve upstream attribution.
5. Make license information available to downstream application developers.
6. Never silently substitute models with different licensing terms.

Do not represent the entire project as MIT merely because some upstream code or the native wrapper is MIT licensed.

The final redistribution and commercial-use implications must be reviewed against the actual license files and applicable restrictions.

---

# 25. Testing strategy

Testing must cover the executable independently and the 4D integration.

## 25.1 CLI tests

Test:

- Help.
- Version.
- Invalid commands.
- Invalid options.
- JSON requests.
- stdin text.
- File text.
- UTF-8 text.
- Long text.
- Missing models.
- Offline mode.
- Model downloading.
- Voice selection.
- Custom voices.
- Unsupported languages.
- Invalid steps.
- Invalid speed.
- File output.
- Playback.
- Both mode.
- Cancellation.
- Batch synthesis.

## 25.2 Protocol tests

Verify:

- Every event is valid JSON.
- Every event is a single line.
- stdout contains no diagnostic text.
- stderr contains no protocol events.
- Event ordering is valid.
- Unknown events do not crash clients.
- Request identifiers are preserved.
- Cancellation is correctly routed.
- Protocol version mismatch is reported.

Create protocol contract tests that compare the implementation with the conventions used by Phonon.

## 25.3 Model tests

Test:

- All four ONNX graphs.
- Required configuration files.
- Voice-style loading.
- Custom voice loading.
- Model version mismatch.
- All supported language codes.
- At minimum, detailed synthesis tests for English, Japanese, Korean and German.
- Expression tags.
- Different denoising step counts.
- Different speech speeds.

## 25.4 Audio tests

Test:

- WAV header correctness.
- Sample rate.
- Channel count.
- Sample count.
- File finalization.
- Resampling.
- Playback initialization.
- Device switching.
- Playback cancellation.
- Back-pressure.
- Both-mode single-inference behaviour.
- Output consistency between file and playback paths.

## 25.5 4D integration tests

Verify:

- Constructor.
- All setters.
- Method parameter ordering.
- Synchronous synthesis.
- Asynchronous synthesis.
- Job state transitions.
- Job cancellation.
- Model discovery.
- Voice discovery.
- Device discovery.
- Worker startup.
- Worker shutdown.
- Unexpected process exit.
- Unicode.
- Long text.

## 25.6 Acceptance criteria

The project is not complete until all the following work:

- Standalone executable runs without Python.
- CPU inference works on macOS arm64.
- CPU inference works on macOS x86_64.
- CPU inference works on Windows x64.
- English synthesis works.
- Japanese synthesis works.
- Korean synthesis works.
- All supported languages are validated.
- Preset voices work.
- Custom voice JSON works.
- Expression tags work.
- WAV generation works.
- Device playback works.
- Simultaneous playback and recording works from one inference.
- Chunk-based first-audio delivery works.
- Jobs can be cancelled.
- Persistent worker reuses loaded models.
- Batch synthesis works.
- Model downloads are verified.
- Offline operation works.
- JSONL protocol tests pass.
- 4D component works independently of development tools.
- All license notices are included.

---

# 26. Implementation sequence

Implement the project in the following order.

## Phase 1 — Upstream investigation

Before writing the complete inference engine:

1. Pin the Supertonic 3 repository revision.
2. Inspect the official ONNX example.
3. Record exact graph filenames.
4. Record graph input and output tensor names.
5. Record tensor dimensions and data types.
6. Verify the voice-style JSON schema.
7. Verify the actual sample rate and audio output.
8. Verify supported language codes.
9. Verify expression tags.
10. Verify how speed and denoising steps are applied.

Produce a short technical verification report.

Do not proceed based on assumed ONNX tensor signatures.

## Phase 2 — Minimal Rust inference

Build a minimal executable that:

1. Loads the four ONNX graphs.
2. Loads the required configuration.
3. Loads a preset voice.
4. Synthesizes English text.
5. Synthesizes Japanese text.
6. Produces valid PCM audio.
7. Writes a WAV file.

This phase proves that a native Rust implementation is viable without Python.

## Phase 3 — Audio subsystem

Implement:

1. WAV writer.
2. CPAL playback.
3. PCM distributor.
4. Resampling.
5. Bounded playback queue.
6. Back-pressure handling.
7. Simultaneous playback and recording.

Prove that both output paths receive the same generated audio.

## Phase 4 — Text chunking and jobs

Implement:

1. Language-aware chunking.
2. Expression-tag preservation.
3. Incremental chunk synthesis.
4. First-audio events.
5. Progress reporting.
6. Job state management.
7. Cancellation.
8. Timeouts.

Measure first-audio latency and real-time factor.

## Phase 5 — CLI and protocol

Implement:

1. `clap` command structure.
2. Shared request schema.
3. JSONL event writer.
4. JSONL request parser.
5. stdout/stderr separation.
6. Discovery commands.
7. Model management.
8. Batch synthesis.
9. Persistent worker.

The CLI must be fully usable before integrating it with 4D.

## Phase 6 — 4D component

Implement:

1. Project from `4d-component-template`.
2. `cs.Supertonic.TTS`.
3. Settings and validation.
4. CLI backend.
5. Persistent worker controller.
6. JSONL parser.
7. Job object.
8. Model and voice discovery.
9. Error translation.
10. Lifecycle management.

Reuse the Phonon process and job architecture where practical.

## Phase 7 — Platform builds

Produce:

- macOS Universal binary.
- Windows x64 binary.

Run the full acceptance matrix on actual target systems.

## Phase 8 — Documentation and release

Produce:

- README.
- CLI reference.
- 4D API reference.
- Architecture documentation.
- Troubleshooting guide.
- Licensing documentation.
- Build instructions.
- Test report.

Publish versioned executable artifacts and the completed 4D component.

---

# 27. Important implementation decisions

The following decisions are mandatory for the initial architecture.

| Subject             | Decision                      |
| ------------------- | ----------------------------- |
| Native language     | Rust                          |
| Inference           | ONNX Runtime                  |
| Audio output        | CPAL                          |
| WAV                 | Hound or equivalent           |
| CLI                 | Clap                          |
| Protocol            | Version 1 JSONL               |
| Public 4D class     | `cs.Supertonic.TTS`           |
| Executable          | `supertonic-tts`              |
| Default model       | `hf://Supertone/supertonic-3` |
| Default backend     | Persistent worker             |
| Default language    | `en`                          |
| Default voice       | `M1`                          |
| Default speed       | `1.05`                        |
| Default steps       | `8`                           |
| Default chunking    | Enabled                       |
| Default tags        | `keep`                        |
| Default audio       | Mono, 44.1 kHz                |
| Default file format | PCM16 WAV                     |
| Default execution   | CPU                           |
| Model storage       | Component-specific cache      |
| Python dependency   | None                          |
| macOS               | Universal                     |
| Windows             | x64                           |

---

# 28. Technical questions that must be verified

These are implementation verification tasks, not reasons to postpone the overall architecture.

### A. ONNX interface

- Exact graph names.
- Input/output tensor signatures.
- Required execution order.
- Intermediate tensor shapes.
- Dynamic dimensions.
- Actual vocoder output format.

### B. Speed and steps

- Exact accepted speed range.
- Exact accepted denoising step range.
- Whether the values are passed directly or require normalization.
- Reproducibility and random noise behaviour.

### C. Streaming

- Whether inference can produce partial audio from a single text chunk.
- Whether only completed text chunks can produce PCM.
- Whether multiple chunks can be synthesized concurrently.
- Optimal first-chunk length.
- Language-specific chunking behaviour.

### D. Voice styles

- Exact JSON structure.
- Compatibility/version metadata.
- Whether inline style objects can be accepted without temporary files.
- Whether all preset styles are included in the model repository.

### E. Quantization

- Which quantized ONNX assets actually exist.
- Their accuracy and performance.
- Whether all graphs support the same quantization variant.

### F. Acceleration

- `ort` support for CoreML.
- `ort` support for DirectML.
- Runtime packaging requirements.
- CPU fallback behaviour.

### G. Deterministic generation

- Whether the ONNX graphs expose the required noise input.
- Whether a user-specified seed can be implemented consistently.

The developer must document the results of these investigations.

---

# 29. Definition of done

The finished project must be a genuine native Supertonic 3 implementation, not a Python wrapper disguised as a CLI.

A developer must be able to:

1. Build `supertonic-tts` from the repository.
2. Download and validate the model.
3. Run synthesis from a terminal.
4. Use preset and custom voices.
5. Generate WAV files.
6. Play audio directly.
7. Play and record simultaneously.
8. Run long text through chunk-based synthesis.
9. Monitor progress and first-audio latency.
10. Cancel jobs.
11. Keep a model loaded in a persistent worker.
12. Use the same executable from 4D.
13. Use the 4D class without knowing anything about ONNX Runtime or CPAL.
14. Run the implementation on both supported operating systems.

The native CLI and 4D component must behave as two interfaces to the same engine.

**This is the central architectural requirement of the project.**

## **Final recommendations**

I would keep the following decisions firm:

1. **Rust rather than C++ or Python.** It provides the cleanest opportunity to reuse the architecture and tooling from Phonon.
2. **One executable, two interfaces.** The terminal and 4D component must communicate with the same engine.
3. **Persistent worker as the default.** Loading four ONNX graphs for every utterance would be wasteful.
4. **One PCM distributor.** This is essential for reliable simultaneous playback and recording.
5. **Chunk-based streaming.** Do not promise frame-level streaming unless the actual ONNX implementation supports it.
6. **Do not bundle model weights by default.** Keep the component lightweight and let users manage model installation.
7. **Preserve Phonon compatibility.** Reuse its public API conventions, process management, job lifecycle, error handling and protocol wherever possible.

**One particularly important instruction:** Have the developer complete Phase 1 and demonstrate native Rust inference before committing to the full implementation. This will expose any incompatibilities between the official ONNX pipeline and the proposed native implementation early.

The document is intentionally written as an implementation specification rather than merely an architectural proposal.