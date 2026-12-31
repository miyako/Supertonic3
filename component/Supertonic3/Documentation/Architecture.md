# Supertonic 3 Architecture & Phase 1 Verification Report

## Overview

`Supertonic3` is a CLI-backed 4D component:

- **4D Layer** (`cs.Supertonic.TTS`, `_CLI`, `_Process`, `_Job`): validates options, manages the persistent worker (`serve`) or one-shot processes via `4D.SystemWorker`, and translates results into `{ok, value, error}` envelopes.
- **Native Rust CLI** (`supertonic-tts`): owns all ONNX Runtime inference, model caching/SHA-256 verification, voice validation, text chunking, CPAL playback, and WAV writing.

## Pinned Upstream Verification (`Supertone/supertonic-3`)

- **Model ID**: `hf://Supertone/supertonic-3`
- **Pinned Revision**: `3cadd1ee6394adea1bd021217a0e650ede09a323`
- **License**: BigScience Open RAIL-M License (`OPENRAIL-M.txt`)
- **Quantization**: `fp32` only (no `fp16` or `int8` ONNX graphs exist in the pinned revision).

### Verified ONNX Graphs & Signatures

1. `onnx/duration_predictor.onnx` (3,700,147 B)
   - Inputs: `text_ids` (`int64 [B, T]`), `style_dp` (`float32 [B, 8, 16]`), `text_mask` (`float32 [B, 1, T]`)
   - Output: `duration` (`float32 [B]`)
2. `onnx/text_encoder.onnx` (36,416,150 B)
   - Inputs: `text_ids` (`int64 [B, T]`), `style_ttl` (`float32 [B, 50, 256]`), `text_mask` (`float32 [B, 1, T]`)
   - Output: `text_emb` (`float32 [B, 256, T]`)
3. `onnx/vector_estimator.onnx` (256,534,781 B), run for `step = 0..total_step`
   - Inputs: `noisy_latent` (`float32 [B, 144, L]`), `text_emb` (`float32 [B, 256, T]`), `style_ttl` (`float32 [B, 50, 256]`), `latent_mask` (`float32 [B, 1, L]`), `text_mask` (`float32 [B, 1, T]`), `current_step` (`float32 [B]`), `total_step` (`float32 [B]`)
   - Output: `denoised_latent` (`float32 [B, 144, L]`)
4. `onnx/vocoder.onnx` (101,424,195 B)
   - Input: `latent` (`float32 [B, 144, L]`)
   - Output: `wav_tts` (`float32 [B, N]`), mono 44,100 Hz float32 PCM (`ae.sample_rate = 44100`, `ae.base_chunk_size = 512`, `ttl.chunk_compress_factor = 6`, `ttl.latent_dim = 24`).

### Streaming & Deterministic Seeding

- **Incremental text-chunk streaming**: Each text chunk completes the full 4-graph ONNX pass before emitting PCM to `PcmDistributor` (`first_audio` is emitted after chunk 1 completes). Continuous intra-chunk audio-frame streaming is not supported by the upstream ONNX graphs.
- **Deterministic seeding**: Because `noisy_latent` (`Normal(0, 1)`) is sampled in Rust before `vector_estimator.onnx`, supplying `--seed <u64>` produces bit-identical WAV output on the same platform/provider.
- **Speed & steps**: `rate`/`speed` divides predicted duration (`default 1.05`, validated `0.5`–`2.0`). `steps` maps to `total_step` (`default 8`, validated `1`–`64`).
- **Expression tags**: `<laugh>`, `<breath>`, `<surprise>`, `<sigh>`, `<scream>`, `<throatclear>`, `<sad>`, `<angry>`, `<cough>`, `<yawn>`.
- **Languages**: 31 languages (`en`, `ko`, `ja`, `ar`, `bg`, `cs`, `da`, `de`, `el`, `es`, `et`, `fi`, `fr`, `hi`, `hr`, `hu`, `id`, `it`, `lt`, `lv`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `tr`, `uk`, `vi`) + `na`.
