# _Job (internal convention)

`cs._Job` tracks an asynchronous synthesis, batch, or playback job started by `cs.Supertonic.TTS`.
The native `supertonic-tts` process writes atomic JSON status snapshots to `stateFolder` and checks for control files on cancellation.

Properties: `id`, `mode`, `ok`, `value`, `error`.
Methods: `status()`, `isFinished()`, `wait($timeout)`, `cancel()`, `stop()`, `result()`.
States advance monotonically: `queued` → `initializing` → `loading_model` → `running` → `playing` → `completed` (or terminal `cancelled` / `failed`).
