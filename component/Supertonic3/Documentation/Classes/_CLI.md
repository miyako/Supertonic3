# _CLI (internal convention)

`cs._CLI.new(executableName : Text; target : Text)` resolves the bundled `supertonic-tts` executable inside `/RESOURCES/bin/macOS/supertonic-tts` or `/RESOURCES/bin/Windows/supertonic-tts.exe`.
There is no PATH lookup, runtime download, or shell invocation.

- `resolve() : Object`: returns `{ok:True, file:4D.File}` or a prelaunch error (`invalid_argument`, `unsupported_architecture`, `unsupported_platform`, `missing_executable`).
- `execute(arguments : Collection; options : Object) : Object`: synchronous execution via `cs._Process`.
- `launch(arguments : Collection; options : Object) : Object`: non-blocking launch for `cs._Job` and the persistent `serve` worker.
- `compiled : Boolean`: evaluates `Is compiled mode` inside the component.
