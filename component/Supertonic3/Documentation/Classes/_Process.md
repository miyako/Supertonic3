# _Process (internal convention)

`cs._Process` launches `supertonic-tts` via `4D.SystemWorker` without invoking any shell.

- `command(file : 4D.File; arguments : Collection) : Object`: validates every argument (Text, `4D.File`, or `4D.Folder`), rejects embedded NUL with strict comparison, and quotes each literal argument for macOS or Windows CRT parsing.
- `execute(file : 4D.File; arguments : Collection; options : Object) : Object`: runs synchronously with `dataType:"text"`, `encoding:"UTF-8"`, `hideWindow:True`, closes stdin, and waits.
- `launch(file : 4D.File; arguments : Collection; options : Object) : Object`: starts an asynchronous or persistent `4D.SystemWorker`.
