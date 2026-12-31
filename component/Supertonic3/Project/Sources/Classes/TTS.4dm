// Public 4D API for Supertonic 3 local ONNX text-to-speech (`cs.Supertonic.TTS`).
// All inference, model management, audio output and WAV encoding execute in `supertonic-tts`.
property _cli : cs._CLI
property settings : Object
property configurationError : Object
property _server : 4D.SystemWorker
property _serverKey : Text
property _jobs : Collection

Class constructor($options : Variant)
	var $applied : Object
	This.settings:=New object(\
		"backend"; "server"; \
		"model"; "hf://Supertone/supertonic-3"; \
		"language"; "en"; \
		"voice"; "M1"; \
		"rate"; 1.05; \
		"steps"; 8; \
		"chunking"; True; \
		"tags"; "keep"; \
		"quantization"; "fp32"; \
		"device"; "cpu"; \
		"outputDevice"; "default"; \
		"threads"; 0; \
		"cacheFolder"; This._defaultCacheFolder(); \
		"stateFolder"; This._defaultStateFolder(); \
		"offline"; False; \
		"timeout"; 300; \
		"target"; "")
	If (Is macOS)
		This.settings.target:="macOS-universal"
	End if
	This.configurationError:=Null
	This._server:=Null
	This._serverKey:=""
	This._jobs:=New collection
	If (Count parameters>=1)
		Case of
			: (Value type($options)=Is text)
				This.settings.target:=$options
			: (Value type($options)=Is object)
				$applied:=This.configure($options)
				If (Not($applied.ok))
					This.configurationError:=$applied.error
				End if
			: ($options=Null)
				// Use defaults.
			Else
				This.configurationError:=New object("code"; "invalid_argument"; "message"; "constructor options must be an Object or target Text"; "details"; New object("field"; "options"))
		End case
	End if
	This._cli:=cs._CLI.new("supertonic-tts"; This.settings.target)

	// MARK: - Result envelopes

Function _ok($value : Variant)->$result : Object
	$result:=New object("ok"; True; "value"; $value; "error"; Null)

Function _fail($code : Text; $message : Text; $details : Object)->$result : Object
	If ($details=Null)
		$details:=New object
	End if
	$result:=New object("ok"; False; "value"; Null; "error"; New object("code"; $code; "message"; $message; "details"; $details))

Function _invalid($field : Text; $value : Variant; $message : Text)->$result : Object
	$result:=This._fail("invalid_argument"; $message; New object("field"; $field; "value"; $value))

	// MARK: - Paths and type helpers

Function _defaultCacheFolder()->$folder : 4D.Folder
	If (Is Windows)
		$folder:=Folder(fk home folder).folder("AppData").folder("Local").folder("Supertonic")
	Else
		$folder:=Folder(fk home folder).folder("Library").folder("Application Support").folder("Supertonic")
	End if

Function _defaultStateFolder()->$folder : 4D.Folder
	var $key : Text
	$key:=Substring(Generate digest(Structure file(*); SHA1 digest); 1; 16)
	$folder:=Folder(Temporary folder; fk platform path).folder("Supertonic").folder($key)

Function _native($item : Object)->$path : Text
	If (Is Windows)
		$path:=$item.platformPath
	Else
		If (OB Instance of($item; 4D.Folder))
			$path:=Folder($item.platformPath; fk platform path).path
		Else
			$path:=File($item.platformPath; fk platform path).path
		End if
	End if

Function _isFolder($value : Variant)->$is : Boolean
	$is:=False
	If (Value type($value)=Is object)
		$is:=OB Instance of($value; 4D.Folder)
	End if

Function _isFile($value : Variant)->$is : Boolean
	$is:=False
	If (Value type($value)=Is object)
		$is:=OB Instance of($value; 4D.File)
	End if

Function _supportedLanguages()->$langs : Collection
	$langs:=New collection("en"; "ko"; "ja"; "ar"; "bg"; "cs"; "da"; "de"; "el"; "es"; "et"; "fi"; "fr"; "hi"; "hr"; \
		"hu"; "id"; "it"; "lt"; "lv"; "nl"; "pl"; "pt"; "ro"; "ru"; "sk"; "sl"; "sv"; "tr"; "uk"; "vi"; "na")

	// MARK: - Configuration

Function configure($options : Object)->$result : Object
	var $key : Text
	var $check : Object
	If ($options=Null)
		return This._invalid("options"; Null; "options must be an object")
	End if
	If (($options.rate#Null) & ($options.speed#Null))
		return This._fail("invalid_request"; "specify either 'rate' or 'speed', not both"; New object("field"; "rate"))
	End if
	For each ($key; $options)
		$check:=This._validate($key; $options[$key])
		If (Not($check.ok))
			return $check
		End if
	End for each
	For each ($key; $options)
		If ($key="speed")
			This.settings.rate:=$options[$key]
		Else
			This.settings[$key]:=$options[$key]
		End if
	End for each
	If ($options.target#Null)
		This._cli:=cs._CLI.new("supertonic-tts"; This.settings.target)
	End if
	This.configurationError:=Null
	$result:=This._ok(This._settingsSnapshot())

Function _settingsSnapshot()->$snapshot : Object
	$snapshot:=OB Copy(This.settings)
	$snapshot.cacheFolder:=This._native(This.settings.cacheFolder)
	$snapshot.stateFolder:=This._native(This.settings.stateFolder)

Function _validate($key : Text; $value : Variant)->$result : Object
	var $type : Integer
	$type:=Value type($value)
	$result:=This._ok(Null)
	Case of
		: ($key="backend")
			If ($type#Is text)
				return This._invalid($key; $value; "backend must be \"server\" or \"cli\"")
			End if
			If (($value#"server") & ($value#"cli"))
				return This._invalid($key; $value; "backend must be \"server\" or \"cli\"")
			End if
		: (($key="model") | ($key="outputDevice") | ($key="target"))
			If ($type#Is text)
				return This._invalid($key; $value; $key+" must be text")
			End if
			If (Position(Char(0); $value; *)>0)
				return This._invalid($key; "<contains NUL>"; $key+" must not contain NUL")
			End if
		: ($key="voice")
			If (($type#Is text) & ($type#Is object))
				return This._invalid($key; $value; "voice must be text or inline style object")
			End if
			If ($type=Is text)
				If (Position(Char(0); $value; *)>0)
					return This._invalid($key; "<contains NUL>"; "voice must not contain NUL")
				End if
				If (Length($value)=0)
					return This._invalid($key; $value; "voice must not be empty")
				End if
			Else
				If (($value.style_ttl=Null) | ($value.style_dp=Null))
					return This._fail("voice_style_invalid"; "inline voice object must contain style_ttl and style_dp"; New object("field"; "voice"))
				End if
			End if
		: ($key="language")
			If ($type#Is text)
				return This._invalid($key; $value; "language must be text")
			End if
			If (This._supportedLanguages().indexOf($value)<0)
				return This._fail("unsupported_language"; "unsupported language: "+$value; New object("field"; "language"; "value"; $value))
			End if
		: ($key="quantization")
			If ($type#Is text)
				return This._invalid($key; $value; "quantization must be \"fp32\"")
			End if
			If (($value="fp16") | ($value="int8"))
				return This._fail("quantization_unavailable"; "quantization '"+$value+"' is not available for Supertonic 3 (only fp32 exists)"; New object("field"; "quantization"; "value"; $value))
			End if
			If ($value#"fp32")
				return This._invalid($key; $value; "quantization must be \"fp32\", \"fp16\", or \"int8\"")
			End if
		: ($key="device")
			If ($type#Is text)
				return This._invalid($key; $value; "device must be \"cpu\", \"gpu\", or \"auto\"")
			End if
			If (($value#"cpu") & ($value#"gpu") & ($value#"auto"))
				return This._invalid($key; $value; "device must be \"cpu\", \"gpu\", or \"auto\"")
			End if
		: (($key="rate") | ($key="speed"))
			If (($type#Is real) & ($type#Is longint))
				return This._invalid($key; $value; $key+" must be a number between 0.5 and 2.0")
			End if
			If (($value<0.5) | ($value>2))
				return This._invalid($key; $value; $key+" must be a number between 0.5 and 2.0")
			End if
		: ($key="steps")
			If (($type#Is real) & ($type#Is longint))
				return This._invalid($key; $value; "steps must be an integer between 1 and 64")
			End if
			If (($value<1) | ($value>64) | ($value#Int($value)))
				return This._invalid($key; $value; "steps must be an integer between 1 and 64")
			End if
		: (($key="chunking") | ($key="offline"))
			If ($type#Is boolean)
				return This._invalid($key; $value; $key+" must be a boolean")
			End if
		: ($key="tags")
			If ($type#Is text)
				return This._invalid($key; $value; "tags must be \"keep\" or \"strip\"")
			End if
			If (($value#"keep") & ($value#"strip"))
				return This._invalid($key; $value; "tags must be \"keep\" or \"strip\"")
			End if
		: (($key="threads") | ($key="timeout"))
			If (($type#Is real) & ($type#Is longint))
				return This._invalid($key; $value; $key+" must be a non-negative integer")
			End if
			If (($value<0) | ($value#Int($value)))
				return This._invalid($key; $value; $key+" must be a non-negative integer")
			End if
			If (($key="timeout") & ($value=0))
				return This._invalid($key; $value; "timeout must be positive")
			End if
		: (($key="cacheFolder") | ($key="stateFolder"))
			If (Not(This._isFolder($value)))
				return This._invalid($key; String($value); $key+" must be a 4D.Folder")
			End if
		Else
			return This._invalid($key; $value; "unknown setting")
	End case

Function _set($key : Text; $value : Variant)->$self : cs.Supertonic.TTS
	var $options : Object
	var $res : Object
	$options:=New object
	$options[$key]:=$value
	$res:=This.configure($options)
	If (Not($res.ok))
		This.configurationError:=$res.error
	End if
	$self:=This

Function setBackend($backend : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("backend"; $backend)

Function setModel($model : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("model"; $model)

Function setLanguage($language : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("language"; $language)

Function setVoice($voice : Variant)->$self : cs.Supertonic.TTS
	$self:=This._set("voice"; $voice)

Function setRate($rate : Real)->$self : cs.Supertonic.TTS
	$self:=This._set("rate"; $rate)

Function setSpeed($speed : Real)->$self : cs.Supertonic.TTS
	$self:=This._set("rate"; $speed)

Function setSteps($steps : Integer)->$self : cs.Supertonic.TTS
	$self:=This._set("steps"; $steps)

Function setChunking($enabled : Boolean)->$self : cs.Supertonic.TTS
	$self:=This._set("chunking"; $enabled)

Function setTags($mode : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("tags"; $mode)

Function setQuantization($quantization : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("quantization"; $quantization)

Function setThreads($threads : Integer)->$self : cs.Supertonic.TTS
	$self:=This._set("threads"; $threads)

Function setDevice($device : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("device"; $device)

Function setOutputDevice($device : Text)->$self : cs.Supertonic.TTS
	$self:=This._set("outputDevice"; $device)

Function setCacheFolder($folder : 4D.Folder)->$self : cs.Supertonic.TTS
	$self:=This._set("cacheFolder"; $folder)

Function setStateFolder($folder : 4D.Folder)->$self : cs.Supertonic.TTS
	$self:=This._set("stateFolder"; $folder)

Function setOffline($enabled : Boolean)->$self : cs.Supertonic.TTS
	$self:=This._set("offline"; $enabled)

	// MARK: - One-shot commands & JSONL parsing

Function _globalArguments()->$arguments : Collection
	$arguments:=New collection("--cache-folder"; This.settings.cacheFolder; "--device"; This.settings.device; "--quantization"; This.settings.quantization)
	If (This.settings.model#"")
		$arguments.push("--model"; This.settings.model)
	End if
	If (This.settings.offline)
		$arguments.push("--offline")
	End if
	If (This.settings.threads>0)
		$arguments.push("--threads"; String(This.settings.threads))
	End if

Function _run($arguments : Collection; $timeout : Integer)->$result : Object
	var $raw : Object
	If (This.configurationError#Null)
		return New object("ok"; False; "value"; Null; "error"; This.configurationError)
	End if
	If (Not(This.settings.cacheFolder.exists))
		This.settings.cacheFolder.create()
	End if
	If ($timeout<=0)
		$timeout:=This.settings.timeout
	End if
	$raw:=This._cli.execute($arguments; New object("timeout"; $timeout))
	$result:=This._parse($raw)

// Parse JSON / JSONL CLI output (stdout on success, stderr on failure) into the result envelope.
Function _parse($raw : Object)->$result : Object
	var $stream; $key; $line : Text
	var $lines : Collection
	var $payload; $lastPayload : Variant
	var $previous : Text
	var $parseErrors : Collection
	var CLI_LastErrors : Collection
	$result:=New object("ok"; False; "value"; Null; "error"; Null)
	For each ($key; New collection("stdout"; "stderr"; "exitCode"))
		If (Value type($raw[$key])#Is undefined)
			$result[$key]:=$raw[$key]
		End if
	End for each
	If (Not($raw.ok))
		If ($raw.error=Null)
			$result.error:=New object("code"; "internal_error"; "message"; "Process failed without an error")
			return $result
		End if
		If ($raw.error.code#"cli_error")
			$result.error:=$raw.error
			return $result
		End if
		$stream:=String($raw.stderr)
		If (Length(Replace string(Replace string($stream; Char(Carriage return); ""; *); Char(Line feed); ""; *))=0)
			$stream:=String($raw.stdout)
		End if
	Else
		$stream:=String($raw.stdout)
	End if
	$stream:=Replace string($stream; Char(Carriage return)+Char(Line feed); Char(Line feed); *)
	$lines:=Split string($stream; Char(Line feed); sk ignore empty strings+sk trim spaces)
	If ($lines.length=0)
		$result.error:=New object("code"; "invalid_protocol"; "message"; "CLI response must be a JSON object")
		return $result
	End if
	$lastPayload:=Null
	For each ($line; $lines)
		$previous:=Method called on error(ek local)
		CLI_LastErrors:=Null
		ON ERR CALL("_CaptureError"; ek local)
		$payload:=JSON Parse($line)
		ON ERR CALL($previous; ek local)
		$parseErrors:=CLI_LastErrors
		CLI_LastErrors:=Null
		If (($parseErrors#Null) | (Value type($payload)#Is object))
			$result.error:=New object("code"; "invalid_protocol"; "message"; "CLI response must be a JSON object"; "details"; $parseErrors)
			return $result
		End if
		If ((Value type($payload.protocol)#Is real) & (Value type($payload.protocol)#Is longint))
			$result.error:=New object("code"; "protocol_mismatch"; "message"; "Unsupported CLI protocol version")
			return $result
		End if
		If ($payload.protocol#1)
			$result.error:=New object("code"; "protocol_mismatch"; "message"; "Unsupported CLI protocol version")
			return $result
		End if
		$lastPayload:=$payload
	End for each
	If ($raw.ok)
		$result.ok:=True
		$result.value:=$lastPayload
		return $result
	End if
	If (Value type($lastPayload.error)=Is object)
		$result.error:=$lastPayload.error
	Else
		$result.error:=$raw.error
	End if

Function version()->$result : Object
	$result:=This._run(New collection("version"); 30)

Function listDevices()->$result : Object
	$result:=This._run(New collection("devices"); 30)

Function listLanguages()->$result : Object
	$result:=This._run(This._globalArguments().push("languages"); 30)

Function listModels($options : Object)->$result : Object
	var $arguments : Collection
	$arguments:=This._globalArguments().push("models")
	If ($options#Null)
		If (Bool($options.cached))
			$arguments.push("--cached")
		End if
	End if
	$result:=This._run($arguments; 30)

Function listVoices($options : Object)->$result : Object
	var $arguments : Collection
	$arguments:=This._globalArguments().push("voices")
	If ($options#Null)
		If (Value type($options.voice)=Is text)
			$arguments.push("--voice"; $options.voice)
		End if
	End if
	$result:=This._run($arguments; 30)

Function doctor()->$result : Object
	$result:=This._run(This._globalArguments().push("doctor"); 60)

Function downloadModel($uri : Text; $options : Object)->$result : Object
	var $arguments : Collection
	$arguments:=This._globalArguments().push("download-model")
	If (Count parameters>=1)
		If ($uri#"")
			$arguments.push($uri)
		End if
	End if
	$result:=This._run($arguments; 600)

Function isModelCached($uri : Text)->$result : Object
	var $listed; $entry : Object
	var $targetModel : Text
	$listed:=This.listModels(New object("cached"; True))
	If (Not($listed.ok))
		return $listed
	End if
	$targetModel:=This.settings.model
	If (Count parameters>=1)
		If ($uri#"")
			$targetModel:=$uri
		End if
	End if
	If (Position("@"; $targetModel)>0)
		$targetModel:=Substring($targetModel; 1; Position("@"; $targetModel)-1)
	End if
	For each ($entry; $listed.value.models)
		If (($entry.model=$targetModel) & (Bool($entry.cached)))
			return This._ok(True)
		End if
	End for each
	$result:=This._ok(False)

Function clearModelCache($uri : Text)->$result : Object
	var $arguments : Collection
	This.terminate()
	$arguments:=This._globalArguments().push("clear-cache")
	If (Count parameters>=1)
		If ($uri#"")
			$arguments.push($uri)
		End if
	End if
	$result:=This._run($arguments; 30)

	// MARK: - Synthesis and playback jobs

Function _merge($options : Object)->$result : Object
	var $merged : Object
	var $key : Text
	var $check : Object
	$merged:=OB Copy(This.settings)
	$merged.cacheFolder:=This.settings.cacheFolder
	$merged.stateFolder:=This.settings.stateFolder
	If ($options#Null)
		If (($options.rate#Null) & ($options.speed#Null))
			return This._fail("invalid_request"; "specify either 'rate' or 'speed', not both"; New object("field"; "rate"))
		End if
		For each ($key; New collection("model"; "language"; "voice"; "rate"; "speed"; "steps"; "chunking"; "tags"; "quantization"; "device"; "outputDevice"))
			If ($options[$key]#Null)
				$check:=This._validate($key; $options[$key])
				If (Not($check.ok))
					return $check
				End if
				If ($key="speed")
					$merged.rate:=$options[$key]
				Else
					$merged[$key]:=$options[$key]
				End if
			End if
		End for each
	End if
	$result:=This._ok($merged)

Function _failedJob($result : Object)->$job : cs._Job
	$job:=cs._Job.new(""; ""; Null; Null; Null; 0)
	$job.ok:=False
	$job.value:=Null
	$job.error:=$result.error
	$job._final:=New object("protocol"; 1; "job_id"; ""; "state"; "failed"; "stage"; "failed"; "finished"; True; "error"; $result.error)

Function _request($id : Text; $mode : Text; $text : Text; $file : 4D.File; $settings : Object; $options : Object)->$request : Object
	var $output : Object
	var $audioDevice : Text
	$output:=New object("mode"; $mode)
	If ($mode#"file")
		$audioDevice:=$settings.outputDevice
		If ($options#Null)
			If (Value type($options.device)=Is text)
				If (($options.device#"cpu") & ($options.device#"gpu") & ($options.device#"auto"))
					$audioDevice:=$options.device
				End if
			End if
		End if
		$output.device:=$audioDevice
	End if
	If ($file#Null)
		$output.file:=This._native($file)
		$output.overwrite:=False
		$output.createFolders:=False
		$output.partialFilePolicy:="delete"
	End if
	$output.sampleRate:=44100
	If ($options#Null)
		If ($file#Null)
			If (Value type($options.overwrite)=Is boolean)
				$output.overwrite:=$options.overwrite
			End if
			If (Value type($options.createFolders)=Is boolean)
				$output.createFolders:=$options.createFolders
			End if
			If (Value type($options.partialFilePolicy)=Is text)
				$output.partialFilePolicy:=$options.partialFilePolicy
			End if
		End if
		If ((Value type($options.sampleRate)=Is real) | (Value type($options.sampleRate)=Is longint))
			$output.sampleRate:=$options.sampleRate
		End if
	End if
	$request:=New object("protocol"; 1; "engine"; "supertonic"; "operation"; "synthesize"; "job_id"; $id; \
		"text"; $text; "model"; $settings.model; "language"; $settings.language; "voice"; $settings.voice; \
		"rate"; $settings.rate; "steps"; $settings.steps; "chunking"; $settings.chunking; "tags"; $settings.tags; \
		"quantization"; $settings.quantization; "device"; $settings.device; "threads"; $settings.threads; \
		"timeout"; $settings.timeout; "output"; $output)
	If ($options#Null)
		If ((Value type($options.seed)=Is real) | (Value type($options.seed)=Is longint))
			$request.seed:=$options.seed
		End if
		If ((Value type($options.max_chunk_length)=Is real) | (Value type($options.max_chunk_length)=Is longint))
			$request.max_chunk_length:=$options.max_chunk_length
		End if
		If ((Value type($options.silence_duration)=Is real) | (Value type($options.silence_duration)=Is longint))
			$request.silence_duration:=$options.silence_duration
		End if
	End if

Function _check($text : Text; $mode : Text; $file : 4D.File)->$result : Object
	If (This.configurationError#Null)
		return New object("ok"; False; "value"; Null; "error"; This.configurationError)
	End if
	If (Position(Char(0); $text; *)>0)
		return This._invalid("text"; "<contains NUL>"; "text must not contain NUL")
	End if
	If (Length(Replace string(Replace string(Replace string(Replace string($text; " "; ""; *); Char(Tab); ""; *); Char(Carriage return); ""; *); Char(Line feed); ""; *))=0)
		return This._fail("empty_text"; "text is empty or whitespace only"; New object("field"; "text"))
	End if
	If ($mode#"device")
		If ($file=Null)
			return This._invalid("file"; Null; "a 4D.File is required in "+$mode+" mode")
		End if
	End if
	$result:=This._ok(Null)

Function _start($text : Text; $mode : Text; $file : 4D.File; $options : Object)->$job : cs._Job
	var $checked; $settings; $request; $launched; $server : Object
	var $id : Text
	var $jobs; $control; $requests : 4D.Folder
	var $statusFile; $cancelFile; $requestFile : 4D.File
	var $arguments : Collection
	$checked:=This._check($text; $mode; $file)
	If (Not($checked.ok))
		return This._failedJob($checked)
	End if
	$settings:=This._merge($options)
	If (Not($settings.ok))
		return This._failedJob($settings)
	End if
	$id:=Generate UUID
	$request:=This._request($id; $mode; $text; $file; $settings.value; $options)
	If (Not(This.settings.cacheFolder.exists))
		This.settings.cacheFolder.create()
	End if
	If (This.settings.backend="server")
		$server:=This._ensureServer()
		If (Not($server.ok))
			return This._failedJob($server)
		End if
		$jobs:=This.settings.stateFolder.folder("server").folder("jobs")
		$control:=This.settings.stateFolder.folder("server").folder("control")
		$statusFile:=$jobs.file($id+".json")
		$cancelFile:=$control.file("cancel-"+$id)
		This._server.postMessage(JSON Stringify($request)+"\n")
		$job:=cs._Job.new($id; $mode; $statusFile; $cancelFile; This._server; This.settings.timeout)
	Else
		$jobs:=This.settings.stateFolder.folder("oneshot").folder("jobs")
		$control:=This.settings.stateFolder.folder("oneshot").folder("control")
		$requests:=This.settings.stateFolder.folder("oneshot").folder("requests")
		$jobs.create()
		$control.create()
		$requests.create()
		$statusFile:=$jobs.file($id+".json")
		$cancelFile:=$control.file("cancel-"+$id)
		$requestFile:=$requests.file($id+".json")
		$requestFile.setText(JSON Stringify($request); "UTF-8-no-bom")
		$arguments:=This._globalArguments().push("--request"; $requestFile; "synthesize"; "--status-file"; $statusFile; "--cancel-file"; $cancelFile)
		$launched:=This._cli.launch($arguments; New object("timeout"; This.settings.timeout; "closeInput"; True))
		If (Not($launched.ok))
			return This._failedJob($launched)
		End if
		$job:=cs._Job.new($id; $mode; $statusFile; $cancelFile; $launched.worker; This.settings.timeout)
	End if
	This._jobs.push($job)

Function speak($text : Text; $options : Object)->$job : Variant
	$job:=This._start($text; "device"; Null; $options)
	If ($options#Null)
		If (Bool($options.wait))
			$job:=$job.wait()
		End if
	End if

Function speakToFile($text : Text; $file : 4D.File; $options : Object)->$job : cs._Job
	$job:=This._start($text; "file"; $file; $options)

Function speakAndRecord($text : Text; $file : 4D.File; $options : Object)->$job : cs._Job
	$job:=This._start($text; "both"; $file; $options)

Function synthesize($text : Text; $file : 4D.File; $options : Object)->$result : Object
	var $job : cs._Job
	var $timeout : Real
	$job:=This._start($text; "file"; $file; $options)
	$timeout:=This.settings.timeout
	If ($options#Null)
		If ((Value type($options.timeout)=Is real) | (Value type($options.timeout)=Is longint))
			$timeout:=$options.timeout
		End if
	End if
	$result:=$job.wait($timeout)

Function play($file : 4D.File; $options : Object)->$job : cs._Job
	var $id; $audioDevice : Text
	var $request; $server; $launched : Object
	var $jobs; $control; $requests : 4D.Folder
	var $statusFile; $cancelFile; $requestFile : 4D.File
	var $arguments : Collection
	If (This.configurationError#Null)
		return This._failedJob(New object("error"; This.configurationError))
	End if
	If (Not(This._isFile($file)))
		return This._failedJob(This._invalid("file"; Null; "a 4D.File is required for play"))
	End if
	$audioDevice:=This.settings.outputDevice
	If ($options#Null)
		If (Value type($options.device)=Is text)
			$audioDevice:=$options.device
		End if
		If (Value type($options.outputDevice)=Is text)
			$audioDevice:=$options.outputDevice
		End if
	End if
	$id:=Generate UUID
	$request:=New object("protocol"; 1; "engine"; "supertonic"; "operation"; "play"; "job_id"; $id; \
		"file"; This._native($file); "device"; $audioDevice; "timeout"; This.settings.timeout)
	If (This.settings.backend="server")
		$server:=This._ensureServer()
		If (Not($server.ok))
			return This._failedJob($server)
		End if
		$jobs:=This.settings.stateFolder.folder("server").folder("jobs")
		$control:=This.settings.stateFolder.folder("server").folder("control")
		$statusFile:=$jobs.file($id+".json")
		$cancelFile:=$control.file("cancel-"+$id)
		This._server.postMessage(JSON Stringify($request)+"\n")
		$job:=cs._Job.new($id; "device"; $statusFile; $cancelFile; This._server; This.settings.timeout)
	Else
		$jobs:=This.settings.stateFolder.folder("oneshot").folder("jobs")
		$control:=This.settings.stateFolder.folder("oneshot").folder("control")
		$requests:=This.settings.stateFolder.folder("oneshot").folder("requests")
		$jobs.create()
		$control.create()
		$requests.create()
		$statusFile:=$jobs.file($id+".json")
		$cancelFile:=$control.file("cancel-"+$id)
		$requestFile:=$requests.file($id+".json")
		$requestFile.setText(JSON Stringify($request); "UTF-8-no-bom")
		$arguments:=This._globalArguments().push("--request"; $requestFile; "play"; "--status-file"; $statusFile; "--cancel-file"; $cancelFile)
		$launched:=This._cli.launch($arguments; New object("timeout"; This.settings.timeout; "closeInput"; True))
		If (Not($launched.ok))
			return This._failedJob($launched)
		End if
		$job:=cs._Job.new($id; "device"; $statusFile; $cancelFile; $launched.worker; This.settings.timeout)
	End if
	This._jobs.push($job)

Function synthesizeBatch($items : Collection; $options : Object)->$result : Variant
	var $id : Text
	var $normalized : Collection
	var $item; $entry; $request; $server; $launched : Object
	var $jobs; $control; $requests : 4D.Folder
	var $statusFile; $cancelFile; $requestFile : 4D.File
	var $arguments : Collection
	var $job : cs._Job
	If (This.configurationError#Null)
		return New object("ok"; False; "value"; Null; "error"; This.configurationError)
	End if
	If (($items=Null) | ($items.length=0))
		return This._invalid("items"; Null; "items must be a non-empty Collection")
	End if
	$normalized:=New collection
	For each ($item; $items)
		If (Value type($item)#Is object)
			return This._invalid("items"; $item; "each batch item must be an Object")
		End if
		$entry:=OB Copy($item)
		If (This._isFile($item.file))
			$entry.file:=This._native($item.file)
		End if
		$normalized.push($entry)
	End for each
	$id:=Generate UUID
	$request:=New object("protocol"; 1; "engine"; "supertonic"; "operation"; "synthesize-batch"; "job_id"; $id; \
		"model"; This.settings.model; "language"; This.settings.language; "voice"; This.settings.voice; \
		"rate"; This.settings.rate; "steps"; This.settings.steps; "chunking"; This.settings.chunking; \
		"tags"; This.settings.tags; "quantization"; This.settings.quantization; "device"; This.settings.device; \
		"threads"; This.settings.threads; "timeout"; This.settings.timeout; "items"; $normalized)
	If ($options#Null)
		If (Value type($options.overwrite)=Is boolean)
			$request.overwrite:=$options.overwrite
		End if
		If (Value type($options.createFolders)=Is boolean)
			$request.createFolders:=$options.createFolders
		End if
	End if
	If (Not(This.settings.cacheFolder.exists))
		This.settings.cacheFolder.create()
	End if
	If (This.settings.backend="server")
		$server:=This._ensureServer()
		If (Not($server.ok))
			return $server
		End if
		$jobs:=This.settings.stateFolder.folder("server").folder("jobs")
		$control:=This.settings.stateFolder.folder("server").folder("control")
		$statusFile:=$jobs.file($id+".json")
		$cancelFile:=$control.file("cancel-"+$id)
		This._server.postMessage(JSON Stringify($request)+"\n")
		$job:=cs._Job.new($id; "batch"; $statusFile; $cancelFile; This._server; This.settings.timeout)
	Else
		$jobs:=This.settings.stateFolder.folder("oneshot").folder("jobs")
		$control:=This.settings.stateFolder.folder("oneshot").folder("control")
		$requests:=This.settings.stateFolder.folder("oneshot").folder("requests")
		$jobs.create()
		$control.create()
		$requests.create()
		$statusFile:=$jobs.file($id+".json")
		$cancelFile:=$control.file("cancel-"+$id)
		$requestFile:=$requests.file($id+".json")
		$requestFile.setText(JSON Stringify($request); "UTF-8-no-bom")
		$arguments:=This._globalArguments().push("--request"; $requestFile; "synthesize-batch"; "--status-file"; $statusFile; "--cancel-file"; $cancelFile)
		$launched:=This._cli.launch($arguments; New object("timeout"; This.settings.timeout; "closeInput"; True))
		If (Not($launched.ok))
			return $launched
		End if
		$job:=cs._Job.new($id; "batch"; $statusFile; $cancelFile; $launched.worker; This.settings.timeout)
	End if
	This._jobs.push($job)
	If ($options#Null)
		If (Bool($options.async))
			return $job
		End if
	End if
	$result:=$job.wait()

Function validate($text : Text; $options : Object)->$result : Object
	var $checked; $settings; $request : Object
	var $requestFile : 4D.File
	var $mode : Text
	var $file : 4D.File
	$mode:="device"
	$file:=Null
	If ($options#Null)
		If (Value type($options.output)=Is text)
			$mode:=$options.output
		End if
		If (This._isFile($options.file))
			$file:=$options.file
		End if
	End if
	$checked:=This._check($text; $mode; $file)
	If (Not($checked.ok))
		return $checked
	End if
	$settings:=This._merge($options)
	If (Not($settings.ok))
		return $settings
	End if
	$request:=This._request("validate"; $mode; $text; $file; $settings.value; $options)
	$requestFile:=Folder(Temporary folder; fk platform path).file("supertonic-validate-"+Generate UUID+".json")
	$requestFile.setText(JSON Stringify($request); "UTF-8-no-bom")
	$result:=This._run(New collection("--request"; $requestFile; "synthesize"; "--dry-run"); 30)
	$requestFile.delete()

Function getStatus($jobID : Text)->$result : Object
	var $job : cs._Job
	For each ($job; This._jobs)
		If ($job.id=$jobID)
			return This._ok($job.status())
		End if
	End for each
	$result:=This._invalid("jobID"; $jobID; "no job with this id was started by this instance")

Function stop($jobID : Text)->$result : Object
	var $job : cs._Job
	For each ($job; This._jobs)
		If ($job.id=$jobID)
			return $job.cancel()
		End if
	End for each
	$result:=This._invalid("jobID"; $jobID; "no job with this id was started by this instance")

Function stopAll()->$result : Object
	var $job : cs._Job
	var $stopped : Collection
	$stopped:=New collection
	For each ($job; This._jobs)
		If (Not($job.isFinished()))
			$job.cancel()
			$stopped.push($job.id)
		End if
	End for each
	$result:=This._ok(New object("cancelled"; $stopped))

	// MARK: - Persistent worker

Function _serverFolder()->$folder : 4D.Folder
	$folder:=This.settings.stateFolder.folder("server")

Function _key()->$key : Text
	$key:=This._native(This.settings.cacheFolder)+"|"+This.settings.model+"|"+This.settings.device+"|"+This.settings.quantization+"|"+String(This.settings.offline)+"|"+String(This.settings.threads)

Function _ensureServer()->$result : Object
	var $launched : Object
	var $arguments : Collection
	If (This._server#Null)
		If ((Not(This._server.terminated)) & (This._serverKey=This._key()))
			return This._ok(Null)
		End if
		This.terminate()
	End if
	This._serverFolder().create()
	$arguments:=This._globalArguments().push("serve"; "--state-dir"; This._serverFolder(); "--events"; "none")
	$launched:=This._cli.launch($arguments; New object("timeout"; 0))
	If (Not($launched.ok))
		return $launched
	End if
	This._server:=$launched.worker
	This._serverKey:=This._key()
	$result:=This._ok(Null)

Function terminate()->$result : Object
	var $control; $server : 4D.File
	var $start : Integer
	var $stopped : Boolean
	This.stopAll()
	$server:=This._serverFolder().file("server.json")
	$stopped:=True
	If (This._server#Null)
		If (Not(This._server.terminated))
			This._server.postMessage("{\"protocol\":1,\"operation\":\"shutdown\"}\n")
			This._server.closeInput()
			This._server.wait(10)
			If (Not(This._server.terminated))
				This._server.terminate()
				This._server.wait(5)
			End if
		End if
		$stopped:=This._server.terminated
		This._server:=Null
		This._serverKey:=""
	Else
		If ($server.exists)
			$control:=This._serverFolder().folder("control").file("shutdown")
			This._serverFolder().folder("control").create()
			$control.setText(""; "UTF-8-no-bom")
			$start:=Milliseconds
			While (($server.exists) & ((Milliseconds-$start)<10000))
				DELAY PROCESS(Current process; 6)
			End while
			$stopped:=Not($server.exists)
		End if
	End if
	If ($stopped)
		$result:=This._ok(New object("terminated"; True))
	Else
		$result:=This._fail("timeout"; "The worker did not stop in time"; New object("stateFolder"; This._native(This._serverFolder())))
	End if
