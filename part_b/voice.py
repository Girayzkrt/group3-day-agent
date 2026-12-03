"""Local Windows speech for rehearsals with the log-only Leolani host backend."""
import os
import subprocess


def speak_windows(text, wav_path=None):
    if os.name != "nt":
        raise RuntimeError("The rehearsal voice requires Windows")
    # Keep participant text out of executable PowerShell source.
    env = os.environ.copy()
    env["PARTB_SPOKEN_TEXT"] = text
    env["PARTB_SPOKEN_WAV"] = str(wav_path or "")
    script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $english = $voice.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en' } | Select-Object -First 1
    if ($english) { $voice.SelectVoice($english.VoiceInfo.Name) }
    if ($env:PARTB_SPOKEN_WAV) { $voice.SetOutputToWaveFile($env:PARTB_SPOKEN_WAV) }
    $voice.Speak($env:PARTB_SPOKEN_TEXT)
} finally { $voice.Dispose() }
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   env=env, check=True, timeout=90, creationflags=subprocess.CREATE_NO_WINDOW)
