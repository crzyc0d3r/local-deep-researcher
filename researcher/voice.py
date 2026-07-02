"""Voice layer: transcribe spoken queries and narrate reports.

In a full stack this is backed by an audio model (e.g. Mistral's Voxtral
family) for both speech-to-text and text-to-speech. To keep the project
runnable offline with no heavy audio dependencies, this module defines a
clean interface and a text-based fallback: "transcription" reads a text
file standing in for the audio, and "narration" writes the report to a
.txt "script" that a TTS engine would voice.

Swap in a real backend by implementing the same two methods.
"""

from __future__ import annotations

import os
from typing import Optional


class VoiceLayer:
    def __init__(self, tts_backend: Optional[object] = None):
        # A real backend would expose transcribe(bytes)->str and
        # speak(str)->bytes. When None, the text fallback is used.
        self.tts_backend = tts_backend

    def transcribe(self, audio_or_text_path: str) -> str:
        """Return the query text for a spoken question.

        Fallback: treat the file as UTF-8 text (a transcript stand-in).
        """
        if self.tts_backend is not None and hasattr(self.tts_backend, "transcribe"):
            with open(audio_or_text_path, "rb") as fh:
                return self.tts_backend.transcribe(fh.read())
        with open(audio_or_text_path, "r", encoding="utf-8") as fh:
            return fh.read().strip()

    def narrate(self, report_markdown: str, out_path: str) -> str:
        """Produce an audio narration of the report.

        Fallback: write a plain-text narration script and return its path.
        A real backend would write an MP3 instead.
        """
        script = self._to_script(report_markdown)
        if self.tts_backend is not None and hasattr(self.tts_backend, "speak"):
            audio = self.tts_backend.speak(script)
            with open(out_path, "wb") as fh:
                fh.write(audio)
            return out_path
        text_path = os.path.splitext(out_path)[0] + ".script.txt"
        with open(text_path, "w", encoding="utf-8") as fh:
            fh.write(script)
        return text_path

    @staticmethod
    def _to_script(markdown: str) -> str:
        """Flatten markdown into speakable prose."""
        spoken = []
        for line in markdown.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                spoken.append(line.lstrip("# ").strip() + ".")
            elif line.startswith("- "):
                spoken.append(line[2:].strip() + ".")
            else:
                spoken.append(line)
        return " ".join(spoken)
