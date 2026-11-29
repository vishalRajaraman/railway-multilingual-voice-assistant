"""Speech synthesis helpers for the Railway Voice Assistant."""

__all__ = ["SarvamTTSClient", "SarvamTTSError", "SarvamTranslateClient", "TTSResult"]

from speech.translate import SarvamTranslateClient
from speech.tts import SarvamTTSClient, SarvamTTSError, TTSResult
