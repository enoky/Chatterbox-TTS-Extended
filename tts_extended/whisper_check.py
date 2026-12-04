"""Whisper validation of generated candidates."""
import difflib
import os
import re
import string
from typing import NamedTuple, Optional

import librosa

from .audio import trailing_audio_seconds
from .models import _FASTER_WHISPER_AVAILABLE, FasterWhisperModel


# Minimum Whisper fuzzy-match score for a candidate to pass validation. Used by
# both the first validation pass and the retry rounds.
WHISPER_PASS_THRESHOLD = 0.85

WHISPER_SR = 16000
# How many of the last transcribed words are searched for the target's last word.
# Allows for a few words Whisper makes up from trailing noise ("you", a repeat).
LAST_WORD_LOOKBACK = 4
LAST_WORD_MATCH = 0.75


class WhisperCheck(NamedTuple):
    path: str
    score: float
    transcript: str
    # End (seconds) of the target text's last word in the audio; None if Whisper
    # didn't place it (word timestamps off, or the word wasn't recognized)
    speech_end: Optional[float] = None
    # Seconds of audible audio after speech_end (0 when speech_end is None)
    tail: float = 0.0


def normalize_for_compare_all_punct(text):
    text = re.sub(r'[–—-]', ' ', text)
    text = re.sub(rf"[{re.escape(string.punctuation)}]", '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()


def find_speech_end(words, target_text, lookback=LAST_WORD_LOOKBACK):
    """
    End time of the target text's last word among Whisper's (word, end) pairs,
    searching the last `lookback` words from the end. None if it isn't there,
    in which case the tail can't be judged.
    """
    target_words = normalize_for_compare_all_punct(target_text).split()
    if not target_words:
        return None
    last = target_words[-1]
    heard = []
    for word, end in words:
        tokens = normalize_for_compare_all_punct(word).split()
        if tokens and end is not None:
            heard.append((tokens[-1], end))
    for word, end in reversed(heard[-lookback:]):
        if difflib.SequenceMatcher(None, word, last).ratio() >= LAST_WORD_MATCH:
            return float(end)
    return None


def whisper_check_mp(candidate_path, target_text, whisper_model, use_faster_whisper=False,
                     word_timestamps=True):
    try:
        print(f"\033[32m[DEBUG] Whisper checking: {candidate_path}\033[0m")
        # Decode ourselves: faster-whisper's PyAV loader breaks with newer `av`
        # releases, and the same samples are reused to measure the tail.
        audio, _ = librosa.load(candidate_path, sr=WHISPER_SR, mono=True)
        # load_whisper_backend may have fallen back to OpenAI Whisper
        if _FASTER_WHISPER_AVAILABLE and isinstance(whisper_model, FasterWhisperModel):
            segments, info = whisper_model.transcribe(audio, word_timestamps=word_timestamps)
            segments = list(segments)
            transcribed = "".join(seg.text for seg in segments).strip().lower()
            words = [(w.word, w.end) for seg in segments for w in (seg.words or [])]
        else:
            result = whisper_model.transcribe(audio, word_timestamps=word_timestamps)
            transcribed = result['text'].strip().lower()
            words = [(w["word"], w["end"]) for seg in result.get("segments", []) for w in seg.get("words", [])]
        print(f"\033[32m[DEBUG] Whisper transcription: '\033[33m{transcribed}' for candidate '{os.path.basename(candidate_path)}'\033[0m")
        score = difflib.SequenceMatcher(
            None,
            normalize_for_compare_all_punct(transcribed),
            normalize_for_compare_all_punct(target_text.strip().lower())
        ).ratio()
        speech_end = find_speech_end(words, target_text) if word_timestamps else None
        tail = trailing_audio_seconds(audio, WHISPER_SR, speech_end) if speech_end is not None else 0.0
        tail_note = f", tail={tail:.2f}s after last word" if speech_end is not None else ""
        print(f"\033[32m[DEBUG] Score: {score:.3f}{tail_note} (target: '\033[33m{target_text}')\033[0m")
        return WhisperCheck(candidate_path, score, transcribed, speech_end, tail)
    except Exception as e:
        print(f"[ERROR] Whisper transcription failed for {candidate_path}: {e}")
        return WhisperCheck(candidate_path, 0.0, f"ERROR: {e}")
