"""Chatterbox-Turbo (ResembleAI/chatterbox-turbo): a 350M GPT-2 T3 plus a distilled
meanflow S3Gen decoder that needs 2 steps instead of 10.

Adapted from resemble-ai/chatterbox `tts_turbo.py`, with the same interface as this
repo's `ChatterboxTTS` (seeded `generator`, `to()` offloading, CUDA-graph decoding).
Turbo has no emotion exaggeration or CFG: those arguments are accepted and ignored.
It understands paralinguistic tags in the text, such as [laugh], [chuckle] and [cough].
"""
import logging
import math
import os
import threading
from pathlib import Path
from typing import List, Optional

import librosa
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from .models.s3gen import S3GEN_SR, S3Gen
from .models.s3gen.const import S3GEN_SIL
from .models.s3tokenizer import S3_SR, drop_invalid_tokens
from .models.t3 import T3
from .models.t3.modules.cond_enc import T3Cond
from .models.t3.modules.t3_config import T3Config
from .models.voice_encoder import VoiceEncoder
from .tts import ChatterboxTTS, Conditionals, _pick_t3_dtype, _WATERMARK_LOCK

logger = logging.getLogger(__name__)

REPO_ID = "ResembleAI/chatterbox-turbo"
TEXT_VOCAB_SIZE = 50276

# Sampling defaults from the reference implementation.
TOP_K = 1000
TOP_P = 0.95
REPETITION_PENALTY = 1.2
N_CFM_TIMESTEPS = 2


def punc_norm(text: str) -> str:
    """Turbo's text cleanup. Unlike the original model's, it keeps '...', ';' and ' - ',
    which Turbo reads as pauses, and leaves [tags] alone."""
    if not text:
        return "You need to add some text for me to talk."
    if text[0].islower():
        text = text[0].upper() + text[1:]
    text = " ".join(text.split())
    for old, new in [
        ("…", ", "), (":", ","), ("—", "-"), ("–", "-"), (" ,", ","),
        ("“", "\""), ("”", "\""), ("‘", "'"), ("’", "'"),
    ]:
        text = text.replace(old, new)
    text = text.rstrip(" ")
    if not any(text.endswith(p) for p in {".", "!", "?", "-", ","}):
        text += "."
    return text


def _norm_loudness(wav, sr, target_lufs=-27.0):
    """Normalize the reference clip's loudness, as the reference implementation does.
    Skipped (with a warning, once) if pyloudnorm isn't installed."""
    try:
        import pyloudnorm
    except ImportError:
        if not getattr(_norm_loudness, "_warned", False):
            print("[WARN] pyloudnorm not installed; reference voice loudness is not normalized. "
                  "Install it with: pip install pyloudnorm")
            _norm_loudness._warned = True
        return wav
    try:
        loudness = pyloudnorm.Meter(sr).integrated_loudness(wav)
        gain = 10.0 ** ((target_lufs - loudness) / 20.0)
        if math.isfinite(gain) and gain > 0.0:
            # pyloudnorm returns float64; keep the clip float32 for the tokenizer/encoders.
            wav = (wav * gain).astype(wav.dtype)
    except Exception as e:
        print(f"[WARN] Reference loudness normalization skipped: {e}")
    return wav


class ChatterboxTurboTTS(ChatterboxTTS):
    ENC_COND_LEN = 15 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR
    model_label = "Turbo"
    supports_exaggeration = False
    supports_cfg = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Building conditionals tokenizes up to 15 s of reference audio; the pipeline
        # calls generate() once per chunk with the same file, so cache them.
        self._cond_cache = {}
        self._cond_lock = threading.Lock()

    def to(self, device) -> 'ChatterboxTurboTTS':
        super().to(device)
        with self._cond_lock:
            self._cond_cache.clear()
        return self

    @classmethod
    def from_local(cls, ckpt_dir, device) -> 'ChatterboxTurboTTS':
        ckpt_dir = Path(ckpt_dir)
        map_location = torch.device('cpu') if device in ["cpu", "mps"] else None

        ve = VoiceEncoder()
        ve.load_state_dict(load_file(ckpt_dir / "ve.safetensors"))
        ve.to(device).eval()

        t3 = T3(T3Config.turbo())
        t3_state = load_file(ckpt_dir / "t3_turbo_v1.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        # GPT-2's token embedding is unused (T3 has its own); drop it to save memory.
        del t3.tfmr.wte
        t3.to(device).eval()
        t3_dtype = _pick_t3_dtype(device)
        if t3_dtype != torch.float32:
            t3.set_inference_dtype(t3_dtype)
        print(f"T3 (Turbo) backbone dtype: {t3_dtype}")

        s3gen = S3Gen(meanflow=True)
        s3gen.load_state_dict(load_file(ckpt_dir / "s3gen_meanflow.safetensors"), strict=False)
        s3gen.to(device).eval()

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if len(tokenizer) != TEXT_VOCAB_SIZE:
            print(f"[WARN] Turbo tokenizer has {len(tokenizer)} tokens, expected {TEXT_VOCAB_SIZE}")

        conds = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            conds = Conditionals.load(builtin_voice, map_location=map_location).to(device)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(cls, device) -> 'ChatterboxTurboTTS':
        if device == "mps" and not torch.backends.mps.is_available():
            print("MPS not available; using CPU.")
            device = "cpu"
        kwargs = dict(
            repo_id=REPO_ID,
            token=os.getenv("HF_TOKEN") or None,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"],
        )
        try:
            local_path = snapshot_download(**kwargs)
        except Exception as e:
            # Some hf_xet versions fail on the Xet backend; retry over plain HTTP.
            if "xet" not in str(e).lower() and "hex hash" not in str(e).lower():
                raise
            logger.warning("Xet download failed (%s); retrying with Xet disabled.", e)
            import huggingface_hub.constants as hf_constants
            hf_constants.HF_HUB_DISABLE_XET = True
            local_path = snapshot_download(**kwargs)
        return cls.from_local(local_path, device)

    # ---------- Conditionals ----------
    def _build_conditionals(self, wav_fpath, exaggeration=0.0) -> Conditionals:
        s3gen_ref_wav, sr = librosa.load(wav_fpath, sr=S3GEN_SR)
        if len(s3gen_ref_wav) / sr <= 5.0:
            print(f"[WARN] Turbo works best with a reference voice longer than 5 seconds "
                  f"({len(s3gen_ref_wav) / sr:.1f}s given).")
        s3gen_ref_wav = _norm_loudness(s3gen_ref_wav, sr)
        ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

        s3gen_ref_dict = self.s3gen.embed_ref(s3gen_ref_wav[:self.DEC_COND_LEN], S3GEN_SR, device=self.device)

        plen = self.t3.hp.speech_cond_prompt_len
        prompt_tokens, _ = self.s3gen.tokenizer.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
        prompt_tokens = torch.atleast_2d(prompt_tokens).to(self.device)

        ve_embed = torch.from_numpy(self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR))
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=prompt_tokens,
            emotion_adv=None,  # Turbo has no emotion conditioning
        ).to(device=self.device)
        return Conditionals(t3_cond, s3gen_ref_dict)

    def _clone_conditionals(self, conds: Conditionals, exaggeration=None) -> Conditionals:
        # Fresh copy per call: T3 caches the prompt embedding on the T3Cond it is given.
        c = conds.t3
        t3_cond = T3Cond(
            speaker_emb=c.speaker_emb.clone(),
            cond_prompt_speech_tokens=None if c.cond_prompt_speech_tokens is None else c.cond_prompt_speech_tokens.clone(),
            emotion_adv=None,
        ).to(device=self.device)
        gen = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in conds.gen.items()}
        return Conditionals(t3_cond, gen)

    def _conditionals_for(self, audio_prompt_path: Optional[str]) -> Conditionals:
        if not audio_prompt_path:
            if self.default_conds is None:
                raise RuntimeError("No default speaker embedding available; provide a reference voice.")
            return self._clone_conditionals(self.default_conds)
        try:
            key = (os.path.abspath(audio_prompt_path), os.path.getmtime(audio_prompt_path), self.device)
        except OSError:
            key = None
        with self._cond_lock:
            cached = self._cond_cache.get(key) if key else None
        if cached is None:
            cached = self._build_conditionals(audio_prompt_path)
            if key:
                with self._cond_lock:
                    self._cond_cache = {key: cached}  # keep only the latest voice
        return self._clone_conditionals(cached)

    # ---------- Generation ----------
    def generate(
        self,
        text: str,
        audio_prompt_path: Optional[str] = None,
        exaggeration: float = 0.0,
        cfg_weight: float = 0.0,
        temperature: float = 0.8,
        apply_watermark: bool = False,
        generator: Optional[torch.Generator] = None,
        top_k: int = TOP_K,
        top_p: float = TOP_P,
        repetition_penalty: float = REPETITION_PENALTY,
        **kwargs,
    ) -> torch.Tensor:
        """Synthesize `text`. `exaggeration` and `cfg_weight` are ignored (unsupported by Turbo)."""
        text = punc_norm(text)
        text_tokens = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        conds_local = self._conditionals_for(audio_prompt_path)

        devices = [torch.cuda.current_device()] if str(self.device).startswith("cuda") else []
        with torch.inference_mode(), torch.random.fork_rng(devices=devices, enabled=True):
            if generator is not None:
                seed_int = int(generator.initial_seed())
                torch.manual_seed(seed_int)
                if devices:
                    torch.cuda.manual_seed_all(seed_int)

            speech_tokens = self.t3.inference(
                t3_cond=conds_local.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                cfg_weight=0.0,
                generator=generator,
            )
            speech_tokens = drop_invalid_tokens(speech_tokens[0])
            speech_tokens = speech_tokens[speech_tokens < 6561].to(self.device)
            # Trailing silence tokens so the decoder doesn't clip the last word.
            silence = torch.full((3,), S3GEN_SIL, dtype=torch.long, device=self.device)
            speech_tokens = torch.cat([speech_tokens, silence])

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=conds_local.gen,
                n_cfm_timesteps=N_CFM_TIMESTEPS,
            )
            wav_np = wav.squeeze(0).detach().cpu().numpy()
            if apply_watermark and hasattr(self, "watermarker"):
                with _WATERMARK_LOCK:
                    wav_np = self.watermarker.apply_watermark(wav_np, sample_rate=self.sr)
            return torch.from_numpy(wav_np).unsqueeze(0)

    def generate_batch(self, texts: List[str], audio_prompt_paths=None, **kwargs) -> List[torch.Tensor]:
        """One generate() per text (Turbo has no vectorized batch path)."""
        audio_prompt_paths = audio_prompt_paths or [None] * len(texts)
        return [self.generate(t, audio_prompt_path=ap, **kwargs) for t, ap in zip(texts, audio_prompt_paths)]
