import os
from pathlib import Path
import shutil
import subprocess
import traceback
import wave

# Tüm önbellek, geçici ve HF uyarı ayarlarını C: yerine D: sürücüsüne sabitle
_CACHE_BASE = Path(r"D:\ai_cache")
_ENV_FORCED = {
    "HF_HOME": str(_CACHE_BASE / "huggingface"),
    "HUGGINGFACE_HUB_CACHE": str(_CACHE_BASE / "huggingface" / "hub"),
    "HF_HUB_CACHE": str(_CACHE_BASE / "huggingface" / "hub"),
    "TORCH_HOME": str(_CACHE_BASE / "torch"),
    "XDG_CACHE_HOME": str(_CACHE_BASE / "xdg"),
    "TEMP": str(_CACHE_BASE / "temp"),
    "TMP": str(_CACHE_BASE / "temp"),
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}
for _k, _v in _ENV_FORCED.items():
    os.environ[_k] = _v
    if _k != "HF_HUB_DISABLE_SYMLINKS_WARNING":
        Path(_v).mkdir(parents=True, exist_ok=True)

import numpy as np
import pyttsx3

_CHATTERBOX_MODEL = None
_CHATTERBOX_UNAVAILABLE = False


class _DummyWatermarker:
    """perth.PerthImplicitWatermarker None geldiğinde kullanılan güvenli yedek."""

    def __call__(self, wav, sample_rate=None, *args, **kwargs):
        return wav

    def apply_watermark(self, wav, sample_rate=None, *args, **kwargs):
        return wav


def _patch_perth_if_needed() -> None:
    try:
        import perth

        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            perth.PerthImplicitWatermarker = _DummyWatermarker
    except Exception:
        pass


def _save_wav_tensor_no_torchcodec(out_wav: Path, wav_tensor, sample_rate: int) -> None:
    """torchcodec gerektirmeden PyTorch ses tensörünü 16-bit PCM WAV olarak kaydeder."""
    import torch

    if isinstance(wav_tensor, torch.Tensor):
        audio = wav_tensor.detach().cpu().float().numpy()
    else:
        audio = np.asarray(wav_tensor, dtype=np.float32)

    audio = np.squeeze(audio)
    if audio.ndim == 0:
        audio = audio.reshape(1)
    elif audio.ndim > 1:
        # (channels, samples) -> (samples, channels)
        audio = np.transpose(audio)

    audio = np.clip(audio, -1.0, 1.0)
    pcm16 = (audio * 32767.0).astype(np.int16)

    channels = 1 if pcm16.ndim == 1 else pcm16.shape[1]
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def apply_audio_filters_ffmpeg(
    in_wav: Path,
    out_wav: Path,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
) -> Path:
    """WAV dosyasına hız (atempo) ve gerekirse perde (pitch) ayarı uygular."""
    speed = max(0.5, min(2.0, float(speed)))
    filters: list[str] = []

    if abs(pitch_semitones) > 1e-3:
        pitch_factor = 2.0 ** (float(pitch_semitones) / 12.0)
        sample_rate = 24000
        filters.append(f"asetrate={sample_rate * pitch_factor:.3f}")
        filters.append(f"aresample={sample_rate}")
        effective_speed = speed / pitch_factor
    else:
        effective_speed = speed

    while effective_speed < 0.5 - 1e-3:
        filters.append("atempo=0.5")
        effective_speed /= 0.5
    while effective_speed > 2.0 + 1e-3:
        filters.append("atempo=2.0")
        effective_speed /= 2.0
    if abs(effective_speed - 1.0) > 1e-3:
        filters.append(f"atempo={max(0.5, min(2.0, effective_speed)):.4f}")

    if not filters:
        if in_wav.resolve() != out_wav.resolve():
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(in_wav, out_wav)
        return out_wav

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("Sistemde 'ffmpeg' bulunamadı.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(in_wav),
        "-filter:a",
        ",".join(filters),
        "-ac",
        "1",
        "-ar",
        "24000",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg ses işleme hatası:\n{res.stderr.strip()}")
    return out_wav


def _get_chatterbox_model():
    global _CHATTERBOX_MODEL, _CHATTERBOX_UNAVAILABLE
    if _CHATTERBOX_UNAVAILABLE:
        return None
    if _CHATTERBOX_MODEL is not None:
        return _CHATTERBOX_MODEL

    try:
        _patch_perth_if_needed()
        import torch
        import torchaudio as ta

        _patch_perth_if_needed()
        from chatterbox.tts import ChatterboxTTS

        _patch_perth_if_needed()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Chatterbox TTS yükleniyor (device={device})...")
        print("HF_HOME:", os.environ.get("HF_HOME"))

        model = ChatterboxTTS.from_pretrained(device=device)
        if model is None:
            raise RuntimeError("ChatterboxTTS.from_pretrained() None döndürdü.")

        _CHATTERBOX_MODEL = (model, ta)
        return _CHATTERBOX_MODEL
    except Exception as exc:
        print(f"Chatterbox kullanılamadı ({exc}), yedek TTS'e geçiliyor.")
        print("--- TAM HATA İZİ (TRACEBACK) BAŞLANGIÇ ---")
        traceback.print_exc()
        print("--- TAM HATA İZİ (TRACEBACK) BİTİŞ ---")
        _CHATTERBOX_UNAVAILABLE = True
        return None


def _synth_with_chatterbox(text: str, raw_wav: Path, ref_wav_path: str | None, emotion: str) -> bool:
    loaded = _get_chatterbox_model()
    if not loaded:
        return False

    model, _ta = loaded
    exaggeration_map = {
        "Doğal": 0.5,
        "Enerjik / YouTube": 0.7,
        "Sakin": 0.35,
        "Gergin / Ciddi": 0.6,
        "Fısıltı": 0.3,
    }
    exaggeration = exaggeration_map.get(emotion, 0.5)

    kwargs = {"exaggeration": exaggeration}
    if ref_wav_path:
        ref_p = Path(ref_wav_path)
        if ref_p.exists() and ref_p.stat().st_size > 0:
            kwargs["audio_prompt_path"] = str(ref_p.resolve())
            print("Referans ses kullanılıyor:", kwargs["audio_prompt_path"])
        else:
            print(f"Uyarı: Referans ses bulunamadı veya boş: {ref_wav_path}")

    wav_tensor = model.generate(text, **kwargs)
    _save_wav_tensor_no_torchcodec(raw_wav, wav_tensor, model.sr)
    return True


def _pick_voice_id(engine: pyttsx3.Engine, prefer_male: bool = True) -> str | None:
    voices = engine.getProperty("voices") or []
    male_keywords = ("david", "mark", "guy", "ryan", "male", "erkek", "tolga", "emre")
    female_keywords = ("zira", "hazel", "aria", "samantha", "female", "kadın", "yelda")

    if prefer_male:
        for v in voices:
            vname = (getattr(v, "name", "") or "").lower()
            if any(k in vname for k in male_keywords):
                return v.id
        for v in voices:
            vname = (getattr(v, "name", "") or "").lower()
            if not any(k in vname for k in female_keywords):
                return v.id

    for v in voices:
        vname = (getattr(v, "name", "") or "").lower()
        langs = " ".join(str(x).lower() for x in (getattr(v, "languages", None) or []))
        if "en" in langs or "english" in vname:
            return v.id

    return voices[0].id if voices else None


def _synth_fallback_pyttsx3(
    text: str,
    raw_wav: Path,
    emotion: str,
    prefer_male: bool = True,
) -> bool:
    raw_wav.parent.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    voice_id = _pick_voice_id(engine, prefer_male=prefer_male)
    selected_name = ""
    if voice_id:
        engine.setProperty("voice", voice_id)
        for v in engine.getProperty("voices") or []:
            if v.id == voice_id:
                selected_name = getattr(v, "name", "") or voice_id
                break
    print(f"Yedek ses (pyttsx3) kullanılıyor: {selected_name or 'Varsayılan'}")

    base_rate = int(engine.getProperty("rate") or 175)
    emotion_rate_delta = {
        "Doğal": 0,
        "Enerjik / YouTube": 25,
        "Sakin": -20,
        "Gergin / Ciddi": -10,
        "Fısıltı": -25,
    }
    engine.setProperty("rate", max(90, min(280, base_rate + emotion_rate_delta.get(emotion, 0))))
    engine.setProperty("volume", 1.0)
    engine.save_to_file(text, str(raw_wav))
    engine.runAndWait()
    engine.stop()

    used_male_voice = any(k in (selected_name or "").lower() for k in ("david", "mark", "guy", "ryan", "male"))
    return used_male_voice


def synthesize_line(
    text: str,
    out_wav_str: str,
    ref_wav_path: str | None = None,
    speed: float = 1.0,
    emotion: str = "Doğal",
    prefer_male: bool = True,
) -> Path:
    """
    Metni referans sesten klonlayarak (mümkünse Chatterbox ile, değilse yedek TTS ile)
    İngilizce konuşma sesine çevirir, hız ve gerekirse perde ayarı uygular.
    """
    out_wav = Path(out_wav_str)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    clean_text = (text or "").strip() or "Empty line."
    raw_wav = out_wav.with_suffix(".raw.wav")

    pitch_semitones = 0.0
    cloned = _synth_with_chatterbox(clean_text, raw_wav, ref_wav_path=ref_wav_path, emotion=emotion)
    if not cloned:
        found_male = _synth_fallback_pyttsx3(
            clean_text,
            raw_wav,
            emotion=emotion,
            prefer_male=prefer_male,
        )
        if prefer_male and not found_male:
            pitch_semitones = -3.0

    if not raw_wav.exists() or raw_wav.stat().st_size == 0:
        raise RuntimeError(f"TTS ses dosyası üretilemedi veya boş: {raw_wav}")

    return apply_audio_filters_ffmpeg(
        raw_wav,
        out_wav,
        speed=speed,
        pitch_semitones=pitch_semitones,
    )


if __name__ == "__main__":
    ref_sample = Path(r"D:\dub-studio\output\ref_sunucu.wav")
    test_out = Path(r"D:\dub-studio\output\test_cloned_en.wav")
    test_text = "Hello everyone, welcome back to the channel. Today we are testing voice cloning."

    saved = synthesize_line(
        test_text,
        str(test_out),
        ref_wav_path=str(ref_sample) if ref_sample.exists() else None,
        speed=1.0,
        emotion="Enerjik / YouTube",
        prefer_male=True,
    )
    print("Üretilen ses:", saved.resolve())