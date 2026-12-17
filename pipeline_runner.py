from __future__ import annotations

import builtins
from functools import wraps
import importlib
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable
import wave

import numpy as np

from tts_engine import synthesize_line

# (yüzde 0-100, adım_kodu, alt_durum_metni, satır_indeksi veya -1)
ProgressCb = Callable[[int, str, str, int], None]

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv"}


def _patch_open_metadata_errors() -> None:
    """Python 3.14'te open(..., metadata_errors=...) hatasını önler."""
    for target_mod in (builtins,):
        orig_fn = getattr(target_mod, "open", None)
        if callable(orig_fn) and not getattr(orig_fn, "_dub_patched", False):
            @wraps(orig_fn)
            def _safe_open(*args, _orig=orig_fn, **kwargs):
                kwargs.pop("metadata_errors", None)
                return _orig(*args, **kwargs)

            _safe_open._dub_patched = True  # type: ignore[attr-defined]
            setattr(target_mod, "open", _safe_open)


_patch_open_metadata_errors()


def _emit(
    cb: ProgressCb | None,
    pct: int,
    stage: str,
    msg: str,
    line_idx: int = -1,
) -> None:
    if cb:
        cb(max(0, min(100, int(pct))), stage, msg, line_idx)


def _read_wav_mono_16k_float32(wav_path: Path) -> np.ndarray:
    """WAV dosyasını PyAV kullanmadan 16kHz mono float32 numpy dizisine çevirir."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Desteklenmeyen WAV sample width: {sampwidth} byte")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.float32)

    if framerate != 16000 and len(audio) > 0:
        new_len = int(round(len(audio) * 16000.0 / framerate))
        old_idx = np.linspace(0.0, len(audio) - 1.0, num=len(audio), dtype=np.float64)
        new_idx = np.linspace(0.0, len(audio) - 1.0, num=max(1, new_len), dtype=np.float64)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)

    return audio


def extract_audio_wav(video_path: Path, out_wav: Path) -> Path:
    """Video veya ses dosyasından 16kHz mono WAV ses kanalı çıkarır."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if video_path.resolve() == out_wav.resolve() and out_wav.exists():
        return out_wav

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("Sistemde 'ffmpeg' bulunamadı.")

    tmp_wav = out_wav.with_name(f"{out_wav.stem}_tmp.wav")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(tmp_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
        raise RuntimeError(f"Ses çıkarma hatası:\n{res.stderr.strip()}")

    tmp_wav.replace(out_wav)
    return out_wav


def extract_reference_audio_from_media(media_path: Path, ref_cache_dir: Path) -> Path:
    """
    Referans video veya ses dosyasından referans WAV üretir.
    Video dosyalarında ses kanalı otomatik ayrıştırılır.
    """
    ref_cache_dir.mkdir(parents=True, exist_ok=True)
    resolved = media_path.resolve()
    if resolved.suffix.lower() == ".wav":
        return resolved

    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in resolved.stem).strip("_")
    safe_stem = safe_stem or "ref_clip"
    out_wav = ref_cache_dir / f"{safe_stem}_ref.wav"
    return extract_audio_wav(resolved, out_wav)


def transcribe_video_to_lines(
    video_path: Path,
    work_dir: Path,
    default_ref_wav: str = "",
    progress_cb: ProgressCb | None = None,
) -> list[dict[str, Any]]:
    """Adım 1: Videodan Türkçe altyazı satırları çıkarır (%0 -> %100 adım içi)."""
    _emit(progress_cb, 10, "transcribe", "FFmpeg ile 16kHz mono ses ayrıştırılıyor...", -1)
    wav_16k = extract_audio_wav(video_path, work_dir / "source_16k.wav")

    _emit(progress_cb, 35, "transcribe", "Whisper modeli hazırlanıyor ve ses analiz ediliyor...", -1)
    lines: list[dict[str, Any]] = []

    try:
        mod = importlib.import_module("transcribe_test")
        for fn_name in ("transcribe_file", "transcribe_audio", "run_transcribe", "transcribe"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                raw = fn(str(wav_16k))
                if isinstance(raw, list):
                    for i, item in enumerate(raw):
                        if isinstance(item, dict):
                            lines.append(
                                {
                                    "index": i + 1,
                                    "start": float(item.get("start", 0.0)),
                                    "end": float(item.get("end", 0.0)),
                                    "tr_text": str(item.get("text", item.get("tr_text", ""))).strip(),
                                    "en_text": str(item.get("en_text", "")).strip(),
                                    "ref_wav": str(item.get("ref_wav", default_ref_wav)),
                                    "speed": float(item.get("speed", 1.0)),
                                    "emotion": str(item.get("emotion", "Doğal")),
                                    "wav_path": "",
                                    "status": "Deşifre edildi",
                                }
                            )
                    break
    except Exception:
        lines = []

    if not lines:
        from faster_whisper import WhisperModel

        audio_data = _read_wav_mono_16k_float32(wav_16k)
        _emit(progress_cb, 55, "transcribe", "Whisper 'small' (int8) ile satırlar çıkarılıyor...", -1)
        model = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8",
            download_root=str(Path(r"D:\ai_cache\whisper")),
        )
        segments, _ = model.transcribe(audio_data, language="tr", vad_filter=True)
        for i, seg in enumerate(segments):
            txt = (seg.text or "").strip()
            if not txt:
                continue
            lines.append(
                {
                    "index": i + 1,
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "tr_text": txt,
                    "en_text": "",
                    "ref_wav": default_ref_wav,
                    "speed": 1.0,
                    "emotion": "Doğal",
                    "wav_path": "",
                    "status": "Deşifre edildi",
                }
            )

    _emit(progress_cb, 100, "transcribe", f"Deşifre tamamlandı ({len(lines)} satır).", -1)
    return lines


def translate_lines_tr_to_en(
    lines: list[dict[str, Any]],
    progress_cb: ProgressCb | None = None,
) -> list[dict[str, Any]]:
    """Adım 2: Türkçe satırları İngilizceye çevirir."""
    _emit(progress_cb, 10, "translate", "Çeviri motoru yükleniyor...", -1)

    custom_fn = None
    try:
        tmod = importlib.import_module("translator")
        for fn_name in ("translate_tr_to_en", "translate_text", "translate"):
            fn = getattr(tmod, fn_name, None)
            if callable(fn):
                custom_fn = fn
                break
    except Exception:
        custom_fn = None

    argo_tr_fn = None
    if custom_fn is None:
        import argostranslate.translate as argos_tr

        installed = argos_tr.get_installed_languages()
        tr_lang = next((l for l in installed if l.code.startswith("tr")), None)
        en_lang = next((l for l in installed if l.code.startswith("en")), None)
        if not tr_lang or not en_lang:
            raise RuntimeError("Argos Translate 'tr -> en' dil paketi kurulu değil.")
        translator_obj = tr_lang.get_translation(en_lang)
        argo_tr_fn = translator_obj.translate

    total = max(1, len(lines))
    for idx, item in enumerate(lines):
        tr_txt = (item.get("tr_text") or "").strip()
        if not tr_txt:
            item["en_text"] = ""
            item["status"] = "Boş satır"
        else:
            if custom_fn is not None:
                item["en_text"] = str(custom_fn(tr_txt)).strip()
            else:
                item["en_text"] = str(argo_tr_fn(tr_txt)).strip()
            item["status"] = "Çevrildi"

        pct = 15 + int(((idx + 1) / total) * 85)
        _emit(progress_cb, pct, "translate", f"Çevriliyor ({idx + 1}/{total})...", idx)

    _emit(progress_cb, 100, "translate", f"Çeviri tamamlandı ({len(lines)} satır).", -1)
    return lines


def synthesize_and_mix_lines(
    lines: list[dict[str, Any]],
    out_dir: Path,
    default_ref_wav: str | None,
    progress_cb: ProgressCb | None = None,
) -> Path:
    """Adım 3: Satırları kendi referans sesleriyle sentezler ve dub_full.wav üretir."""
    lines_dir = out_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    total = max(1, len(lines))

    for idx, item in enumerate(lines):
        en_txt = (item.get("en_text") or item.get("tr_text") or "").strip() or "Empty line."
        ref_candidate = (item.get("ref_wav") or "").strip() or (default_ref_wav or "")
        ref_path = ref_candidate if (ref_candidate and Path(ref_candidate).exists()) else None
        ref_name = Path(ref_path).name if ref_path else "Varsayılan"

        line_wav = lines_dir / f"line_{idx + 1:03d}.wav"
        start_pct = int((idx / total) * 82)
        _emit(
            progress_cb,
            start_pct,
            "tts_mix",
            f"Satır {idx + 1}/{total} sentezleniyor [{ref_name}, {float(item.get('speed', 1.0)):.2f}x]...",
            idx,
        )

        t0 = time.perf_counter()
        saved = synthesize_line(
            text=en_txt,
            out_wav_str=str(line_wav),
            ref_wav_path=ref_path,
            speed=float(item.get("speed", 1.0)),
            emotion=str(item.get("emotion", "Doğal")),
            prefer_male=True,
        )
        elapsed = time.perf_counter() - t0
        item["wav_path"] = str(saved)
        item["status"] = f"Ses hazır ({elapsed:.1f}s)"

        done_pct = int(((idx + 1) / total) * 82)
        _emit(
            progress_cb,
            done_pct,
            "tts_mix",
            f"Satır {idx + 1}/{total} tamamlandı ({elapsed:.1f}s).",
            idx,
        )

    _emit(progress_cb, 86, "tts_mix", "Satır sesleri zaman çizelgesinde birleştiriliyor...", -1)
    out_wav = out_dir / "dub_full.wav"
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    mixed_custom = False
    try:
        amod = importlib.import_module("audio_mixer")
        for fn_name in ("mix_lines_to_wav", "mix_segments", "build_dub_track", "mix_audio"):
            fn = getattr(amod, fn_name, None)
            if callable(fn):
                res = fn(lines, str(out_wav))
                if res and Path(res).exists():
                    mixed_custom = True
                    break
    except Exception:
        mixed_custom = False

    if not mixed_custom:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise FileNotFoundError("Sistemde 'ffmpeg' bulunamadı.")

        valid_items = [x for x in lines if x.get("wav_path") and Path(x["wav_path"]).exists()]
        if not valid_items:
            raise RuntimeError("Miksaj için üretilmiş satır WAV dosyası bulunamadı.")

        _emit(progress_cb, 92, "tts_mix", "FFmpeg ile çoklu kanal miksajı yapılıyor...", -1)
        cmd: list[str] = [ffmpeg_bin, "-y"]
        filter_parts: list[str] = []
        mix_inputs: list[str] = []

        for i, item in enumerate(valid_items):
            cmd.extend(["-i", str(item["wav_path"])])
            delay_ms = max(0, int(float(item.get("start", 0.0)) * 1000))
            label = f"s{i}"
            filter_parts.append(
                f"[{i}:a]aresample=24000,aformat=sample_fmts=fltp:channel_layouts=mono,adelay={delay_ms}|{delay_ms}[{label}]"
            )
            mix_inputs.append(f"[{label}]")

        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=longest:normalize=0,volume=1.0[aout]"
        )
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[aout]",
                "-ac",
                "1",
                "-ar",
                "24000",
                str(out_wav),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"Miksaj hatası:\n{proc.stderr.strip()}")

    _emit(progress_cb, 100, "tts_mix", "Ses sentezi ve dub_full.wav birleştirme tamamlandı.", -1)
    return out_wav


def mux_dubbed_video(
    video_path: Path,
    dub_wav: Path,
    out_mp4: Path,
    progress_cb: ProgressCb | None = None,
) -> Path:
    """Adım 4: Ana videodaki sesi dub_full.wav ile değiştirip yeni video üretir."""
    _emit(progress_cb, 15, "video", "Kaynak video ve dublaj sesi doğrulanıyor...", -1)
    if not video_path.exists():
        raise FileNotFoundError(f"Kaynak video bulunamadı: {video_path}")
    if not dub_wav.exists():
        raise FileNotFoundError(f"Dublaj sesi bulunamadı: {dub_wav}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("Sistemde 'ffmpeg' bulunamadı.")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f"{out_mp4.stem}_tmp.mp4")

    _emit(progress_cb, 50, "video", "Video akışı korunarak AAC dublaj kanalı yazılıyor...", -1)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(dub_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"Video birleştirme hatası:\n{proc.stderr.strip()}")

    _emit(progress_cb, 90, "video", "Çıktı dosyası sonlandırılıyor...", -1)
    tmp_mp4.replace(out_mp4)
    _emit(progress_cb, 100, "video", f"Dublajlı video hazır: {out_mp4.name}", -1)
    return out_mp4