from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess


@dataclass
class SubtitleItem:
    index: int
    start_str: str
    end_str: str
    start_sec: float
    end_sec: float
    text: str


TIME_PATTERN = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def time_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(srt_path_str: str) -> list[SubtitleItem]:
    srt_path = Path(srt_path_str)
    if not srt_path.exists():
        raise FileNotFoundError(f"SRT dosyası bulunamadı: {srt_path}")

    raw_text = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", raw_text.strip())

    items: list[SubtitleItem] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        # İlk satır genelde sıra numarasıdır
        idx_line = lines[0]
        time_line_idx = 1 if idx_line.isdigit() and len(lines) >= 3 else 0
        if time_line_idx >= len(lines):
            continue

        match = TIME_PATTERN.search(lines[time_line_idx])
        if not match:
            continue

        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        start_sec = time_to_seconds(h1, m1, s1, ms1)
        end_sec = time_to_seconds(h2, m2, s2, ms2)

        text_lines = lines[time_line_idx + 1 :]
        text = " ".join(text_lines).strip()
        if not text:
            continue

        idx_num = int(idx_line) if idx_line.isdigit() else len(items) + 1
        start_str = f"{h1}:{m1}:{s1}.{ms1}"
        end_str = f"{h2}:{m2}:{s2}.{ms2}"

        items.append(
            SubtitleItem(
                index=idx_num,
                start_str=start_str,
                end_str=end_str,
                start_sec=start_sec,
                end_sec=end_sec,
                text=text,
            )
        )

    return items


def extract_reference_clip(
    media_path_str: str,
    out_wav_str: str,
    start_sec: float,
    end_sec: float,
    sample_rate: int = 24000,
) -> Path:
    media_path = Path(media_path_str)
    out_wav = Path(out_wav_str)

    if not media_path.exists():
        raise FileNotFoundError(f"Kaynak medya bulunamadı: {media_path}")
    if end_sec <= start_sec:
        raise ValueError("Bitiş saniyesi başlangıç saniyesinden büyük olmalıdır.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("Sistemde 'ffmpeg' bulunamadı.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    duration = end_sec - start_sec

    # Ses klonlama modelleri için temiz, gürültüsüz, mono WAV üretir
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(media_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-vn",
        str(out_wav),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg kesit hatası:\n{result.stderr.strip()}")

    return out_wav


if __name__ == "__main__":
    SRT_FILE = r"D:\dub-studio\output\test_3dk.srt"
    VIDEO_FILE = r"D:\dub-studio\test_3dk.mp4"
    REF_OUT = r"D:\dub-studio\output\ref_speaker_1.wav"

    subs = parse_srt(SRT_FILE)
    print(f"Toplam {len(subs)} altyazı satırı okundu.")
    for s in subs[:3]:
        print(f"  #{s.index} [{s.start_sec:.2f}s - {s.end_sec:.2f}s]: {s.text}")

    # Örnek: 5. saniyeden 13. saniyeye (8 saniyelik) referans ses kesiti al
    saved_ref = extract_reference_clip(VIDEO_FILE, REF_OUT, start_sec=5.0, end_sec=13.0)
    print(f"Referans ses kesiti kaydedildi: {saved_ref.resolve()}")

def sanitize_ref_stem(label: str, fallback: str = "ref_clip") -> str:
    """Referans etiketini güvenli dosya adı gövdesine dönüştürür."""
    cleaned = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_"
        for ch in (label or "").strip()
    ).strip("_")
    return cleaned or fallback