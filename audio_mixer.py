import shutil
import subprocess
from pathlib import Path


def mix_dub_tracks(
    line_entries: list[dict],
    out_mix_str: str,
    total_duration_sec: float | None = None,
    sample_rate: int = 24000,
) -> Path:
    """
    line_entries içindeki her eleman:
      {"wav_path": Path/str, "start_sec": float, "end_sec": float}
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("Sistemde 'ffmpeg' bulunamadı.")

    out_mix = Path(out_mix_str)
    out_mix.parent.mkdir(parents=True, exist_ok=True)

    valid_entries = []
    max_end = total_duration_sec or 0.0
    for item in line_entries:
        p = Path(item["wav_path"])
        if p.exists():
            start_ms = max(0, int(round(float(item["start_sec"]) * 1000)))
            end_sec = float(item.get("end_sec", item["start_sec"] + 2.0))
            max_end = max(max_end, end_sec)
            valid_entries.append((p, start_ms))

    if not valid_entries:
        raise ValueError("Birleştirilecek üretilmiş satır sesi bulunamadı.")

    total_ms = max(1000, int(round((max_end + 1.0) * 1000)))

    # Sessiz arka plan kanalı (anullsrc) + her satır için gecikme (adelay) + amix
    inputs: list[str] = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-t",
        f"{total_ms / 1000.0:.3f}",
        "-i",
        f"anullsrc=r={sample_rate}:cl=mono",
    ]
    filter_parts: list[str] = []
    mix_inputs: list[str] = ["[0:a]"]

    for idx, (wav_file, delay_ms) in enumerate(valid_entries, start=1):
        inputs.extend(["-i", str(wav_file)])
        label = f"a{idx}"
        # adelay: mono kanal için gecikme (ms)
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[{label}]")
        mix_inputs.append(f"[{label}]")

    n_streams = len(mix_inputs)
    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={n_streams}:duration=first:normalize=0,volume=1.0[outa]"
    )

    cmd = inputs + [
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[outa]",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(out_mix),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Ses birleştirme hatası:\n{res.stderr.strip()}")

    return out_mix