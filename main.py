import builtins
from functools import wraps
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any


def _patch_open_metadata_errors() -> None:
    """Python 3.14'te open(..., metadata_errors=...) hatasını önler."""
    for target_mod in (builtins, io):
        orig_fn = getattr(target_mod, "open", None)
        if callable(orig_fn) and not getattr(orig_fn, "_dub_patched", False):
            @wraps(orig_fn)
            def _safe_open(*args, _orig=orig_fn, **kwargs):
                kwargs.pop("metadata_errors", None)
                return _orig(*args, **kwargs)

            _safe_open._dub_patched = True  # type: ignore[attr-defined]
            setattr(target_mod, "open", _safe_open)


_patch_open_metadata_errors()

_CACHE_BASE = Path(r"D:\ai_cache")
for _k, _v in {
    "HF_HOME": str(_CACHE_BASE / "huggingface"),
    "HUGGINGFACE_HUB_CACHE": str(_CACHE_BASE / "huggingface" / "hub"),
    "HF_HUB_CACHE": str(_CACHE_BASE / "huggingface" / "hub"),
    "TORCH_HOME": str(_CACHE_BASE / "torch"),
    "XDG_CACHE_HOME": str(_CACHE_BASE / "xdg"),
    "TEMP": str(_CACHE_BASE / "temp"),
    "TMP": str(_CACHE_BASE / "temp"),
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}.items():
    os.environ.setdefault(_k, _v)

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from clip_and_srt import extract_reference_clip
from pipeline_runner import (
    extract_reference_audio_from_media,
    mux_dubbed_video,
    synthesize_and_mix_lines,
    transcribe_video_to_lines,
    translate_lines_tr_to_en,
)

EMOTIONS = ["Doğal", "Enerjik / YouTube", "Sakin", "Gergin / Ciddi", "Fısıltı"]
STUDIO_ROOT = Path(r"D:\dub-studio")
PROJECTS_ROOT = STUDIO_ROOT / "projects"
RECENT_PROJECTS_FILE = STUDIO_ROOT / "recent_projects.json"


def _sanitize_ref_stem(label: str, fallback: str = "ref_clip") -> str:
    cleaned = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_"
        for ch in (label or "").strip()
    ).strip("_")
    return cleaned or fallback


def _slugify_project_folder(name: str, fallback: str = "yeni_proje") -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_-").lower()
    return slug or fallback


def _fmt_sec(sec: float) -> str:
    total_ms = max(0, int(round(sec * 1000)))
    h = total_ms // 3_600_000
    rem = total_ms % 3_600_000
    m = rem // 60_000
    rem %= 60_000
    s = rem // 1000
    ms = (rem % 1000) // 10
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:02d}"
    return f"{m:02d}:{s:02d}.{ms:02d}"


class NewProjectDialog(QDialog):
    """Yeni proje oluştururken proje adı ve proje klasörünü belirler."""

    def __init__(self, base_projects_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Yeni Dublaj Projesi")
        self.resize(520, 190)
        self.base_projects_dir = base_projects_dir

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        form = QFormLayout()
        form.setSpacing(10)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Örn: Bolum_01_Inceleme")
        self.name_edit.textChanged.connect(self._on_name_changed)

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText("Proje klasörü...")
        btn_browse = QPushButton("Klasör Seç")
        btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(btn_browse)

        form.addRow("<b>Proje Adı:</b>", self.name_edit)
        form.addRow("<b>Proje Klasörü:</b>", dir_row)
        layout.addLayout(form)

        self._manual_dir = False
        self.dir_edit.textEdited.connect(lambda _t: setattr(self, "_manual_dir", True))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Projeyi Oluştur")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("İptal")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Varsayılan öneri
        idx = 1
        while (self.base_projects_dir / f"proje_{idx:02d}").exists():
            idx += 1
        self.name_edit.setText(f"Proje_{idx:02d}")

    def _on_name_changed(self, text: str) -> None:
        if self._manual_dir:
            return
        folder = _slugify_project_folder(text, fallback="yeni_proje")
        self.dir_edit.setText(str(self.base_projects_dir / folder))

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Proje Klasörünü Seç",
            self.dir_edit.text().strip() or str(self.base_projects_dir),
        )
        if chosen:
            self._manual_dir = True
            self.dir_edit.setText(chosen)

    def _on_accept(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "Eksik Bilgi", "Lütfen bir proje adı girin.")
            return
        if not self.dir_edit.text().strip():
            QMessageBox.warning(self, "Eksik Bilgi", "Lütfen geçerli bir proje klasörü seçin.")
            return
        self.accept()

    def get_project_info(self) -> tuple[str, Path]:
        name = self.name_edit.text().strip()
        pdir = Path(self.dir_edit.text().strip()).resolve()
        return name, pdir


class ReferenceClipTrimmerDialog(QDialog):
    """Ana videoyu oynatıp ince ayarla seçilen kesitleri ayrı referans WAV olarak kaydeder."""

    reference_saved = Signal(dict)

    def __init__(
        self,
        video_path: str,
        ref_cache_dir: Path,
        existing_count: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Video Oynatıcı & İnce Ayarlı Referans Kesit Kaydedici")
        self.resize(980, 680)

        self.video_path = Path(video_path) if video_path else Path()
        self.ref_cache_dir = ref_cache_dir
        self.ref_cache_dir.mkdir(parents=True, exist_ok=True)
        self.existing_count = existing_count

        self._duration_sec: float = 0.0
        self._preview_stop_sec: float | None = None
        self._seeking_slider: bool = False

        self._setup_player()
        self._build_ui()
        if str(self.video_path) and self.video_path.exists():
            self._load_media(self.video_path)

    def _setup_player(self) -> None:
        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.audio_out.setVolume(0.85)
        self.player.setAudioOutput(self.audio_out)

        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)
        self.player.errorOccurred.connect(self._on_player_error)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(12, 12, 12, 12)

        top_row = QHBoxLayout()
        vid_name = self.video_path.name if str(self.video_path) else "Seçilmedi"
        self.src_lbl = QLabel(f"<b>Kaynak Video:</b> {vid_name}")
        btn_change_vid = QPushButton("Video Aç")
        btn_change_vid.clicked.connect(self._choose_another_video)
        top_row.addWidget(self.src_lbl, 1)
        top_row.addWidget(btn_change_vid)
        layout.addLayout(top_row)

        vid_frame = QFrame()
        vid_frame.setObjectName("card")
        vid_layout = QVBoxLayout(vid_frame)
        vid_layout.setContentsMargins(6, 6, 6, 6)

        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumHeight(300)
        self.player.setVideoOutput(self.video_widget)
        vid_layout.addWidget(self.video_widget, 1)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 1000)
        self.seek_slider.sliderPressed.connect(self._on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        self.seek_slider.valueChanged.connect(self._on_slider_moved)
        vid_layout.addWidget(self.seek_slider)

        ctrl_row = QHBoxLayout()
        self.btn_play_pause = QPushButton("▶ Oynat")
        self.btn_play_pause.clicked.connect(self._toggle_play_pause)

        self.btn_stop = QPushButton("⏹ Durdur")
        self.btn_stop.clicked.connect(self._stop_playback)

        self.time_lbl = QLabel("00:00.00 / 00:00.00 (0.00s)")
        self.time_lbl.setStyleSheet("font-weight: 600; color: #58A6FF;")

        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(85)
        self.vol_slider.setMaximumWidth(110)
        self.vol_slider.setToolTip("Ses Seviyesi")
        self.vol_slider.valueChanged.connect(lambda v: self.audio_out.setVolume(v / 100.0))

        ctrl_row.addWidget(self.btn_play_pause)
        ctrl_row.addWidget(self.btn_stop)
        ctrl_row.addSpacing(10)
        ctrl_row.addWidget(self.time_lbl)
        ctrl_row.addStretch()
        ctrl_row.addWidget(QLabel("Ses:"))
        ctrl_row.addWidget(self.vol_slider)
        vid_layout.addLayout(ctrl_row)

        layout.addWidget(vid_frame, 1)

        trim_card = QFrame()
        trim_card.setObjectName("card")
        trim_layout = QVBoxLayout(trim_card)
        trim_layout.setContentsMargins(12, 10, 12, 10)
        trim_layout.setSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        grid.addWidget(QLabel("<b>Başlangıç (sn):</b>"), 0, 0)
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setDecimals(2)
        self.start_spin.setRange(0.0, 99999.0)
        self.start_spin.setSingleStep(0.10)
        self.start_spin.setValue(0.0)
        self.start_spin.valueChanged.connect(self._update_seg_info)
        grid.addWidget(self.start_spin, 0, 1)

        btn_mark_start = QPushButton("📍 Şu Anı Başlangıç Yap")
        btn_mark_start.clicked.connect(self._mark_start_from_player)
        grid.addWidget(btn_mark_start, 0, 2)

        for col_idx, delta in enumerate((-1.0, -0.1, -0.05, 0.05, 0.1, 1.0), start=3):
            b = QPushButton(f"{delta:+.2f}s" if abs(delta) < 0.1 else f"{delta:+.1f}s")
            b.setMaximumWidth(64)
            b.clicked.connect(lambda _=False, d=delta: self._nudge_spin(self.start_spin, d))
            grid.addWidget(b, 0, col_idx)

        grid.addWidget(QLabel("<b>Bitiş (sn):</b>"), 1, 0)
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setDecimals(2)
        self.end_spin.setRange(0.0, 99999.0)
        self.end_spin.setSingleStep(0.10)
        self.end_spin.setValue(6.0)
        self.end_spin.valueChanged.connect(self._update_seg_info)
        grid.addWidget(self.end_spin, 1, 1)

        btn_mark_end = QPushButton("🏁 Şu Anı Bitiş Yap")
        btn_mark_end.clicked.connect(self._mark_end_from_player)
        grid.addWidget(btn_mark_end, 1, 2)

        for col_idx, delta in enumerate((-1.0, -0.1, -0.05, 0.05, 0.1, 1.0), start=3):
            b = QPushButton(f"{delta:+.2f}s" if abs(delta) < 0.1 else f"{delta:+.1f}s")
            b.setMaximumWidth(64)
            b.clicked.connect(lambda _=False, d=delta: self._nudge_spin(self.end_spin, d))
            grid.addWidget(b, 1, col_idx)

        trim_layout.addLayout(grid)

        save_row = QHBoxLayout()
        self.seg_info_lbl = QLabel("Seçili Süre: 6.00 sn")
        self.seg_info_lbl.setStyleSheet("color: #3FB950; font-weight: 600;")

        self.ref_name_edit = QLineEdit()
        self.ref_name_edit.setPlaceholderText("Referans adı (örn: Sunucu, Karakter_2)...")
        self.ref_name_edit.setText(f"Referans_{self.existing_count + 1}")
        self.ref_name_edit.setMinimumWidth(210)

        btn_preview = QPushButton("🎧 Seçili Aralığı Dinle")
        btn_preview.clicked.connect(self._preview_selection)

        btn_save_ref = QPushButton("💾 Ayrı Referans Olarak Kaydet")
        btn_save_ref.setObjectName("videoBtn")
        btn_save_ref.clicked.connect(self._save_as_reference)

        save_row.addWidget(self.seg_info_lbl)
        save_row.addStretch()
        save_row.addWidget(QLabel("Referans Adı:"))
        save_row.addWidget(self.ref_name_edit)
        save_row.addWidget(btn_preview)
        save_row.addWidget(btn_save_ref)
        trim_layout.addLayout(save_row)

        layout.addWidget(trim_card)
        self._update_seg_info()

    def _load_media(self, path: Path) -> None:
        if not path or not path.exists():
            return
        self.video_path = path.resolve()
        self.src_lbl.setText(f"<b>Kaynak Video:</b> {self.video_path.name}")
        self.player.setSource(QUrl.fromLocalFile(str(self.video_path)))
        self.player.play()

    def _choose_another_video(self) -> None:
        start_dir = (
            str(self.video_path.parent)
            if str(self.video_path) and self.video_path.parent.exists()
            else str(STUDIO_ROOT)
        )
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Referans Kesit Alınacak Videoyu Seç",
            start_dir,
            "Video Dosyaları (*.mp4 *.mkv *.mov *.webm *.avi *.m4v);;Tüm Dosyalar (*)",
        )
        if f:
            self._load_media(Path(f))

    def _on_duration_changed(self, duration_ms: int) -> None:
        self._duration_sec = max(0.0, duration_ms / 1000.0)
        max_sec = max(10.0, self._duration_sec)
        self.start_spin.setMaximum(max_sec)
        self.end_spin.setMaximum(max_sec)
        if self._duration_sec > 0 and self.end_spin.value() > self._duration_sec:
            self.end_spin.setValue(min(self._duration_sec, max(1.0, self.start_spin.value() + 6.0)))
        self._refresh_time_label()

    def _on_position_changed(self, pos_ms: int) -> None:
        cur_sec = max(0.0, pos_ms / 1000.0)

        if self._preview_stop_sec is not None and cur_sec >= self._preview_stop_sec:
            self._preview_stop_sec = None
            self.player.pause()

        if not self._seeking_slider and self._duration_sec > 0:
            ratio = max(0.0, min(1.0, cur_sec / self._duration_sec))
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(int(ratio * 1000))
            self.seek_slider.blockSignals(False)

        self._refresh_time_label(cur_sec)

    def _refresh_time_label(self, cur_sec: float | None = None) -> None:
        if cur_sec is None:
            cur_sec = max(0.0, self.player.position() / 1000.0)
        self.time_lbl.setText(
            f"{_fmt_sec(cur_sec)} / {_fmt_sec(self._duration_sec)} ({cur_sec:.2f}s)"
        )

    def _on_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.btn_play_pause.setText("⏸ Duraklat")
        else:
            self.btn_play_pause.setText("▶ Oynat")

    def _on_player_error(self, error: QMediaPlayer.Error, error_string: str) -> None:
        if error != QMediaPlayer.Error.NoError:
            QMessageBox.warning(self, "Oynatıcı Uyarısı", f"Video oynatılamadı:\n{error_string}")

    def _toggle_play_pause(self) -> None:
        self._preview_stop_sec = None
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _stop_playback(self) -> None:
        self._preview_stop_sec = None
        self.player.stop()

    def _on_slider_pressed(self) -> None:
        self._seeking_slider = True
        self._preview_stop_sec = None

    def _on_slider_moved(self, val: int) -> None:
        if self._duration_sec > 0:
            target_sec = (val / 1000.0) * self._duration_sec
            self._refresh_time_label(target_sec)

    def _on_slider_released(self) -> None:
        self._seeking_slider = False
        if self._duration_sec > 0:
            target_ms = int((self.seek_slider.value() / 1000.0) * self._duration_sec * 1000)
            self.player.setPosition(target_ms)

    def _mark_start_from_player(self) -> None:
        cur = round(max(0.0, self.player.position() / 1000.0), 2)
        self.start_spin.setValue(cur)
        if self.end_spin.value() <= cur:
            self.end_spin.setValue(min(self._duration_sec or cur + 5.0, round(cur + 5.0, 2)))

    def _mark_end_from_player(self) -> None:
        cur = round(max(0.0, self.player.position() / 1000.0), 2)
        self.end_spin.setValue(max(cur, round(self.start_spin.value() + 0.2, 2)))

    def _nudge_spin(self, spin: QDoubleSpinBox, delta: float) -> None:
        new_val = round(spin.value() + delta, 2)
        if self._duration_sec > 0:
            new_val = max(0.0, min(self._duration_sec, new_val))
        else:
            new_val = max(0.0, new_val)
        spin.setValue(new_val)
        self._preview_stop_sec = None
        self.player.setPosition(int(new_val * 1000))

    def _update_seg_info(self) -> None:
        s = self.start_spin.value()
        e = self.end_spin.value()
        dur = e - s
        if dur <= 0:
            self.seg_info_lbl.setText("⚠ Bitiş başlangıçtan büyük olmalı!")
            self.seg_info_lbl.setStyleSheet("color: #F85149; font-weight: 700;")
        else:
            self.seg_info_lbl.setText(f"Seçili Süre: {dur:.2f} sn ({s:.2f}s → {e:.2f}s)")
            self.seg_info_lbl.setStyleSheet("color: #3FB950; font-weight: 600;")

    def _preview_selection(self) -> None:
        s = float(self.start_spin.value())
        e = float(self.end_spin.value())
        if e <= s:
            QMessageBox.warning(self, "Geçersiz Aralık", "Bitiş saniyesi başlangıç saniyesinden büyük olmalıdır.")
            return
        self._preview_stop_sec = e
        self.player.setPosition(int(s * 1000))
        self.player.play()

    def _save_as_reference(self) -> None:
        s = float(self.start_spin.value())
        e = float(self.end_spin.value())
        if e <= s:
            QMessageBox.warning(self, "Geçersiz Aralık", "Bitiş saniyesi başlangıç saniyesinden büyük olmalıdır.")
            return
        if not str(self.video_path) or not self.video_path.exists():
            QMessageBox.warning(self, "Video Bulunamadı", "Geçerli bir kaynak video seçmelisin.")
            return

        raw_label = self.ref_name_edit.text().strip() or f"Referans_{self.existing_count + 1}"
        stem = _sanitize_ref_stem(raw_label, fallback=f"ref_{self.existing_count + 1}")
        out_wav = self.ref_cache_dir / f"{stem}_{int(round(s * 100))}_{int(round(e * 100))}.wav"

        try:
            saved_wav = extract_reference_clip(
                media_path_str=str(self.video_path),
                out_wav_str=str(out_wav),
                start_sec=s,
                end_sec=e,
                sample_rate=24000,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", f"Referans ses kesiti kaydedilemedi:\n{exc}")
            return

        entry = {
            "label": f"{raw_label} ({s:.1f}s-{e:.1f}s)",
            "wav_path": str(saved_wav.resolve()),
            "source_path": f"{self.video_path.name} [{s:.2f}s - {e:.2f}s]",
        }
        self.reference_saved.emit(entry)
        self.existing_count += 1
        self.ref_name_edit.setText(f"Referans_{self.existing_count + 1}")
        QMessageBox.information(
            self,
            "Referans Kaydedildi",
            f"Yeni referans ses eklendi:\n{entry['label']}\nDosya: {saved_wav.name}",
        )

    def closeEvent(self, event) -> None:
        self.player.stop()
        super().closeEvent(event)


class StepPipelineWorker(QThread):
    step_progress = Signal(int, str, str, int)
    lines_ready = Signal(list)
    step_finished = Signal(str, object)
    failed = Signal(str)

    def __init__(
        self,
        stages: list[str],
        video_path: str,
        lines: list[dict[str, Any]],
        out_dir: Path,
        default_ref_wav: str,
        target_mp4_path: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.stages = stages
        self.video_path = video_path
        self.lines = [dict(x) for x in lines]
        self.out_dir = out_dir
        self.default_ref_wav = default_ref_wav
        self.target_mp4_path = target_mp4_path

    def run(self) -> None:
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            work_dir = self.out_dir / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            dub_wav = self.out_dir / "dub_full.wav"

            for stg in self.stages:
                if stg == "transcribe":
                    if not self.video_path or not Path(self.video_path).exists():
                        raise FileNotFoundError("Önce geçerli bir ana kaynak video seçmelisin.")
                    self.lines = transcribe_video_to_lines(
                        video_path=Path(self.video_path),
                        work_dir=work_dir,
                        default_ref_wav=self.default_ref_wav,
                        progress_cb=self.step_progress.emit,
                    )
                    self.lines_ready.emit([dict(x) for x in self.lines])
                    self.step_finished.emit("transcribe", len(self.lines))

                elif stg == "translate":
                    if not self.lines:
                        raise RuntimeError("Çevrilecek satır bulunamadı.")
                    self.lines = translate_lines_tr_to_en(
                        lines=self.lines,
                        progress_cb=self.step_progress.emit,
                    )
                    self.lines_ready.emit([dict(x) for x in self.lines])
                    self.step_finished.emit("translate", len(self.lines))

                elif stg == "tts_mix":
                    if not self.lines:
                        raise RuntimeError("Seslendirilecek satır bulunamadı.")
                    synthesize_and_mix_lines(
                        lines=self.lines,
                        out_dir=self.out_dir,
                        default_ref_wav=self.default_ref_wav,
                        progress_cb=self.step_progress.emit,
                    )
                    self.lines_ready.emit([dict(x) for x in self.lines])
                    self.step_finished.emit("tts_mix", str(dub_wav.resolve()))

                elif stg == "video":
                    if not self.video_path or not Path(self.video_path).exists():
                        raise FileNotFoundError("Kaynak video bulunamadı.")
                    if not dub_wav.exists():
                        raise FileNotFoundError("Önce dub_full.wav oluşturulmalı.")
                    out_mp4 = (
                        Path(self.target_mp4_path)
                        if self.target_mp4_path
                        else (self.out_dir / "dubbed_video.mp4")
                    )
                    saved_mp4 = mux_dubbed_video(
                        video_path=Path(self.video_path),
                        dub_wav=dub_wav,
                        out_mp4=out_mp4,
                        progress_cb=self.step_progress.emit,
                    )
                    self.step_finished.emit("video", str(saved_mp4.resolve()))

        except Exception as exc:
            tb = traceback.format_exc()
            print(tb)
            last_lines = "\n".join(tb.strip().splitlines()[-4:])
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{last_lines}")


class DubStudioWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        STUDIO_ROOT.mkdir(parents=True, exist_ok=True)
        PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)

        self.project_name: str = "Varsayilan_Proje"
        self.project_dir: Path = (PROJECTS_ROOT / "varsayilan_proje").resolve()
        self.project_file: Path = self.project_dir / "project.json"
        self.out_dir: Path = self.project_dir
        self.last_save_dir: Path = self.project_dir
        self.ref_cache_dir: Path = self.project_dir / "work" / "ref_clips"

        self.lines: list[dict[str, Any]] = []
        self.ref_entries: list[dict[str, str]] = []

        self.worker: StepPipelineWorker | None = None
        self.start_ts: float | None = None
        self.step_state: int = 0
        self.active_stages: list[str] = []
        self.completed_stages_count: int = 0

        self._apply_dark_theme()
        self._build_menu_bar()
        self._build_ui()

        self._init_project_dirs()
        self._load_or_init_last_project()
        self._refresh_step_buttons()
        self._update_window_title()

    def _init_project_dirs(self) -> None:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        (self.project_dir / "work").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "lines").mkdir(parents=True, exist_ok=True)
        self.ref_cache_dir = self.project_dir / "work" / "ref_clips"
        self.ref_cache_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = self.project_dir
        self.project_file = self.project_dir / "project.json"

    def _update_window_title(self) -> None:
        self.setWindowTitle(f"Dub Studio Pro — {self.project_name} ({self.project_dir})")

    def _load_recent_projects(self) -> list[str]:
        if not RECENT_PROJECTS_FILE.exists():
            return []
        try:
            data = json.loads(RECENT_PROJECTS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data if str(x).strip()]
        except Exception:
            pass
        return []

    def _record_recent_project(self, proj_json_path: Path) -> None:
        p_str = str(proj_json_path.resolve())
        items = [x for x in self._load_recent_projects() if x != p_str]
        items.insert(0, p_str)
        items = items[:10]
        try:
            RECENT_PROJECTS_FILE.write_text(
                json.dumps(items, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        if not hasattr(self, "recent_menu"):
            return
        self.recent_menu.clear()
        items = self._load_recent_projects()
        if not items:
            empty_act = QAction("(Son proje yok)", self)
            empty_act.setEnabled(False)
            self.recent_menu.addAction(empty_act)
            return

        for p_str in items:
            p = Path(p_str)
            label = f"{p.parent.name}  —  {p_str}"
            act = QAction(label, self)
            act.triggered.connect(lambda _=False, target=p_str: self._open_project_file(Path(target)))
            self.recent_menu.addAction(act)

    def _build_menu_bar(self) -> None:
        menubar = self.menuBar()
        file_menu: QMenu = menubar.addMenu("Dosya")

        act_new = QAction("Yeni Proje...", self)
        act_new.setShortcut(QKeySequence.StandardKey.New)
        act_new.triggered.connect(self._new_project)

        act_open = QAction("Proje Aç...", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self._open_project_dialog)

        self.recent_menu = QMenu("Son Projeler", self)

        act_save = QAction("Projeyi Kaydet", self)
        act_save.setShortcut(QKeySequence.StandardKey.Save)
        act_save.triggered.connect(lambda: self._save_project(silent=False))

        act_save_as = QAction("Projeyi Farklı Kaydet...", self)
        act_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        act_save_as.triggered.connect(self._save_project_as)

        act_exit = QAction("Çıkış", self)
        act_exit.setShortcut(QKeySequence.StandardKey.Quit)
        act_exit.triggered.connect(self.close)

        file_menu.addAction(act_new)
        file_menu.addAction(act_open)
        file_menu.addMenu(self.recent_menu)
        file_menu.addSeparator()
        file_menu.addAction(act_save)
        file_menu.addAction(act_save_as)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        self._rebuild_recent_menu()

    def _is_worker_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _new_project(self) -> None:
        if self._is_worker_running():
            QMessageBox.warning(
                self,
                "İşlem Sürüyor",
                "Şu anda çalışan bir işlem var. Yeni proje açmadan önce işlemin bitmesini bekleyin.",
            )
            return

        if self.lines or self.ref_entries or self.video_edit.text().strip():
            self._save_project(silent=True)

        dlg = NewProjectDialog(PROJECTS_ROOT, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        proj_name, proj_dir = dlg.get_project_info()
        self.project_name = proj_name
        self.project_dir = proj_dir
        self.last_save_dir = proj_dir
        self._init_project_dirs()

        self.video_edit.clear()
        self.lines = []
        self.ref_entries = []
        self.step_state = 0
        self.table.setRowCount(0)
        self.total_bar.setValue(0)
        self.total_pct_lbl.setText("Genel: %0")
        self.step_bar.setValue(0)
        self.step_pct_lbl.setText("Adım: %0")
        self.elapsed_lbl.setText("Süre: 0.0s")
        self.status_lbl.setText("Yeni proje oluşturuldu.")
        self.log_box.clear()

        self._sync_ref_list_widget()
        self._refresh_step_buttons(busy=False)
        self._update_window_title()
        self._save_project(silent=True)
        self._log(f"Yeni proje oluşturuldu: '{self.project_name}' ({self.project_dir})")

    def _open_project_dialog(self) -> None:
        if self._is_worker_running():
            QMessageBox.warning(
                self,
                "İşlem Sürüyor",
                "Şu anda çalışan bir işlem var. Proje açmadan önce işlemin bitmesini bekleyin.",
            )
            return

        start_dir = str(self.project_dir) if self.project_dir.exists() else str(PROJECTS_ROOT)
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Proje Dosyası Aç (project.json)",
            start_dir,
            "Dub Studio Projesi (*.json);;Tüm Dosyalar (*)",
        )
        if f:
            self._open_project_file(Path(f))

    def _open_project_file(self, proj_json: Path) -> None:
        if self._is_worker_running():
            QMessageBox.warning(
                self,
                "İşlem Sürüyor",
                "Şu anda çalışan bir işlem var. Proje açmadan önce işlemin bitmesini bekleyin.",
            )
            return

        resolved = proj_json.resolve()
        if not resolved.exists():
            QMessageBox.warning(self, "Proje Bulunamadı", f"Dosya bulunamadı:\n{resolved}")
            return

        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            QMessageBox.critical(self, "Okuma Hatası", f"Proje dosyası okunamadı:\n{exc}")
            return

        if not isinstance(data, dict):
            QMessageBox.warning(self, "Geçersiz Proje", "Proje dosyası beklenen formatta değil.")
            return

        self.project_file = resolved
        self.project_dir = resolved.parent
        self.project_name = str(data.get("project_name") or self.project_dir.name)
        self._init_project_dirs()

        last_mp4 = str(data.get("last_video_export") or "")
        self.last_save_dir = Path(last_mp4).parent if last_mp4 else self.project_dir

        self.video_edit.setText(str(data.get("video_path") or ""))
        self.step_state = int(data.get("step_state") or 0)

        raw_refs = data.get("ref_entries")
        self.ref_entries = [dict(r) for r in raw_refs if isinstance(r, dict)] if isinstance(raw_refs, list) else []

        raw_lines = data.get("lines")
        loaded_lines = [dict(x) for x in raw_lines if isinstance(x, dict)] if isinstance(raw_lines, list) else []

        self.log_box.clear()
        self._sync_ref_list_widget()
        self._populate_table(loaded_lines)
        self._refresh_step_buttons(busy=False)
        self._update_window_title()
        self._record_recent_project(self.project_file)

        self.status_lbl.setText(f"Proje yüklendi: {self.project_name}")
        self._log(f"Proje açıldı: '{self.project_name}' ({len(self.lines)} satır, {len(self.ref_entries)} referans)")

    def _save_project(self, silent: bool = True, custom_file: Path | None = None) -> None:
        self._sync_table_to_lines()
        target_file = (custom_file or self.project_file).resolve()
        target_file.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": 1,
            "project_name": self.project_name,
            "project_dir": str(self.project_dir),
            "video_path": self.video_edit.text().strip(),
            "step_state": int(self.step_state),
            "last_video_export": str(self.last_save_dir),
            "ref_entries": self.ref_entries,
            "lines": self.lines,
        }

        try:
            target_file.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.project_file = target_file
            self.project_dir = target_file.parent
            self._update_window_title()
            self._record_recent_project(self.project_file)
            if not silent:
                self._log(f"Proje kaydedildi: {self.project_file}")
                QMessageBox.information(self, "Kaydedildi", f"Proje kaydedildi:\n{self.project_file}")
        except Exception as exc:
            if not silent:
                QMessageBox.critical(self, "Kayıt Hatası", f"Proje kaydedilemedi:\n{exc}")

    def _save_project_as(self) -> None:
        default_path = str(self.project_dir / "project.json")
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Projeyi Farklı Kaydet",
            default_path,
            "Dub Studio Projesi (*.json);;Tüm Dosyalar (*)",
        )
        if not chosen:
            return
        p = Path(chosen)
        if p.suffix.lower() != ".json":
            p = p.with_suffix(".json")
        self.project_name = p.parent.name if p.stem == "project" else p.stem
        self._save_project(silent=False, custom_file=p)

    def _load_or_init_last_project(self) -> None:
        recents = self._load_recent_projects()
        for p_str in recents:
            p = Path(p_str)
            if p.exists():
                self._open_project_file(p)
                return
        self._save_project(silent=True)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #0F1216; color: #E6EDF3; font-size: 13px; }
            QMenuBar {
                background-color: #161B22; color: #E6EDF3;
                border-bottom: 1px solid #262E3A; padding: 3px 6px;
            }
            QMenuBar::item { padding: 5px 10px; border-radius: 4px; }
            QMenuBar::item:selected { background-color: #21262D; }
            QMenu {
                background-color: #161B22; color: #E6EDF3;
                border: 1px solid #30363D; border-radius: 6px; padding: 4px;
            }
            QMenu::item { padding: 6px 18px; border-radius: 4px; }
            QMenu::item:selected { background-color: #1F6FEB; color: #FFFFFF; }
            QMenu::item:disabled { color: #6E7681; }
            QFrame#card {
                background-color: #161B22; border: 1px solid #262E3A; border-radius: 8px;
            }
            QLineEdit, QComboBox, QDoubleSpinBox, QListWidget, QPlainTextEdit {
                background-color: #0D1117; color: #E6EDF3;
                border: 1px solid #30363D; border-radius: 6px; padding: 5px 8px;
            }
            QPushButton {
                background-color: #21262D; color: #F0F6FC;
                border: 1px solid #363E47; border-radius: 6px; padding: 7px 12px; font-weight: 600;
            }
            QPushButton:hover { background-color: #2C333D; border-color: #484F58; }
            QPushButton:disabled { background-color: #161B22; color: #6E7681; border-color: #21262D; }
            QPushButton#stepBtn { background-color: #1F6FEB; border-color: #388BFD; color: #FFFFFF; padding: 8px 16px; }
            QPushButton#stepBtn:hover { background-color: #2B7BF5; }
            QPushButton#videoBtn { background-color: #238636; border-color: #2EA043; color: #FFFFFF; padding: 8px 16px; }
            QPushButton#videoBtn:hover { background-color: #2EA043; }
            QPushButton#miniApplyBtn { padding: 5px 10px; font-size: 12px; background-color: #1C2430; border-color: #388BFD; }
            QPushButton#miniApplyBtn:hover { background-color: #253040; }
            QTableWidget {
                background-color: #131820; alternate-background-color: #171D26;
                gridline-color: #262E3A; border: 1px solid #262E3A; border-radius: 8px;
            }
            QHeaderView::section {
                background-color: #1C222B; color: #C9D1D9;
                padding: 7px; border: none; border-bottom: 1px solid #30363D; font-weight: 600;
            }
            QProgressBar {
                background-color: #0D1117; border: 1px solid #30363D;
                border-radius: 6px; text-align: center; height: 20px; font-weight: 700;
            }
            QProgressBar::chunk { background-color: #2F81F7; border-radius: 5px; }
            QProgressBar#stepBar::chunk { background-color: #2EA043; border-radius: 5px; }
            """
        )

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(14, 14, 14, 14)

        top_card = QFrame()
        top_card.setObjectName("card")
        top_layout = QHBoxLayout(top_card)
        top_layout.setContentsMargins(12, 10, 12, 10)
        top_layout.setSpacing(14)

        vid_box = QVBoxLayout()
        vid_box.addWidget(QLabel("<b>1. Ana Kaynak Video</b>"))
        vid_row = QHBoxLayout()
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("Dublaj yapılacak ana videoyu seçin (.mp4, .mkv, .webm)...")
        btn_pick_vid = QPushButton("Video Seç")
        btn_pick_vid.clicked.connect(self._pick_video)
        btn_open_player = QPushButton("🎬 Videoyu Oynat / Referans Kes")
        btn_open_player.clicked.connect(self._open_video_trimmer_dialog)
        vid_row.addWidget(self.video_edit, 1)
        vid_row.addWidget(btn_pick_vid)
        vid_row.addWidget(btn_open_player)
        vid_box.addLayout(vid_row)

        self.step_badge = QLabel("Aşama 1/4: Ana videoyu seçip 'Başla: Deşifre Et' ile başlatın.")
        self.step_badge.setStyleSheet("color: #8B949E; padding-top: 4px;")
        vid_box.addWidget(self.step_badge)
        vid_box.addStretch()
        top_layout.addLayout(vid_box, 3)

        ref_box = QVBoxLayout()
        ref_hdr = QHBoxLayout()
        ref_hdr.addWidget(QLabel("<b>2. Karakter Referans Videoları / Sesleri</b>"))
        btn_add_ref_vid = QPushButton("+ Referans Video Ekle")
        btn_add_ref_vid.clicked.connect(self._add_reference_videos)
        btn_add_ref_wav = QPushButton("+ WAV Ekle")
        btn_add_ref_wav.clicked.connect(self._add_reference_wavs)
        btn_rm_ref = QPushButton("Sil")
        btn_rm_ref.clicked.connect(self._remove_selected_reference)
        ref_hdr.addStretch()
        ref_hdr.addWidget(btn_add_ref_vid)
        ref_hdr.addWidget(btn_add_ref_wav)
        ref_hdr.addWidget(btn_rm_ref)
        ref_box.addLayout(ref_hdr)

        self.ref_list = QListWidget()
        self.ref_list.setMaximumHeight(96)
        self._sync_ref_list_widget()
        ref_box.addWidget(self.ref_list)
        top_layout.addLayout(ref_box, 3)

        main_layout.addWidget(top_card)

        ctrl_card = QFrame()
        ctrl_card.setObjectName("card")
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(12, 10, 12, 10)
        ctrl_layout.setSpacing(10)

        self.btn_step_action = QPushButton("Başla: Deşifre Et")
        self.btn_step_action.setObjectName("stepBtn")
        self.btn_step_action.clicked.connect(self._on_step_button_clicked)

        self.btn_make_video = QPushButton("Videoyu Oluştur")
        self.btn_make_video.setObjectName("videoBtn")
        self.btn_make_video.clicked.connect(self._on_make_video_clicked)

        self.batch_ref_combo = QComboBox()
        self.batch_ref_combo.setMinimumWidth(180)
        self.btn_apply_batch_ref = QPushButton("Seçili Satırlara Ata")
        self.btn_apply_batch_ref.clicked.connect(self._apply_ref_to_selected_rows)

        ctrl_layout.addWidget(self.btn_step_action)
        ctrl_layout.addWidget(self.btn_make_video)
        ctrl_layout.addSpacing(12)
        ctrl_layout.addWidget(QLabel("Seçili Satır Referansı:"))
        ctrl_layout.addWidget(self.batch_ref_combo)
        ctrl_layout.addWidget(self.btn_apply_batch_ref)
        ctrl_layout.addStretch()
        main_layout.addWidget(ctrl_card)

        prog_card = QFrame()
        prog_card.setObjectName("card")
        prog_layout = QVBoxLayout(prog_card)
        prog_layout.setContentsMargins(12, 10, 12, 10)
        prog_layout.setSpacing(6)

        bars_row = QHBoxLayout()
        self.total_pct_lbl = QLabel("Genel: %0")
        self.total_pct_lbl.setStyleSheet("font-weight: 700; color: #58A6FF; min-width: 105px;")
        self.total_bar = QProgressBar()
        self.total_bar.setRange(0, 100)
        self.total_bar.setValue(0)
        self.total_bar.setFormat("Genel %p%")

        self.step_pct_lbl = QLabel("Adım: %0")
        self.step_pct_lbl.setStyleSheet("font-weight: 700; color: #3FB950; min-width: 95px;")
        self.step_bar = QProgressBar()
        self.step_bar.setObjectName("stepBar")
        self.step_bar.setRange(0, 100)
        self.step_bar.setValue(0)
        self.step_bar.setFormat("Adım %p%")

        self.elapsed_lbl = QLabel("Süre: 0.0s")
        self.elapsed_lbl.setStyleSheet("color: #8B949E; min-width: 85px;")

        bars_row.addWidget(self.total_pct_lbl)
        bars_row.addWidget(self.total_bar, 2)
        bars_row.addWidget(self.step_pct_lbl)
        bars_row.addWidget(self.step_bar, 2)
        bars_row.addWidget(self.elapsed_lbl)
        prog_layout.addLayout(bars_row)

        self.status_lbl = QLabel("Hazır.")
        self.status_lbl.setStyleSheet("font-weight: 600; color: #E6EDF3;")
        prog_layout.addWidget(self.status_lbl)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(72)
        self.log_box.setPlaceholderText("Çalışma süreci ayrıntıları burada görünür...")
        prog_layout.addWidget(self.log_box)

        main_layout.addWidget(prog_card)

        col_bulk_card = QFrame()
        col_bulk_card.setObjectName("card")
        col_bulk_layout = QHBoxLayout(col_bulk_card)
        col_bulk_layout.setContentsMargins(12, 8, 12, 8)
        col_bulk_layout.setSpacing(10)

        col_bulk_layout.addWidget(QLabel("<b>Sütun Ortak Ayarları (Tüm Satırlar):</b>"))

        col_bulk_layout.addWidget(QLabel("Referans:"))
        self.all_ref_combo = QComboBox()
        self.all_ref_combo.setMinimumWidth(165)
        self.btn_apply_all_ref = QPushButton("Tümüne Uygula")
        self.btn_apply_all_ref.setObjectName("miniApplyBtn")
        self.btn_apply_all_ref.clicked.connect(self._apply_all_ref)
        col_bulk_layout.addWidget(self.all_ref_combo)
        col_bulk_layout.addWidget(self.btn_apply_all_ref)

        col_bulk_layout.addSpacing(10)
        col_bulk_layout.addWidget(QLabel("Hız:"))
        self.all_speed_box = QDoubleSpinBox()
        self.all_speed_box.setRange(0.50, 2.00)
        self.all_speed_box.setSingleStep(0.05)
        self.all_speed_box.setValue(1.00)
        self.btn_apply_all_speed = QPushButton("Tümüne Uygula")
        self.btn_apply_all_speed.setObjectName("miniApplyBtn")
        self.btn_apply_all_speed.clicked.connect(self._apply_all_speed)
        col_bulk_layout.addWidget(self.all_speed_box)
        col_bulk_layout.addWidget(self.btn_apply_all_speed)

        col_bulk_layout.addSpacing(10)
        col_bulk_layout.addWidget(QLabel("Duygu:"))
        self.all_emo_combo = QComboBox()
        self.all_emo_combo.addItems(EMOTIONS)
        self.btn_apply_all_emo = QPushButton("Tümüne Uygula")
        self.btn_apply_all_emo.setObjectName("miniApplyBtn")
        self.btn_apply_all_emo.clicked.connect(self._apply_all_emotion)
        col_bulk_layout.addWidget(self.all_emo_combo)
        col_bulk_layout.addWidget(self.btn_apply_all_emo)

        col_bulk_layout.addStretch()
        main_layout.addWidget(col_bulk_card)

        cols = ["#", "Zaman", "Türkçe Metin", "İngilizce Dublaj Metni", "Karakter / Referans", "Hız", "Duygu", "Durum"]
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        main_layout.addWidget(self.table, 1)

        self._refresh_ref_combos_everywhere()

    def _open_video_trimmer_dialog(self) -> None:
        vid_path = self.video_edit.text().strip()
        dlg = ReferenceClipTrimmerDialog(
            video_path=vid_path,
            ref_cache_dir=self.ref_cache_dir,
            existing_count=len(self.ref_entries),
            parent=self,
        )
        dlg.reference_saved.connect(self._on_trimmed_reference_saved)
        dlg.exec()

    def _on_trimmed_reference_saved(self, entry: dict[str, str]) -> None:
        self.ref_entries.append(entry)
        self._sync_ref_list_widget()
        self._save_project(silent=True)
        self._log(f"Yeni referans kesit kaydedildi ve listeye eklendi: {entry['label']}")

    def _log(self, text: str) -> None:
        elapsed = time.perf_counter() - self.start_ts if self.start_ts else 0.0
        self.log_box.appendPlainText(f"[{elapsed:5.1f}s] {text}")
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _default_ref_path(self) -> str:
        if self.ref_entries:
            return self.ref_entries[0]["wav_path"]
        return ""

    def _sync_ref_list_widget(self) -> None:
        self.ref_list.clear()
        for e in self.ref_entries:
            src_name = Path(e["source_path"]).name
            wav_name = Path(e["wav_path"]).name
            item = QListWidgetItem(f"{e['label']}  ←  {src_name}  [{wav_name}]")
            item.setToolTip(f"Kaynak: {e['source_path']}\nÇıkarılan Ses: {e['wav_path']}")
            self.ref_list.addItem(item)
        self._refresh_ref_combos_everywhere()

    def _populate_ref_combo_items(self, combo: QComboBox, selected_val: Any) -> None:
        combo.clear()
        combo.addItem("Varsayılan (İlk Referans)", "")
        for e in self.ref_entries:
            combo.addItem(e["label"], e["wav_path"])
        if selected_val and not any(e["wav_path"] == selected_val for e in self.ref_entries):
            p = Path(str(selected_val))
            combo.addItem(p.stem.replace("_ref", ""), str(selected_val))
        idx = combo.findData(selected_val)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _refresh_ref_combos_everywhere(self) -> None:
        if hasattr(self, "batch_ref_combo"):
            self._populate_ref_combo_items(self.batch_ref_combo, self.batch_ref_combo.currentData())
        if hasattr(self, "all_ref_combo"):
            self._populate_ref_combo_items(self.all_ref_combo, self.all_ref_combo.currentData())
        self._refresh_table_ref_combos()

    def _add_reference_videos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Karakter Referans Videoları Seç",
            str(self.project_dir),
            "Video Dosyaları (*.mp4 *.mkv *.mov *.webm *.avi *.m4v);;Tüm Dosyalar (*)",
        )
        if not files:
            return

        added_count = 0
        for f in files:
            src_p = Path(f).resolve()
            try:
                wav_p = extract_reference_audio_from_media(src_p, self.ref_cache_dir)
                wp_str = str(wav_p.resolve())
                label = src_p.stem
                existing = next((x for x in self.ref_entries if x["wav_path"] == wp_str), None)
                if existing:
                    existing["source_path"] = str(src_p)
                    existing["label"] = label
                else:
                    self.ref_entries.append(
                        {
                            "label": label,
                            "wav_path": wp_str,
                            "source_path": str(src_p),
                        }
                    )
                added_count += 1
                self._log(f"Referans videodan ses çıkarıldı: {src_p.name} → {wav_p.name}")
            except Exception as exc:
                self._log(f"HATA ({src_p.name}): {exc}")
                QMessageBox.warning(self, "Referans Ses Hatası", f"{src_p.name} dosyasından ses çıkarılamadı:\n{exc}")

        if added_count > 0:
            self._sync_ref_list_widget()
            self._save_project(silent=True)

    def _add_reference_wavs(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Hazır Referans WAV Dosyaları Seç",
            str(self.out_dir),
            "WAV Ses Dosyaları (*.wav);;Tüm Dosyalar (*)",
        )
        if not files:
            return

        added_count = 0
        for f in files:
            p = Path(f).resolve()
            wp_str = str(p)
            if not any(x["wav_path"] == wp_str for x in self.ref_entries):
                self.ref_entries.append(
                    {
                        "label": p.stem,
                        "wav_path": wp_str,
                        "source_path": wp_str,
                    }
                )
                added_count += 1
                self._log(f"Referans WAV eklendi: {p.name}")

        if added_count > 0:
            self._sync_ref_list_widget()
            self._save_project(silent=True)

    def _remove_selected_reference(self) -> None:
        row = self.ref_list.currentRow()
        if 0 <= row < len(self.ref_entries):
            removed = self.ref_entries.pop(row)
            self._sync_ref_list_widget()
            self._save_project(silent=True)
            self._log(f"Referans kaldırıldı: {removed['label']}")

    def _build_ref_combo(self, selected_wav_path: str) -> QComboBox:
        combo = QComboBox()
        self._populate_ref_combo_items(combo, selected_wav_path)
        return combo

    def _refresh_table_ref_combos(self) -> None:
        if not hasattr(self, "table"):
            return
        for r in range(min(len(self.lines), self.table.rowCount())):
            cur_val = str(self.lines[r].get("ref_wav", ""))
            new_combo = self._build_ref_combo(cur_val)
            self.table.setCellWidget(r, 4, new_combo)

    def _apply_ref_to_selected_rows(self) -> None:
        selected_rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if not selected_rows:
            QMessageBox.information(self, "Satır Seçilmedi", "Önce tablodan bir veya birden fazla satır seçmelisin.")
            return
        target_wav = str(self.batch_ref_combo.currentData() or "")
        target_label = self.batch_ref_combo.currentText()
        for r in selected_rows:
            if r < len(self.lines):
                self.lines[r]["ref_wav"] = target_wav
            w = self.table.cellWidget(r, 4)
            if isinstance(w, QComboBox):
                idx = w.findData(target_wav)
                if idx >= 0:
                    w.setCurrentIndex(idx)
        self._save_project(silent=True)
        self._log(f"{len(selected_rows)} satıra referans atandı: {target_label}")

    def _apply_all_ref(self) -> None:
        row_cnt = self.table.rowCount()
        if row_cnt == 0:
            return
        target_wav = str(self.all_ref_combo.currentData() or "")
        target_label = self.all_ref_combo.currentText()
        for r in range(row_cnt):
            if r < len(self.lines):
                self.lines[r]["ref_wav"] = target_wav
            w = self.table.cellWidget(r, 4)
            if isinstance(w, QComboBox):
                idx = w.findData(target_wav)
                if idx >= 0:
                    w.setCurrentIndex(idx)
        self._save_project(silent=True)
        self._log(f"Tüm satırlara ({row_cnt}) referans uygulandı: {target_label}")

    def _apply_all_speed(self) -> None:
        row_cnt = self.table.rowCount()
        if row_cnt == 0:
            return
        val = float(self.all_speed_box.value())
        for r in range(row_cnt):
            if r < len(self.lines):
                self.lines[r]["speed"] = val
            w = self.table.cellWidget(r, 5)
            if isinstance(w, QDoubleSpinBox):
                w.setValue(val)
        self._save_project(silent=True)
        self._log(f"Tüm satırlara ({row_cnt}) hız uygulandı: {val:.2f}x")

    def _apply_all_emotion(self) -> None:
        row_cnt = self.table.rowCount()
        if row_cnt == 0:
            return
        emo = self.all_emo_combo.currentText()
        for r in range(row_cnt):
            if r < len(self.lines):
                self.lines[r]["emotion"] = emo
            w = self.table.cellWidget(r, 6)
            if isinstance(w, QComboBox):
                w.setCurrentText(emo)
        self._save_project(silent=True)
        self._log(f"Tüm satırlara ({row_cnt}) duygu uygulandı: {emo}")

    def _pick_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Ana Video Seç",
            str(self.project_dir),
            "Video Dosyaları (*.mp4 *.mkv *.mov *.webm *.avi);;Tüm Dosyalar (*)",
        )
        if path:
            self.video_edit.setText(path)
            self.step_state = 0
            self._refresh_step_buttons()
            self._save_project(silent=True)
            self._log(f"Ana video seçildi: {Path(path).name}")

    def _set_bulk_controls_enabled(self, enabled: bool) -> None:
        for btn in (
            self.btn_apply_batch_ref,
            self.btn_apply_all_ref,
            self.btn_apply_all_speed,
            self.btn_apply_all_emo,
        ):
            btn.setEnabled(enabled)

    def _refresh_step_buttons(self, busy: bool = False) -> None:
        if busy:
            self.btn_step_action.setEnabled(False)
            self.btn_make_video.setEnabled(False)
            self._set_bulk_controls_enabled(False)
            return

        self._set_bulk_controls_enabled(True)

        if self.step_state == 0:
            self.btn_step_action.setText("Başla: Deşifre Et")
            self.btn_step_action.setEnabled(True)
            self.btn_make_video.setVisible(False)
            self.step_badge.setText("Aşama 1/4: Ana videoyu seçip 'Başla: Deşifre Et' ile başlatın.")
        elif self.step_state == 1:
            self.btn_step_action.setText("İlerle → Çeviri Yap")
            self.btn_step_action.setEnabled(True)
            self.btn_make_video.setVisible(False)
            self.step_badge.setText("Aşama 1 Tamamlandı • Aşama 2/4: Türkçe metinleri İngilizceye çevirmek için ilerleyin.")
        elif self.step_state == 2:
            self.btn_step_action.setText("İlerle → Seslendir & Birleştir")
            self.btn_step_action.setEnabled(True)
            self.btn_make_video.setVisible(False)
            self.step_badge.setText("Aşama 2 Tamamlandı • Satırların metin, karakter referansı, hız ve duygu ayarlarını yapıp ilerleyin.")
        elif self.step_state == 3:
            self.btn_step_action.setText("Seslendirmeyi Yeniden Yap")
            self.btn_step_action.setEnabled(True)
            self.btn_make_video.setVisible(True)
            self.btn_make_video.setEnabled(True)
            self.step_badge.setText("Aşama 3 Tamamlandı (dub_full.wav hazır) • 'Videoyu Oluştur' ile son videoyu alın.")
        else:
            self.btn_step_action.setText("Seslendirmeyi Yeniden Yap")
            self.btn_step_action.setEnabled(True)
            self.btn_make_video.setVisible(True)
            self.btn_make_video.setEnabled(True)
            self.step_badge.setText("Tüm Adımlar Tamamlandı • İsterseniz ayar değiştirip yeniden üretebilirsiniz.")

    def _populate_table(self, lines: list[dict[str, Any]]) -> None:
        self.lines = [dict(x) for x in lines]
        self.table.setRowCount(len(self.lines))

        for r, item in enumerate(self.lines):
            self.table.setRowHeight(r, 42)

            idx_item = QTableWidgetItem(str(item.get("index", r + 1)))
            idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, idx_item)

            t_str = f"{float(item.get('start', 0.0)):.1f}s - {float(item.get('end', 0.0)):.1f}s"
            t_item = QTableWidgetItem(t_str)
            t_item.setFlags(t_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 1, t_item)

            self.table.setItem(r, 2, QTableWidgetItem(str(item.get("tr_text", ""))))
            self.table.setItem(r, 3, QTableWidgetItem(str(item.get("en_text", ""))))

            ref_combo = self._build_ref_combo(str(item.get("ref_wav", "")))
            self.table.setCellWidget(r, 4, ref_combo)

            speed_box = QDoubleSpinBox()
            speed_box.setRange(0.50, 2.00)
            speed_box.setSingleStep(0.05)
            speed_box.setValue(float(item.get("speed", 1.0)))
            self.table.setCellWidget(r, 5, speed_box)

            emo_combo = QComboBox()
            emo_combo.addItems(EMOTIONS)
            cur_emo = str(item.get("emotion", "Doğal"))
            if cur_emo in EMOTIONS:
                emo_combo.setCurrentText(cur_emo)
            self.table.setCellWidget(r, 6, emo_combo)

            st_item = QTableWidgetItem(str(item.get("status", "Hazır")))
            st_item.setFlags(st_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 7, st_item)

    def _sync_table_to_lines(self) -> list[dict[str, Any]]:
        for r in range(min(len(self.lines), self.table.rowCount())):
            tr_it = self.table.item(r, 2)
            en_it = self.table.item(r, 3)
            ref_w = self.table.cellWidget(r, 4)
            spd_w = self.table.cellWidget(r, 5)
            emo_w = self.table.cellWidget(r, 6)

            if tr_it:
                self.lines[r]["tr_text"] = tr_it.text().strip()
            if en_it:
                self.lines[r]["en_text"] = en_it.text().strip()
            if isinstance(ref_w, QComboBox):
                self.lines[r]["ref_wav"] = str(ref_w.currentData() or "")
            if isinstance(spd_w, QDoubleSpinBox):
                self.lines[r]["speed"] = float(spd_w.value())
            if isinstance(emo_w, QComboBox):
                self.lines[r]["emotion"] = emo_w.currentText()
        return [dict(x) for x in self.lines]

    def _run_stages(self, stages: list[str], target_mp4_path: str = "") -> None:
        synced = self._sync_table_to_lines()
        self._save_project(silent=True)

        self.active_stages = list(stages)
        self.completed_stages_count = 0
        self.start_ts = time.perf_counter()

        self.total_bar.setValue(0)
        self.total_pct_lbl.setText("Genel: %0")
        self.step_bar.setValue(0)
        self.step_pct_lbl.setText("Adım: %0")
        self._refresh_step_buttons(busy=True)
        self._log(f"Süreç başlatıldı: {' → '.join(stages)}")

        self.worker = StepPipelineWorker(
            stages=stages,
            video_path=self.video_edit.text().strip(),
            lines=synced,
            out_dir=self.out_dir,
            default_ref_wav=self._default_ref_path(),
            target_mp4_path=target_mp4_path,
            parent=self,
        )
        self.worker.step_progress.connect(self._on_step_progress)
        self.worker.lines_ready.connect(self._populate_table)
        self.worker.step_finished.connect(self._on_step_finished)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _on_step_button_clicked(self) -> None:
        if self.step_state == 0:
            self._run_stages(["transcribe"])
        elif self.step_state == 1:
            self._run_stages(["translate"])
        elif self.step_state in (2, 3, 4):
            self._run_stages(["tts_mix"])

    def _on_make_video_clicked(self) -> None:
        src_text = self.video_edit.text().strip()
        suggested_stem = f"{Path(src_text).stem}_dubbed" if src_text else "dubbed_video"
        default_target = str(self.last_save_dir / f"{suggested_stem}.mp4")

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Dublajlı Videoyu Kaydet",
            default_target,
            "MP4 Video (*.mp4);;Tüm Dosyalar (*)",
        )
        if not save_path:
            self._log("Video kaydetme işlemi kullanıcı tarafından iptal edildi.")
            return

        if not save_path.lower().endswith(".mp4"):
            save_path = f"{save_path}.mp4"

        self.last_save_dir = Path(save_path).parent
        self._log(f"Hedef kayıt konumu seçildi: {save_path}")
        self._run_stages(["video"], target_mp4_path=save_path)

    def _on_step_progress(self, step_pct: int, stage: str, msg: str, line_idx: int) -> None:
        step_pct = max(0, min(100, int(step_pct)))
        elapsed = time.perf_counter() - self.start_ts if self.start_ts else 0.0
        self.elapsed_lbl.setText(f"Süre: {elapsed:.1f}s")

        self.step_bar.setValue(step_pct)
        self.step_pct_lbl.setText(f"Adım: %{step_pct}")

        n_stages = max(1, len(self.active_stages))
        overall_pct = int(((self.completed_stages_count + (step_pct / 100.0)) / n_stages) * 100)
        overall_pct = max(0, min(100, overall_pct))
        self.total_bar.setValue(overall_pct)
        self.total_pct_lbl.setText(f"Genel: %{overall_pct}")

        self.status_lbl.setText(f"[{stage}] {msg}")
        self._log(msg)

        if 0 <= line_idx < self.table.rowCount():
            st_item = self.table.item(line_idx, 7)
            if st_item:
                st_item.setText(f"%{step_pct} • {msg}")

    def _on_step_finished(self, stage: str, payload: object) -> None:
        self.completed_stages_count += 1
        self.step_bar.setValue(100)
        self.step_pct_lbl.setText("Adım: %100")

        if stage == "transcribe":
            self.step_state = 1
        elif stage == "translate":
            self.step_state = 2
        elif stage == "tts_mix":
            self.step_state = 3
        elif stage == "video":
            self.step_state = 4

        self.total_bar.setValue(100)
        self.total_pct_lbl.setText("Genel: %100")
        self._refresh_step_buttons(busy=False)
        self._save_project(silent=True)

        if stage == "video":
            QMessageBox.information(self, "Tamamlandı", f"Dublajlı video hazır:\n{payload}")

    def _on_worker_failed(self, err: str) -> None:
        self._refresh_step_buttons(busy=False)
        self.status_lbl.setText(f"Hata: {err.splitlines()[0]}")
        self._log(f"HATA: {err}")
        QMessageBox.critical(self, "İşlem Hatası", err)

    def closeEvent(self, event) -> None:
        if not self._is_worker_running():
            self._save_project(silent=True)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = DubStudioWindow()
    win.show()
    sys.exit(app.exec())