# Dub Studio — Yerel Video Dublaj Stüdyosu / Local Video Dubbing Studio

[Türkçe](#türkçe) | [English](#english)

---

## Türkçe

**Dub Studio**, videoların sesini yerel araçlarla deşifre eden, İngilizceye çeviren, referans sesten klonlayarak seslendiren, zaman çizelgesinde birleştiren ve yeni ses kanalıyla video çıktısı üreten **PySide6** tabanlı bir masaüstü uygulamasıdır.

### Öne Çıkan Özellikler
* **Adım Adım İş Akışı:** Deşifre (`faster-whisper`) → Çeviri (`argostranslate`) → Ses Sentezi & Miksaj (`ChatterboxTTS` / `pyttsx3` + `FFmpeg`) → Video Birleştirme (`FFmpeg`)[cite: 1, 4, 5, 6, 7].
* **Dahili Video Oynatıcı & İnce Ayarlı Referans Kesici:** Ana videoyu uygulama içinde oynatabilir, başlangıç/bitiş noktalarını işaretleyip `-1.0s` / `-0.1s` / `-0.05s` / `+0.05s` / `+0.1s` / `+1.0s` adımlarla ince ayar yapabilir, aralığı dinleyebilir ve ayrı referans `.wav` dosyası olarak kaydedebilirsin[cite: 2, 3].
* **Satır Bazlı ve Toplu Kontrol:** Her altyazı satırı için Türkçe/İngilizce metni düzenleyebilir, karakter referansı, hız (`0.50x–2.00x`) ve duygu tonu atayabilirsin.
* **Proje Yönetimi:** Üst menüden (**Dosya**) yeni proje oluşturabilir, kayıtlı `project.json` dosyalarını açabilir, son projeler arasında geçiş yapabilir ve kaldığın yerden devam edebilirsin[cite: 3].

### Gereksinimler
1. **Python 3.10+** (önerilen) ve **FFmpeg** (sistem `PATH` üzerinde kurulu olmalıdır).
2. Python paketleri:
   ```bash
   pip install -r requirements.txt
   ```
3. İsteğe bağlı ses klonlama ve PyTorch bağımlılıkları (sisteminize uygun `torch` / `torchaudio` ve `chatterbox-tts` kurulumu).

### Kullanım
1. Uygulamayı başlatın:
   ```bash
   python main.py
   ```
2. **Dosya → Yeni Proje...** ile proje adı ve klasörü belirleyin[cite: 3].
3. **1. Ana Kaynak Video** alanından videonuzu seçin; dilerseniz **Videoyu Oynat / Referans Kes** ile karakter referans kesitleri oluşturun[cite: 3].
4. Sırasıyla **Başla: Deşifre Et**, **İlerle → Çeviri Yap** ve **İlerle → Seslendir & Birleştir** adımlarını çalıştırın[cite: 3].
5. Seslendirme tamamlandığında **Videoyu Oluştur** butonuyla dublajlı `.mp4` dosyasını kaydedin[cite: 3].

---

## English

**Dub Studio** is a **PySide6** desktop application for local video dubbing that transcribes video speech, translates it into English, synthesizes cloned/fallback speech using reference audio, mixes lines onto a timeline, and muxes the dubbed audio track back into the video.

### Key Features
* **Step-by-Step Pipeline:** Transcription (`faster-whisper`) → Translation (`argostranslate`) → Speech Synthesis & Mixing (`ChatterboxTTS` / `pyttsx3` + `FFmpeg`) → Video Muxing (`FFmpeg`)[cite: 1, 4, 5, 6, 7].
* **Built-in Video Player & Fine-Tuned Reference Trimmer:** Play the source video inside the app, mark start/end points, fine-tune with `-1.0s` / `-0.1s` / `-0.05s` / `+0.05s` / `+0.1s` / `+1.0s` steps, preview the selected range, and save segments as separate reference `.wav` clips[cite: 2, 3].
* **Per-Line & Batch Controls:** Edit source/translated text per line and assign character reference audio, speed (`0.50x–2.00x`), and emotion presets[cite: 3, 7].
* **Project Management:** Create new projects, open existing `project.json` files, switch across recent projects from the top **File** menu, and resume work seamlessly[cite: 3].

### Requirements
1. **Python 3.10+** (recommended) and **FFmpeg** installed and available in system `PATH`.
2. Install base dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Optional voice cloning dependencies (`torch`, `torchaudio`, and `chatterbox-tts` matching your hardware/CUDA setup).

### Usage
1. Run the application:
   ```bash
   python main.py
   ```
2. Use **File → New Project...** to set a project name and directory[cite: 3].
3. Select your source video under **1. Ana Kaynak Video**, and optionally use **Videoyu Oynat / Referans Kes** to extract fine-tuned voice references[cite: 3].
4. Step through transcription, translation, and synthesis/mixing[cite: 3, 4].
5. Once mixing is ready, click **Videoyu Oluştur** to export the dubbed `.mp4` video[cite: 3, 4].

### License
This project is licensed under the MIT License. See the `LICENSE` file for details.