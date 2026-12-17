from argostranslate import package, translate


def ensure_tr_en_model() -> None:
    """Türkçe -> İngilizce Argos Translate dil paketi yoksa indirip kurar."""
    installed_languages = translate.get_installed_languages()
    tr_lang = next((l for l in installed_languages if l.code == "tr"), None)
    en_lang = next((l for l in installed_languages if l.code == "en"), None)

    if tr_lang is not None and en_lang is not None:
        translation = tr_lang.get_translation(en_lang)
        if translation is not None:
            return

    print("Türkçe -> İngilizce çeviri paketi indiriliyor (ilk seferde bir kez yapılır)...")
    package.update_package_index()
    available_packages = package.get_available_packages()
    pkg = next(
        (p for p in available_packages if p.from_code == "tr" and p.to_code == "en"),
        None,
    )
    if pkg is None:
        raise RuntimeError("Argos Translate üzerinde 'tr -> en' paketi bulunamadı.")

    download_path = pkg.download()
    package.install_from_path(download_path)
    print("Çeviri paketi kuruldu.")


def translate_tr_to_en(text: str) -> str:
    """Türkçe metni çevrimdışı olarak İngilizceye çevirir."""
    clean = (text or "").strip()
    if not clean:
        return ""

    ensure_tr_en_model()
    installed_languages = translate.get_installed_languages()
    tr_lang = next(l for l in installed_languages if l.code == "tr")
    en_lang = next(l for l in installed_languages if l.code == "en")
    translation = tr_lang.get_translation(en_lang)
    return translation.translate(clean).strip()


if __name__ == "__main__":
    from pathlib import Path
    from clip_and_srt import parse_srt

    srt_file = Path(r"D:\dub-studio\output\test_3dk.srt")
    if srt_file.exists():
        items = parse_srt(str(srt_file))
        print(f"İlk 5 satır İngilizceye çevriliyor (toplam {len(items)} satır)...")
        for item in items[:5]:
            en_text = translate_tr_to_en(item.text)
            print(f"[#{item.index}] TR: {item.text}")
            print(f"      EN: {en_text}\n")
    else:
        sample = "Bugün bu videoda gerçekten harika bir şeyi test ediyoruz."
        print("TR:", sample)
        print("EN:", translate_tr_to_en(sample))