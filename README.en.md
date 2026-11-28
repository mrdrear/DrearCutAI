# DrearCut AI by Mr Drear

Local Windows studio for short vertical videos: analyze long recordings, find
the strongest moments, crop them to vertical, add subtitles and export
1080×1920 clips for TikTok, YouTube Shorts and Reels.

All video processing happens on your computer. The app goes online only to
download service components and models, and to fetch a video by link when you
explicitly press “Download and add”. After that, analysis is fully local.

[Русская версия](README.md)

## Screenshots

| Home | Project and clips |
| --- | --- |
| ![Home](docs/screenshots/en/home.png) | ![Project and clips](docs/screenshots/en/project.png) |
| **Clip editor** | **Subtitle editor** |
| ![Clip editor](docs/screenshots/en/clip_editor.png) | ![Subtitle editor](docs/screenshots/en/subtitle_editor.png) |
| **Clip cleanup** | **Export** |
| ![Clip cleanup](docs/screenshots/en/cleanup.png) | ![Export](docs/screenshots/en/export.png) |
| **Content and brand** | **AI models** |
| ![Content and brand](docs/screenshots/en/export_content.png) | ![AI models](docs/screenshots/en/models.png) |
| **Settings** | |
| ![Settings](docs/screenshots/en/settings.png) | |

The interface is available in Russian and English. Choose the language in
Settings → Interface language; it is applied after a restart.

## Features

- Import video files and videos by link from YouTube, VK Video, Rutube, Dzen,
  TikTok, Instagram, X, Vimeo, Twitch, Odnoklassniki and other services.
- Russian and English interface. The language is selected in Settings →
  Interface language and applied after a restart.
- Analysis queue with progress, pause, resume, cancel and recovery after a
  restart.
- Staged analysis of long videos: audio, speech (faster-whisper), visual signals
  (OpenCV), candidate moments and semantic frame review with Qwen3-VL through a
  local `llama-server`.
- Local speaker diarization: pause-bounded turns are clustered into speakers
  (S1, S2, …), and speaker labels can be burned into subtitles and SRT.
- Clip ranking, clear titles, descriptions, selection reasons and tags.
- Manual editing of clip boundaries, title and category.
- Live clip editor: built-in player, timeline with draggable in/out handles,
  precise time fields and I / O shortcuts.
- Quick actions: copy title and hashtags, duplicate or delete a clip.
- Vertical framing: face tracking, salient-object tracking when no faces are
  visible, smooth camera path, `auto`, `center` and `fit_blur` modes.
- Streamer layout: detects a persistent webcam face in a corner and composes
  gameplay on top with the facecam below.
- ASS subtitles with word highlighting and safe zones; style and position
  presets.
- Subtitle editor: edit cue text and timing, import and export SRT/ASS, shift,
  merge and split cues. Custom subtitles are saved with the clip and used for
  video and SRT export.
- Clip cleanup: removes long pauses and filler words during export. Subtitles
  and SRT are remapped to the shortened duration and the source video is never
  modified.
- Background music from a local file with automatic ducking under speech.
- Content overlays: opening hook, closing call to action, brand handle, accent
  colour and logo. A cover image can be saved next to each clip.
- Batch variants: export up to three hook variants per clip for A/B testing.
- Brand kit in Settings: logo, handle, accent colour, logo position and opacity.
- H.264/AAC export, 1080×1920 by default, TikTok / Shorts / Reels / custom
  presets, audio normalization and export history. Optionally saves an SRT and
  a text file with the description and hashtags next to the video.
- Hardware encoding with NVIDIA NVENC, AMD AMF and Intel Quick Sync. If an
  encoder is unavailable, export automatically falls back to x264 and says so.
  AMF and Quick Sync are implemented but remain beta until they are tested on
  those GPUs.
- Clip feedback (like / dislike) gently adjusts future rankings.
- Model and component manager with size checks, free-space checks, checksums,
  resume and removal. The link downloader (`yt-dlp`) is installed from the same
  screen with one click.
- NVIDIA GPU acceleration: Vulkan works out of the box; CUDA 12.4 (GTX 10/16,
  RTX 20/30/40) or CUDA 13.5 (RTX 50) is installed as a separate component and
  also accelerates Whisper. When VRAM is tight, llama.cpp automatically chooses
  how many layers to offload.
- Link downloads with real progress, speed, quality selection (up to 1080p,
  720p, 480p, 360p or best) and cancellation. The downloaded video becomes a
  regular project and goes through the same analysis.

## Quick start from source

```powershell
python -m pip install -r requirements.txt
python main.py
```

On first launch the app opens “AI & Models” and offers to download FFmpeg,
llama.cpp, Qwen3-VL and Whisper. The link downloader (`yt-dlp`, about 24 MB) is
installed from the same place. Models and components live in
`%LOCALAPPDATA%\DrearCutAI` (installed build) or `data\` (source run). The
`DREARCUT_DATA_DIR` environment variable lets you choose another directory.
Downloaded videos are saved to the `downloads` subfolder of that directory.

## Installation

Run `dist\installer\DrearCutAI-Setup-1.4.0.exe`. Installation is per-user and
does not require administrator rights: the app goes to
`%LOCALAPPDATA%\Programs\DrearCut AI`, while models and components go to
`%LOCALAPPDATA%\DrearCutAI`. Downloaded models are kept after uninstalling so
they do not have to be fetched again.

## Windows build

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

Result:

- `dist\DrearCutAI\DrearCutAI.exe` — portable build;
- `dist\installer\DrearCutAI-Setup-1.4.0.exe` — Inno Setup installer
  (requires Inno Setup 6; `winget install JRSoftware.InnoSetup`).

The build uses PyInstaller 6.22, Python 3.12, the icon at
`drearcut\resources\app.ico` and a smoke test of the built EXE.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Covered: models and analysis serialization, subtitles, hardware detection,
FFmpeg integration, audio analysis, nested object recovery, link validation,
`yt-dlp` progress parsing, downloaded file persistence, cleanup remapping,
music and content overlays, object tracking, diarization and the English
interface catalog.

Headless check of the built app:

```powershell
$env:QT_QPA_PLATFORM="offscreen"
$env:DREARCUT_SMOKE_TEST="1"
$env:DREARCUT_SMOKE_OUTPUT="$PWD\smoke.txt"
$p = Start-Process -FilePath .\dist\DrearCutAI\DrearCutAI.exe -Wait -PassThru
Write-Output "exit=$($p.ExitCode)"
Get-Content smoke.txt
```

The smoke test checks every page, FFmpeg, llama.cpp, the link downloader and
installed models, and starts the queue. Developer diagnostic scenarios live in
`scripts\dev`; the end-to-end link import scenario is
`tools_ui_link_e2e.py`.

## Technologies

- Python 3.12, PySide6 6.12;
- faster-whisper 1.2 / CTranslate2 4.9 (CPU, CUDA when libraries are present);
- OpenCV + NumPy for frames, faces and cropping;
- Qwen3-VL GGUF in llama.cpp (CUDA → Vulkan → CPU with automatic fallback);
- FFmpeg 9.1 for decoding, rendering and audio;
- yt-dlp (managed component) for importing videos by link;
- Pillow for Unicode cover titles;
- SQLite (WAL, migrations) for projects, clips, queue and exports.

## Structure

```
drearcut/
  core/       analysis, models, database, export, components
  ui/         window, pages, dialogs, queue, theme
  locales/    English interface catalog
  resources/  logo and icon
installer/    Inno Setup
scripts/      Windows build and installer scripts
scripts/dev/  developer diagnostic scenarios
tests/        unit and integration tests
```

## Limitations

- The first analysis requires downloading models (≈2 GB) and free disk space.
- 16 GB RAM is recommended for comfortable work; with 4 GB VRAM, Qwen3-VL
  partially offloads layers and CPU analysis is slower.
- Whisper CUDA uses cuBLAS/cuDART from the installed CUDA 12.4 component or from
  system libraries; without them, the app automatically falls back to CPU
  without losing functionality. The CUDA package is large and is never
  downloaded silently.
- AMD and Intel GPUs use CPU speech recognition in beta. Hardware AMF / Quick
  Sync export is implemented but cannot be called fully supported until it is
  tested on those GPUs; x264 fallback is automatic.
- Link import works with public videos. Private, deleted, age-restricted or
  region-restricted videos may not be available; YouTube sometimes asks to
  confirm that the request is made by a human. In that case the app explains
  the reason and suggests downloading the file manually and adding it from the
  computer. The app does not sign in to accounts or bypass restrictions.
- The build is not code-signed, so Windows SmartScreen may show a warning on
  first launch.

## Support the project

DrearCut AI is free and open source. If it saves you time, you can support
development:

- **DonationAlerts:** https://www.donationalerts.com/r/mrdrears
- **GitHub:** star the repository, report a bug or suggest an idea.

## License

The source code is released under the MIT License — see [LICENSE](LICENSE).
Third-party components (llama.cpp, Qwen3-VL, Whisper, FFmpeg, yt-dlp and
others) keep their own licenses.

