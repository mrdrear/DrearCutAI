# Совместимость локального AI-стека DrearCut AI

**Дата аудита:** 27.11.2026  
**Целевая машина:** Windows 11 x64; Ryzen 3 PRO 3200G (4C/4T, Zen+); 30 GB RAM; NVIDIA GTX 1650 SUPER 4 GB GDDR6 (Turing, sm_75, ~192 GB/s); драйвер с UMD CUDA 13.5; Python 3.12.  
**Режим:** standalone. CUDA Toolkit, Visual Studio, FFmpeg и модели не должны требоваться от пользователя отдельно.  
**Что проверено:** HF API (`tree`, `cardData`, LFS SHA-256), GitHub Releases API (assets, `digest`), PyPI JSON, официальные docs/PR/issues, HTTP Range (код 206) для resume. Крупные файлы не скачивались; runtime-замеры на целевой машине не выполнялись.

Обозначения доказательств: `[API]` — прямой ответ API; `[DOC]` — официальная документация; `[PR]` — merged PR/issue; `[EST]` — инженерная оценка; `[TEST]` — измерение (в этом аудите не проводилось).

---

## 0. Краткий вывод

| Роль | Рекомендация | Статус |
|---|---|---|
| VLM по умолчанию | **Qwen3-VL-2B-Instruct Q4_K_M + mmproj Q8_0**, llama.cpp b12810 CUDA 12.4, ctx 8192 | `VERIFIED` по файлам/лицензиям; runtime — smoke-test |
| VLM «качество» | **Qwen3-VL-4B-Instruct Q4_K_M + mmproj Q8_0**, частичный offload, ctx 4096 | `RISKY`: 4 ГБ VRAM впритык |
| VLM 8B | **Не рекомендуется** для 4 ГБ VRAM | `RISKY`: не помещается, скорость низкая |
| ASR | **faster-whisper 1.2.1 + CTranslate2 4.9.1**, `small` по умолчанию, `medium` для качества | `VERIFIED` по PyPI; GPU DLL — smoke-test |
| FFmpeg | **gyan.dev 9.1 essentials** (GPLv3, libass + libx264) или **BtbN 9.0 LGPL shared** (libass, без libx264) | `VERIFIED` |
| 8B GGUF | Официальный **существует**: `Qwen/Qwen3-VL-8B-Instruct-GGUF` | `VERIFIED`; альтернативы не нужны |

Главный вывод: **2B Q4_K_M + Q8 mmproj** — профиль с наибольшим запасом в 4 ГБ VRAM при ctx 8192; он оставляет место на Windows desktop, но требует smoke-test. 4B даёт заметно лучшее качество, но требует частичного offload и ctx 4096. 8B на этой машине — только офлайн-пакетная обработка, не интерактивный анализ.

**Сверка с текущим кодом.** `components.py` уже пинует `b12810`, `cudart` CUDA 12.4 и gyan 9.1; `config.py` — `qwen3-vl-2b-q4`, `small`, ctx 8192. `ModelManager` хранит VLM в `models\vlm\<id>\`, Whisper — в `models\whisper\<size>\`. Расхождения, учтённые в чек-листе: `model_manager.py` качает через `/resolve/main/`, а не через pinned-ревизию; `llm_engine.py` не передаёт `--alias`, `--image-max-tokens`, `--fit`; `transcription.py` не добавляет каталог с CUDA DLL в `PATH`; автоэвристика `_choose_ngl()` при типичных 3,3–3,6 ГБ свободных выбирает для 2B консервативные 18 слоёв, а для 4B/8B — 0 (полный CPU), вместо рекомендованных 99/28/16.

---

## 1. Qwen3-VL Instruct GGUF

### 1.1 Репозитории и лицензия

| Модель | Репозиторий | Ревизия (HF commit) | Лицензия | Доступ |
|---|---|---|---|---|
| 2B Instruct | `Qwen/Qwen3-VL-2B-Instruct-GGUF` | `52d6c8ffea26cc873ac5ad116f8631268d7eb503` | Apache-2.0 | public, not gated |
| 4B Instruct | `Qwen/Qwen3-VL-4B-Instruct-GGUF` | `1cd86afb9a95c410a6038ab3b40d8b578c892266` | Apache-2.0 | public, not gated |
| 8B Instruct | `Qwen/Qwen3-VL-8B-Instruct-GGUF` | `f982a07559d4a2f6c8744d840bf6fccab30eea96` | Apache-2.0 | public, not gated |

Источники: HF API `https://huggingface.co/api/models/Qwen/Qwen3-VL-2B-Instruct-GGUF` (и аналогично 4B/8B), `tree/main?recursive=true`; в README GGUF-репозиториев frontmatter `license: apache-2.0`, `base_model: Qwen/Qwen3-VL-*-Instruct`. Базовые карточки моделей также Apache-2.0. Репозитории созданы 31.10.2025, последнее изменение — 01.11.2025; с тех пор файлы не менялись.

> **Важно:** официальный 8B GGUF **есть**. Исходное предположение «официального 8B GGUF нет» не подтвердилось. Файлы 8B: Q4_K_M — 5,03 GB, Q8_0 — 8,71 GB, mmproj Q8_0 — 0,75 GB. Конвертация safetensors или сторонние репозитории для 8B не нужны; если понадобится резерв — только `convert_hf_to_gguf.py` из официальных safetensors (не проверялось).

### 1.2 Файлы, размеры и SHA-256

SHA-256 ниже — это LFS OID из HF API (`lfs.oid`), то есть хеш содержимого файла. Его нужно сверять с `sha256sum` после скачивания.

#### Qwen3-VL-2B-Instruct-GGUF

| Файл | Байт | GiB | SHA-256 |
|---|---:|---:|---|
| `Qwen3VL-2B-Instruct-F16.gguf` | 3 447 350 304 | 3.21 | `27b80f2e258f8372c9ee3a9b2293bd747cc08b18ed99709b57288cf457c42595` |
| `Qwen3VL-2B-Instruct-Q4_K_M.gguf` | 1 107 409 952 | 1.03 | `089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae` |
| `Qwen3VL-2B-Instruct-Q8_0.gguf` | 1 834 427 424 | 1.71 | `1e8db19207c8ce0733ddd78c2eff8a9e22c27c82f4443df94c25792ed8fe04f2` |
| `mmproj-Qwen3VL-2B-Instruct-F16.gguf` | 819 394 848 | 0.76 | `c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5` |
| `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` | 445 053 216 | 0.41 | `f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82` |

#### Qwen3-VL-4B-Instruct-GGUF

| Файл | Байт | GiB | SHA-256 |
|---|---:|---:|---|
| `Qwen3VL-4B-Instruct-F16.gguf` | 8 051 286 144 | 7.50 | `4a6fb1ed053e162887bfc372bd7ffaaa9b8e4049ac6e9b9398ae7277162ec761` |
| `Qwen3VL-4B-Instruct-Q4_K_M.gguf` | 2 497 281 664 | 2.33 | `66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a` |
| `Qwen3VL-4B-Instruct-Q8_0.gguf` | 4 280 406 144 | 3.99 | `054721f478bc5fa6beffb7f38eae575d45298f88cbb8d2f83ef675a727863eb1` |
| `mmproj-Qwen3VL-4B-Instruct-F16.gguf` | 836 180 256 | 0.78 | `256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331` |
| `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` | 453 974 304 | 0.42 | `30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d` |

#### Qwen3-VL-8B-Instruct-GGUF

| Файл | Байт | GiB | SHA-256 |
|---|---:|---:|---|
| `Qwen3VL-8B-Instruct-F16.gguf` | 16 388 044 896 | 15.26 | `2715c1a097f1943fb88ad59c7c0e9288a7a50c84d60cf18c6227bd9a40520972` |
| `Qwen3VL-8B-Instruct-Q4_K_M.gguf` | 5 027 784 800 | 4.68 | `67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2` |
| `Qwen3VL-8B-Instruct-Q8_0.gguf` | 8 709 519 456 | 8.11 | `0d264b3941185d00a74f75c4245521dae088ff1efc90ab8d1754e83f5844adb0` |
| `mmproj-Qwen3VL-8B-Instruct-F16.gguf` | 1 159 029 824 | 1.08 | `ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38` |
| `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf` | 752 289 728 | 0.70 | `c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd` |

### 1.3 URL-шаблон

```
https://huggingface.co/<repo>/resolve/<revision>/<file>
```

Пример для дефолтной модели:

```
https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/Qwen3VL-2B-Instruct-Q4_K_M.gguf
https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf
```

`?download=true` опционален. HF отвечает редиректом на подписанный CDN URL; Range поддерживается (проверено: `206`, `Content-Range: bytes 0-0/1107409952`). Подписанный URL живёт ограниченно — при resume запрос нужно повторять на исходный `resolve`-URL, а не на закэшированный CDN-URL.

### 1.4 Что качать

- **Дефолт:** `Qwen3VL-2B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf`.
- **Качество:** `Qwen3VL-4B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf`.
- **8B:** технически доступен, но на 4 ГБ VRAM не рекомендуется (см. §3).
- `mmproj` обязателен и должен соответствовать размеру модели. F16-mmproj даёт максимум точности, Q8_0 — почти то же качество при ~половине размера; для 4 ГБ практичнее Q8_0.
- Q8_0 LLM для 2B (1.71 GiB) — альтернатива Q4, но при ctx 8192+buffers это уже впритык; 4B Q4 выигрывает по качеству сильнее.

---

## 2. llama.cpp для Windows

### 2.1 Релиз b12810

- Релиз: **b12810**, опубликован **2026-11-27 08:11 UTC**, tag commit `ca123ba76311290ec6ab041dd2058fed8d9f03d2`.
- GitHub помечает его `prerelease: true` — это **nightly**, не стабильный релиз. Формальный `latest` `v1.1.0` (2026-11-26) содержит только `nightly-tag.txt` → `b12774`, то есть b12810 новее «стабильной» метки.
- Лицензия llama.cpp: **MIT** (`https://github.com/ggml-org/llama.cpp/blob/master/LICENSE`).
- Для приложения фиксируем именно b12810 и проверяем SHA-256; автообновление nightly не включать.

Источник: `https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12810`, `https://github.com/ggml-org/llama.cpp/releases/tag/b12810`.

### 2.2 Ассеты и контрольные суммы

```
CPU x64
  asset : llama-b12810-bin-win-cpu-x64.zip
  size  : 25 324 700 B
  sha256: 845e25154ae4051659cf7363908a663cf15f99c57f8d5157d0f38f468acf660d
  url   : https://github.com/ggml-org/llama.cpp/releases/download/b12810/llama-b12810-bin-win-cpu-x64.zip

Vulkan x64 (резерв, если CUDA DLL не загружаются)
  asset : llama-b12810-bin-win-vulkan-x64.zip
  size  : 39 301 547 B
  sha256: 134e518ee19a7c9d27b478a0d0817ce4e5f11b4f0d4f721dee8cbde2fc8017ee
  url   : https://github.com/ggml-org/llama.cpp/releases/download/b12810/llama-b12810-bin-win-vulkan-x64.zip

CUDA 12.4 x64
  asset : llama-b12810-bin-win-cuda-12.4-x64.zip
  size  : 370 203 512 B
  sha256: 681f8e58bded61b1a9cba7e4f1c2ee9c3c91edc38c8e6aeb993c45691b97a465
  url   : https://github.com/ggml-org/llama.cpp/releases/download/b12810/llama-b12810-bin-win-cuda-12.4-x64.zip

cudart / cuBLAS для CUDA 12.4 x64
  asset : cudart-llama-bin-win-cuda-12.4-x64.zip
  size  : 391 443 627 B
  sha256: 8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6
  url   : https://github.com/ggml-org/llama.cpp/releases/download/b12810/cudart-llama-bin-win-cuda-12.4-x64.zip

CUDA 13.5 x64 (опционально, не основной выбор)
  asset : llama-b12810-bin-win-cuda-13.5-x64.zip
  size  : 232 652 239 B
  sha256: f7646d459e27ad64282f43b612f86fd1cf87e208e6da90b27d1dac92a17e7a23
  url   : https://github.com/ggml-org/llama.cpp/releases/download/b12810/llama-b12810-bin-win-cuda-13.5-x64.zip

  cudart: cudart-llama-bin-win-cuda-13.5-x64.zip
  size  : 426 314 199 B
  sha256: c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba
  url   : https://github.com/ggml-org/llama.cpp/releases/download/b12810/cudart-llama-bin-win-cuda-13.5-x64.zip
```

Проверено по central directory архивов (Range-запрос, без полной загрузки):

- `cudart-...cuda-12.4...zip` содержит `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`; **cuDNN отсутствует**. После установки CUDA-варианта эти DLL лежат в `components\llama\cuda124`; их же можно переиспользовать для faster-whisper (см. §4.3).
- CUDA-сборка llama.cpp содержит `ggml-cuda.dll`, `llama-server.exe`, `mtmd.dll`; CUDA runtime/ cuBLAS в неё **не входят** — нужен отдельный `cudart`-архив.
- CPU-сборка содержит `llama-server.exe`, `mtmd.dll` и набор `ggml-cpu-*.dll`; это fallback без CUDA.
- Vulkan-сборка (`ggml-vulkan.dll`) не требует CUDA DLL, но на GTX 1650 SUPER обычно медленнее CUDA. В приложении она уже есть как резервный вариант `components\llama\vulkan`.
- В архивах не обнаружены `vcruntime140.dll`/`msvcp140.dll`. Нужен **Microsoft Visual C++ 2015–2022 Redistributable** (или бандл этих DLL); иначе `llama-server.exe` может не стартовать на чистой Windows.

Выбор CUDA 12.4, а не 13.5: драйвер с UMD 13.5 обратно совместим с CUDA 12.x; CUDA 12.4-сборка — более консервативный и проверенный вариант, а её `cublas64_12.dll` подходит для CTranslate2 4.9.1 (собран под CUDA 12). CUDA 13.5-сборка тоже должна работать на Turing (CUDA 13 поддерживает sm_75), но остаётся альтернативой для smoke-test.

### 2.3 Поддержка Qwen3-VL в llama.cpp

Поддержка добавлена merged PR **#16780** «[model] add support for qwen3vl series», merged **2025-10-30**, commit `d261223d24e97f2df50220e4a5b7f0adb69bba81`. PR меняет `src/llama-model.cpp`, `src/llama-arch.cpp`, `tools/mtmd/clip.cpp` (сейчас `tools/mtmd/models/qwen3vl.cpp`), `convert_hf_to_gguf.py`.

В исходниках тега b12810:

- `src/llama-arch.cpp` содержит `LLM_ARCH_QWEN3VL, "qwen3vl"` и `LLM_ARCH_QWEN3VLMOE, "qwen3vlmoe"`.
- `tools/mtmd/models/qwen3vl.cpp` присутствует.
- `tools/mtmd/README.md` описывает `mmproj` как обязательный компонент для vision-моделей.
- `docs/multimodal.md` (b12810) описывает загрузку `-m model.gguf --mmproj mmproj.gguf`, `--no-mmproj-offload`, и OpenAI-совместимый сервер.

Дополнительные исправления, вошедшие до b12810:

- **#25781** (merged 2026-07-21) — `align_corners` для интерполяции vision position embeddings Qwen3-VL.
- **#30736** (merged 2026-10-19) — resize Qwen-VL приведён к transformers (`PAD_NONE`, round-half-even).
- **#32130** (merged 2026-11-12) — проверка 2×2 spatial merge для Qwen-VL projectors; в описании прямо сказано: «Qwen3-VL mmproj files still work».

Ограничение: в `docs/multimodal.md` на b12810 Qwen3-VL **не перечислен** в списке pre-quantized models. Это неполнота списка, а не отсутствие поддержки; подтверждение — PR #16780, исходники тега и #32130. Официальные Qwen GGUF заявляют совместимость с llama.cpp в README.

Известный нюанс точности: issue **#29251** (закрыт 2026-11-07 как stale) сообщал о различиях vision-эмбеддингов mtmd vs HF. После исправления методики автор отозвал вывод о падении accuracy; осталось наблюдение, что flash-attn в mtmd приводит K/V к F16, а non-flash путь точнее (`-fa off`); после выравнивания протокола `-fa on` vs `-fa off` расходятся не более чем на 1 очко из 58. Для приложения это означает: `-fa auto/on` — по умолчанию, `-fa off` — только если важна максимальная точность vision и можно потерять скорость.

### 2.4 Аргументы запуска

Ниже — `cmd.exe`-синтаксис для ручного запуска. В приложении те же параметры передаются списком, без `^`; порт `9931` — только пример, `llm_engine.py` выбирает свободный порт. Текущий код уже передаёт `--model`, `--mmproj`, `--host`, `--port`, `-c`, `--parallel`, `--threads`, `--gpu-layers`, `--jinja`; `--alias`, `--image-max-tokens` и `--fit` — рекомендации аудита (в коде их пока нет), `--no-warmup` уже используется для CPU.

```bat
set DATA=%LOCALAPPDATA%\DrearCutAI
```

**Дефолт: 2B Q4_K_M + Q8 mmproj, полный offload, ctx 8192**

```bat
"%DATA%\components\llama\cuda124\llama-server.exe" ^
  --model "%DATA%\models\vlm\qwen3-vl-2b-q4\Qwen3VL-2B-Instruct-Q4_K_M.gguf" ^
  --mmproj "%DATA%\models\vlm\qwen3-vl-2b-q4\mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" ^
  --host 127.0.0.1 --port 9931 ^
  --alias qwen3-vl-2b-q4 ^
  --gpu-layers 99 -c 8192 --parallel 1 --threads 3 ^
  --image-max-tokens 1024 ^
  --fit on --fit-target 768 ^
  --jinja
```

**Качество: 4B Q4_K_M + Q8 mmproj, частичный offload, ctx 4096**

```bat
"%DATA%\components\llama\cuda124\llama-server.exe" ^
  --model "%DATA%\models\vlm\qwen3-vl-4b-q4\Qwen3VL-4B-Instruct-Q4_K_M.gguf" ^
  --mmproj "%DATA%\models\vlm\qwen3-vl-4b-q4\mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" ^
  --host 127.0.0.1 --port 9931 ^
  --alias qwen3-vl-4b-q4 ^
  --gpu-layers 28 -c 4096 --parallel 1 --threads 3 ^
  --image-max-tokens 768 ^
  --fit on --fit-target 768 ^
  --jinja
```

**8B: только если очень нужно; частичный offload, ctx 2048**

```bat
"%DATA%\components\llama\cuda124\llama-server.exe" ^
  --model "%DATA%\models\vlm\qwen3-vl-8b-q4\Qwen3VL-8B-Instruct-Q4_K_M.gguf" ^
  --mmproj "%DATA%\models\vlm\qwen3-vl-8b-q4\mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf" ^
  --host 127.0.0.1 --port 9931 ^
  --alias qwen3-vl-8b-q4 ^
  --gpu-layers 16 -c 2048 --parallel 1 --threads 3 ^
  --no-mmproj-offload ^
  --image-max-tokens 512 ^
  --fit on --fit-target 512 ^
  --jinja
```

**CPU fallback (без CUDA DLL)**

```bat
"%DATA%\components\llama\cpu\llama-server.exe" ^
  --model "%DATA%\models\vlm\qwen3-vl-2b-q4\Qwen3VL-2B-Instruct-Q4_K_M.gguf" ^
  --mmproj "%DATA%\models\vlm\qwen3-vl-2b-q4\mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" ^
  --gpu-layers 0 --no-mmproj-offload --no-warmup -c 4096 --parallel 1 --threads 3 ^
  --host 127.0.0.1 --port 9931 ^
  --alias qwen3-vl-2b-cpu ^
  --jinja
```

Пояснения:

- `--gpu-layers 99` — все слои на GPU; для 4B/8B число слоёв 36, поэтому 28/16 — это частичный offload. Короткие алиасы: `-ngl`, `-np`, `-t`.
- `--fit on` (по умолчанию) подбирает незаданные параметры под память; `--fit-target` — запас в MiB на устройство (по умолчанию 1024). На 4 ГБ разумно 512–768.
- `--fit` не заменяет ручной `--gpu-layers`: если число слоёв задано явно, auto-fit не обязан его уменьшать. Указанные 28/16 — консервативный старт; при OOM уменьшайте на 2.
- `--parallel 1` обязателен для предсказуемого VRAM: параллельные слоты умножают KV-cache.
- `--image-max-tokens` ограничивает число vision-токенов на изображение (Qwen3-VL: patch 16, merge 2 → 32 px/токен; 768×768 ≈ 576 токенов, 1024×1024 ≈ 1024). Для 4 ГБ ставьте 768–1024.
- `--no-mmproj-offload` переносит vision-энкодер на CPU; медленнее, но освобождает ~0,4–0,8 ГБ VRAM.
- `--alias` должен совпадать с полем `model` в запросе (`qwen3-vl-2b-q4`): `llm_engine.py` отправляет именно id модели.
- `-fa auto` — дефолт; `-fa on` быстрее; `-fa off` — если нужна максимальная точность vision (см. #29251).
- `--list-devices` показывает устройства; для GTX 1650 SUPER выбирайте `CUDA0`, не Vulkan/iGPU. Можно задать `-dev CUDA0` или `CUDA_VISIBLE_DEVICES=0`.
- `--cache-type-k q8_0 --cache-type-v q8_0` уменьшает KV примерно вдвое; используйте только при OOM (возможна небольшая потеря качества).
- При старте смотрите строку `offloaded N/M layers to GPU` и `CUDA error`/`out of memory` в логе.

**Расхождение с текущим кодом.** `llm_engine._choose_ngl()` считает `required = size + 1300 MiB`: если свободно меньше `required`, возвращает 0 (полный CPU), иначе при `< required + 1400` — 18, иначе 99. При типичных 3,3–3,6 ГБ свободных это даёт: 2B → 18/28 (хотя расчёт §3 допускает 28/28), 4B → 0 (quality-профиль 28/36 нужно задавать вручную), 8B → 0. После smoke-test поднимите `models.llama_gpu_layers` для 2B до 99; для 4B/8B partial offload — ручной эксперимент. Fallback CUDA→CPU в `ensure_started()` реализован только для `gpu_ngl > 0`; при 0 попытки CPU нет (см. §6.5).

### 2.5 OpenAI-совместимый API и data URI

Да, image input через `POST /v1/chat/completions` с `data:image/...;base64,...` **поддерживается**. В `tools/server/README.md` тега b12810 явно указано:

> `image_url.url` can be a remote URL, base64 (raw or URI-encoded via `data:image/...;base64`) or path to local file; accepts formats supported by `stb_image` (jpeg, png, tga, bmp, gif, ...).

Пример запроса:

```json
{
  "model": "qwen3-vl-2b-q4",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": {
            "url": "data:image/jpeg;base64,<BASE64>"
          }
        },
        {
          "type": "text",
          "text": "Опиши кадр для монтажа. Верни только JSON: {\"description\":\"...\",\"tags\":[\"...\"]}"
        }
      ]
    }
  ],
  "temperature": 0.1,
  "max_tokens": 512,
  "response_format": {"type": "json_object"},
  "stream": false
}
```

`response_format` также поддерживает schema-constrained JSON:

```json
{"type": "json_schema", "json_schema": {"name": "clip", "strict": true, "schema": {"type": "object", "properties": {"description": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["description", "tags"]}}}
```

Практические нюансы:

1. **Порядок частей:** ставьте `image_url` перед `text`. В issue #29251 авторы обнаружили, что порядок `[text,image]` vs `[image,text]` менял метрику на ~30 пунктов (их harness-баг); официальный Qwen processor ожидает изображение в контенте до текста. Это не «магическое» требование API, но для Qwen3-VL соблюдайте порядок.
2. **Не вставляйте vision-токены вручную** (`<|vision_start|>` и т.п.) — шаблон и mtmd добавляют их сами.
3. **`--mmproj` обязателен.** Без него сервер не примет image part; `-hf` умеет автоматически скачивать mmproj, для офлайн-поставки используйте `-m` + `--mmproj`.
4. **`--jinja` не отключайте** — в b12810 он включён по умолчанию; шаблон Qwen3-VL обрабатывает чередование image/text.
5. **Уменьшайте изображение** до 768–1024 px по длинной стороне. Большие фото дают больше vision-токенов, дольше prefill и выше VRAM; для анализа кадров клипов этого достаточно.
6. **Таймаут клиента** — первый запрос включает загрузку модели/прогрев; ставьте 300 с, дальше 60–120 с. `stream: true` даёт SSE-дельты в `choices[0].delta.content`.
7. **JSON-режим** может вернуть ```json-обёртку; парсер должен снимать fences и валидировать схему, а не доверять тексту.
8. **`model`** — alias из `--alias` (или имя, которое вернул `/v1/models`); поле не влияет на загрузку, но нужно OpenAI-клиенту.
9. **`-np 1`** предпочтительно: при нескольких слотах KV-кэш умножается, а для 4 ГБ это критично.
10. **Один образ на запрос** для анализа кадра; несколько изображений увеличивают prefill и риск OOM.

---

## 3. Практическая рекомендация для 4 ГБ VRAM + 30 ГБ RAM

### 3.1 Память

KV-cache в FP16:

```
KV = 2 (K,V) × layers × kv_heads × head_dim × 2 bytes × ctx
```

| Модель | Слои | KV @2048 | KV @4096 | KV @8192 |
|---|---:|---:|---:|---:|
| 2B | 28 | 224 MiB | 448 MiB | 896 MiB |
| 4B | 36 | 288 MiB | 576 MiB | 1152 MiB |
| 8B | 36 | 288 MiB | 576 MiB | 1152 MiB |

Конфигурация из HF `config.json`: у всех трёх моделей 8 KV-голов и `head_dim=128`; 2B — 28 слоёв, 4B/8B — 36; native context 262 144. В приложении контекст ограничен 8192 (2B) или 4096 (4B).

Свободно на GTX 1650 SUPER после Windows desktop/браузера: ориентировочно **3,3–3,6 ГБ** из 4 ГБ. Плюс compute buffers (~0,4–0,7 ГБ) и vision buffers (~0,2–0,5 ГБ при 768–1024 px). Оценки ниже — с этими допусками, `[EST]`; реальные цифры зависят от драйвера, разрешения и фоновых приложений.

### 3.2 Профили

| Профиль | LLM + mmproj | KV @ctx | Оценка VRAM | ngl / ctx | Ожидаемая скорость | Вердикт |
|---|---|---:|---:|---|---|---|
| **2B Q4 + Q8 mmproj** | 1,03 + 0,41 GiB | 0,88 GiB @8192 | **2,8–3,2 ГБ** | 99 / 8192 | 35–60 tok/s | **DEFAULT** |
| **4B Q4 + Q8 mmproj** | 2,33 + 0,42 GiB | 0,58 GiB @4096 | **3,4–3,8 ГБ** (partial 28/36) | 28 / 4096 | 12–22 tok/s | **QUALITY, tight** |
| 4B Q4, LLM full offload, mmproj на CPU | 2,33 + 0,42 GiB | 0,29 GiB @2048 | 3,2–3,6 ГБ | 99 / 2048, `--no-mmproj-offload` | 15–25 tok/s | RISKY |
| 8B Q4 + Q8 mmproj | 4,68 + 0,70 GiB | 0,29 GiB @2048 | 2,9–3,3 ГБ VRAM + ~3,5 ГБ RAM (mmproj на CPU) | 16 / 2048 | 3–6 tok/s | **NOT RECOMMENDED** |
| 2B Q8 + Q8 mmproj | 1,71 + 0,41 GiB | 0,88 GiB @8192 | 3,6–4,0 ГБ | 99 / 8192 | 25–40 tok/s | Альтернатива только с ctx 4096 |
| CPU 2B Q4 | 1,03 + 0,41 GiB | 0,45 GiB @4096 | ~2,0–2,5 ГБ RAM | 0 / 4096 | 8–12 tok/s | Fallback |
| CPU 4B Q4 | 2,33 + 0,42 GiB | 0,58 GiB @4096 | ~3,5–4,0 ГБ RAM | 0 / 4096 | 4–6 tok/s | Fallback |

Скорости — оценка по bandwidth: GTX 1650 SUPER ~192 ГБ/с, эффективная ~55–65%; CPU — DDR4-2933 dual-channel, 4 ядра. Это не измерения на целевой машине. Для 12 VLM-окон (`max_vlm_windows=12`) 2B даёт примерно 1–2 минуты на анализ, 4B — в 2–3 раза дольше, 8B — в 8–10 раз.

### 3.3 Что выбрать

- **По умолчанию — 2B Q4_K_M + Q8 mmproj.** Причина: 4 ГБ VRAM — это меньше, чем 8B Q4 только весов (4,68 GiB). 2B оставляет запас на Windows, mmproj, KV @8192 и пиковый vision buffer. Для задачи «описать кадр / выделить кандидатов на клип» 2B достаточно; текущий default приложения (`qwen3-vl-2b-q4`) совпадает.
- **Качество — 4B Q4_K_M + Q8 mmproj, но только partial offload.** 4B лучше держит сложные сцены/OCR, однако full offload при ctx 4096 не гарантируется: 2,33 + 0,42 + 0,58 + buffers ≈ 3,9–4,2 ГБ. Начинайте с `-ngl 28 -c 4096`; при OOM — 26, затем 24, `--no-mmproj-offload`, `-c 2048`. Это профиль «quality», а не дефолт.
- **8B — не для этой машины.** 4,68 GiB весов не помещаются в 4 ГБ; даже partial 16/36 даёт 3–6 tok/s и 20–30 с на vision-энкодер. 30 ГБ RAM позволяют запустить 8B на CPU, но это пакетная обработка, не интерактив.
- **2B Q8_0** — если качество Q4 недостаточно, а 4B не влезает: 1,71 GiB весов + 0,41 mmproj + KV. При ctx 8192 это 3,6–4,0 ГБ, то есть уже не гарантируется; берите ctx 4096. По качеству 4B Q4 обычно предпочтительнее 2B Q8.
- **CPU fallback:** `--gpu-layers 0 --no-mmproj-offload --no-warmup -c 4096 --threads 3`. 30 ГБ RAM хватает и для 8B CPU (~6–7 ГБ), но скорость 2–4 tok/s; для 12 окон это десятки минут.

### 3.4 Ограничения и деградация

- Если `nvidia-smi` показывает < 3,2 ГБ свободно — сразу 2B или CPU; 4B full offload не пытаться.
- При OOM: `-ngl` −2, `--no-mmproj-offload`, `-c 2048`, `-ctk q8_0 -ctv q8_0`, закрыть браузер/игры. После трёх неудач — fallback на 2B/CPU, не циклиться.
- Не держать Qwen 4B и Whisper `medium` одновременно на GPU: 3,8 + 1,2 ГБ > 4 ГБ. Сериализуйте этапы (ASR → выгрузка → VLM) или Whisper на CPU.
- 2B + Whisper `small` на GPU может уложиться в 3,5–3,8 ГБ, но без запаса; для стабильности лучше последовательная загрузка.

---

## 4. faster-whisper + CTranslate2 на Windows Python 3.12

### 4.1 Версии и лицензии

| Компонент | Версия | Дата | Лицензия | Python | Артефакт |
|---|---|---|---|---|---|
| faster-whisper | **1.2.1** | 2025-10-31 | MIT | >=3.9 | `faster_whisper-1.2.1-py3-none-any.whl`, 1 118 909 B, SHA-256 `79a66ad50688c0b794dd501dc340a736992a6342f7f95e5811be60b5224a26a7` |
| CTranslate2 | **4.9.1** | 2026-11-22 | MIT | >=3.9 | `ctranslate2-4.9.1-cp312-cp312-win_amd64.whl`, 23 105 665 B, SHA-256 `627aeb62a3a5a27266f9ebae820189c12eea8db713c8c202ea331c9ec47effcf` |
| PyAV (зависимость) | 19.0.2 | 2026-10-21 | BSD-3-Clause (PyAV); FFmpeg-библиотеки внутри — LGPL/GPL | >=3.12 | `av-19.0.2-cp312-abi3-win_amd64.whl`, 28 150 949 B |

`faster-whisper` требует `ctranslate2>=4.0,<5`; 4.9.1 удовлетворяет. Известных несовместимостей 1.2.1 с 4.9.1 не найдено; community-тест от 2026-11-25 (issue #1726) использовал именно эту пару на Windows 11 / Python 3.11. Для Python 3.12 есть нативный `cp312-win_amd64` wheel CTranslate2 — сборка из исходников не нужна.

Источники: `https://pypi.org/pypi/faster-whisper/1.2.1/json`, `https://pypi.org/pypi/ctranslate2/4.9.1/json`, `https://pypi.org/pypi/av/19.0.2/json`.

### 4.2 GPU-требования

- CTranslate2 4.9.1: CUDA **12.x** + cuDNN **9** для GPU. Официальный README faster-whisper: «cuBLAS for CUDA 12» и «cuDNN 9 for CUDA 12». Страница установки CTranslate2 местами упоминает cuDNN 8 — это устаревшая формулировка; для 4.9.1 ориентируйтесь на faster-whisper/README и версию 4.4.0 как последнюю для cuDNN 8.
- Драйвер с UMD CUDA 13.5 обратно совместим с CUDA 12.x runtime. CUDA Toolkit пользователю не нужен, если DLL поставляются с приложением.
- GTX 1650 SUPER — sm_75 (Turing), поддерживается CUDA 12.x и CUDA 13.x. Для CTranslate2 4.9.1 нужен CUDA 12 runtime, не 13.
- `compute_type`: GPU — `float16` или `int8_float16`; CPU — `int8`. Для 4 ГБ VRAM `small`/`medium` в `int8_float16` — оптимально. Текущий `transcription.resolve_device()` выбирает для CUDA `float16`; на 4 ГБ лучше явно поставить `int8_float16`.
- Оценка VRAM: `small` ~0,6–0,9 ГБ; `medium` ~1,0–1,4 ГБ; `large-v3` ~1,8–2,2 ГБ (int8). `large-v3` с Qwen на 4 ГБ одновременно не запускать.

### 4.3 Как не требовать установленный CUDA Toolkit

Полностью без CUDA DLL работает только CPU-режим. Для GPU DLL обязательны, но их можно **поставлять с приложением**, не требуя установки CUDA Toolkit:

1. **CPU fallback (ноль внешних DLL):**
   ```python
   WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=3)
   ```
   На Ryzen 3 3200G это медленнее GPU, но стабильно и не зависит от NVIDIA DLL.

2. **GPU + bundled DLL (рекомендуется для standalone):**
   - `cublas64_12.dll`, `cublasLt64_12.dll`, `cudart64_12.dll` — взять из `cudart-llama-bin-win-cuda-12.4-x64.zip` (они уже нужны для llama.cpp CUDA 12.4). Это экономит ~400 МБ отдельной загрузки. После установки CUDA-варианта эти DLL уже лежат в `components\llama\cuda124`; можно добавить этот каталог в `PATH`, не копируя файлы.
   - cuDNN 9: положить все DLL из `nvidia/cudnn/bin` (как минимум `cudnn64_9.dll` и зависимые `cudnn_*64_9.dll`) в предлагаемый `components\whisper-cuda\bin` (сейчас приложение этот каталог не создаёт). Официально cuDNN 9 требуется; community-тест #1726 на `tiny` утверждает, что cuDNN не понадобился, но это `RISKY` и требует smoke-test именно на `small`/`medium`.
   - Добавить каталог в `PATH` **до** импорта CTranslate2 (в текущем `transcription.py` этого нет; при ошибке GPU он переходит на CPU):
     ```python
     import os
     dll_dir = r"C:\...\DrearCutAI\components\llama\cuda124"   # cublas/cudart
     cudnn_dir = r"C:\...\DrearCutAI\components\whisper-cuda\bin"  # cuDNN 9, если нужен
     os.environ["PATH"] = dll_dir + os.pathsep + cudnn_dir + os.pathsep + os.environ["PATH"]
     os.add_dll_directory(dll_dir)  # полезно, но одного этого недостаточно (issue #1726)
     from faster_whisper import WhisperModel
     model = WhisperModel("small", device="cuda", compute_type="int8_float16")
     ```
   - Если появляется `RuntimeError: Library cublas64_12.dll is not found or cannot be loaded` — проверьте PATH и разрядность DLL (x64). `os.add_dll_directory` без PATH в тесте #1726 не сработал.

3. **pip-путь для DLL (альтернатива):**
   ```bat
   pip install nvidia-cublas-cu12==12.9.2.10
   pip install nvidia-cudnn-cu12==9.28.1.4
   ```
   Важно: у `nvidia-cublas-cu12` **последняя версия с Windows-wheel — 12.9.2.10**; 12.9.3.13 опубликована только как manylinux. `nvidia-cudnn-cu12 9.28.1.4` имеет `win_amd64` wheel (~696 МБ). После установки DLL лежат в `site-packages\nvidia\cublas\bin` и `site-packages\nvidia\cudnn\bin`; их всё равно нужно добавить в PATH (или скопировать в `components\whisper-cuda\bin`).

4. **Purfview `cuBLAS.and.cuDNN_CUDA12_win_v3.7z`** — 849 141 159 B, готовый набор DLL. Точные версии cuBLAS/cuDNN в архиве не проверялись; использовать только как fallback, помечено `NOT VERIFIED`.

Лицензирование: cuBLAS/cuDNN — proprietary NVIDIA, распространение регулируется CUDA/cuDNN EULA. Перед бандлом в установщик нужна юридическая проверка; альтернатива — скачивать DLL отдельным компонентом по согласию пользователя. `cublas`/`cudnn` из pip-пакетов также подпадают под NVIDIA EULA.

### 4.4 Модели Whisper

| Модель | Репозиторий | `model.bin`, байт | GiB | SHA-256 | Лицензия | Роль |
|---|---|---:|---:|---|---|---|
| small | `Systran/faster-whisper-small` | 483 546 902 | 0.45 | `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671` | MIT | **default** |
| medium | `Systran/faster-whisper-medium` | 1 527 906 378 | 1.42 | `9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae` | MIT | quality |
| large-v3 | `Systran/faster-whisper-large-v3` | 3 087 284 237 | 2.88 | `69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1` | MIT | только при выгруженном Qwen |

Ревизии HF: `small` — `536b0662742c02347bc0e980a01041f333bce120`, `medium` — `08e178d48790749d25932bbc082711ddcfdfbc4f`, `large-v3` — `edaa852ec7e145841d8ffdb056a99866b5f0a478` (не путать с SHA-256 файла `69f74147...`). Все репозитории public, not gated, лицензия MIT.

Рекомендация: **small** для субтитров клипов (быстро, качество достаточно для коротких реплик); **medium** — если важны имена/термины/русский язык и есть время. `large-v3` на 4 ГБ — только если Qwen выгружен и используется `int8_float16`; для интерактивного анализа не нужен.

### 4.5 Кэш и скачивание

- По умолчанию `faster-whisper` качает snapshot через `huggingface_hub` в `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-<size>`.
- Переопределение: `WhisperModel(..., download_root=r"...\data\models\whisper", revision="<sha>", local_files_only=True)`. В приложении `ModelManager.whisper_dir()` возвращает `models\whisper\<size>` (`small`, `medium`), и `transcription.py` передаёт этот путь с `local_files_only=True`, `download_root=None`.
- `download_root` создаёт HF-кэш внутри указанной папки; для полностью предсказуемого пути лучше один раз скачать snapshot и передавать локальную папку с `model.bin`, `config.json`, `tokenizer.json`, `vocabulary.txt`.
- `HF_HOME`/`HF_HUB_CACHE` меняют глобальный кэш; для standalone-приложения лучше `download_root`, чтобы не зависеть от профиля пользователя.
- Офлайн-режим: после установки `local_files_only=True`; никаких сетевых запросов при старте.
- Проверять SHA-256 `model.bin` из таблицы; остальные файлы (`config.json`, tokenizer) малы, но их также стоит фиксировать по ревизии.

### 4.6 FFmpeg для libass

| Сборка | Версия | URL | Байт | SHA-256 | Лицензия | libass | libx264 |
|---|---|---|---:|---|---|---|---|
| gyan.dev release essentials | 9.1 (2026-11-20) | `https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip` | 119 467 219 | `b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd` | **GPLv3** (заявлено gyan) | да | да |
| BtbN n9.0 LGPL shared | 9.0 (2026-11-26) | `https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.0-latest-win64-lgpl-shared-9.0.zip` | 81 535 731 | `37a4506c3efdcfe778e2c14cd1c78e6e5222d3d32dfbb5a0bc512daf3b978bfd` | **LGPLv2.1+** (FFmpeg) | да | нет |

Проверено:

- gyan.dev: `release essentials` версии 9.1, в списке библиотек есть `libass`, `libx264`, `libx265`; страница заявляет GPLv3. URL `ffmpeg-release-essentials.zip` редиректит на `packages/ffmpeg-9.1-essentials_build.zip`; Range поддерживается. В приложении используется именно package-URL.
- BtbN: `scripts.d/50-libass.sh` всегда включает `--enable-libass`; `scripts.d/50-x264.sh` отключает x264 для `lgpl*`; `libx265` в LGPL-варианте также нет. `scripts.d/50-ffnvcodec.sh` включает `--enable-ffnvcodec`, поэтому `h264_nvenc` в LGPL-сборке ожидается — проверьте `ffmpeg -hide_banner -encoders | findstr nvenc`. SHA-256 — из `checksums.sha256` релиза `latest`; сам тег `latest` rolling, поэтому фиксируйте хеш, а не только URL.
- libass лицензирован ISC; FFmpeg — LGPLv2.1+ или GPLv2+ в зависимости от сборки (gyan заявляет GPLv3). При распространении приложения нужны notices и, для GPL, предложение исходников. Это не юридическая консультация.

Практика:

- Для прожига ASS с `libx264` берите **gyan essentials** (GPLv3): `ffmpeg -i in.mp4 -vf "ass=subs.ass" -c:v libx264 -crf 18 -c:a aac out.mp4`.
- Если GPL нежелателен — **BtbN LGPL shared** + аппаратный `h264_nvenc` (GTX 1650 SUPER поддерживает NVENC) или другой LGPL-энкодер; `libx264` в этой сборке нет.
- PyAV/faster-whisper декодирует аудио без системного FFmpeg, но **не заменяет** `ffmpeg.exe` с libass для рендера субтитров. Для ASS нужен внешний бинарник.
- libass на Windows использует DirectWrite/system fonts; для кастомного шрифта положите его в систему или используйте `fontsdir`/`force_style`. Проверьте кириллицу и `-sub_charenc UTF-8` для внешних субтитров.
- Путь `components\ffmpeg\bin\ffmpeg.exe` уже ищется в `drearcut/paths.py` (`find_ffmpeg`); `ffprobe.exe` — рядом.

---

## 5. Итоговая таблица VERIFIED / RISKY / NOT VERIFIED

| # | Утверждение | Статус | Доказательство / комментарий |
|---|---|---|---|
| 1 | Официальные GGUF Qwen3-VL 2B/4B/8B существуют, public, Apache-2.0 | **VERIFIED** | HF API `cardData.license`, README frontmatter, `tree` |
| 2 | Файлы Q4_K_M, Q8_0, mmproj F16/Q8 и их SHA-256 | **VERIFIED** | HF `tree` с `lfs.oid`; размеры совпадают |
| 3 | Официальный 8B GGUF существует | **VERIFIED** | `Qwen/Qwen3-VL-8B-Instruct-GGUF`, ревизия `f982a075...` |
| 4 | llama.cpp b12810 и ассеты CPU/Vulkan/CUDA 12.4/cudart | **VERIFIED** | GitHub Releases API, `digest` SHA-256 |
| 5 | Qwen3-VL поддерживается llama.cpp mtmd/llama-server | **VERIFIED** | PR #16780, `qwen3vl` в `src/llama-arch.cpp` b12810, #32130 |
| 6 | Image input через `/v1/chat/completions` с data URI | **VERIFIED** | `tools/server/README.md` b12810 |
| 7 | 2B Q4 + Q8 mmproj полностью помещается в 4 ГБ при ctx 8192 | **RISKY** | математически ~2,8–3,2 ГБ; runtime не измерялся |
| 8 | 4B Q4 + Q8 mmproj полностью помещается в 4 ГБ | **RISKY** | ~3,9–4,2 ГБ при ctx 4096; нужен partial offload |
| 9 | 8B Q4 пригоден для интерактивного анализа на 4 ГБ | **RISKY** | 4,68 GiB только весов; 3–6 tok/s, не рекомендуется |
| 10 | faster-whisper 1.2.1 + CTranslate2 4.9.1 cp312 Windows | **VERIFIED** | PyPI JSON, wheel `cp312-win_amd64` |
| 11 | Whisper GPU работает только с cuBLAS, без cuDNN 9 | **RISKY** | официально нужен cuDNN 9; community-тест #1726 — только cuBLAS, проверять |
| 12 | gyan.dev 9.1 essentials содержит libass и libx264, GPLv3 | **VERIFIED** | страница сборок, `.sha256`, список библиотек |
| 13 | BtbN n9.0 LGPL shared содержит libass, без libx264/libx265; `h264_nvenc` ожидается | **VERIFIED** | `50-libass.sh`, `50-x264.sh`, `50-ffnvcodec.sh`, checksums |
| 14 | CUDA 12.4 runtime работает на драйвере с UMD 13.5 | **VERIFIED** | обратная совместимость CUDA; smoke-test не выполнялся |
| 15 | CUDA 13.5 сборка llama.cpp поддерживает sm_75 | **VERIFIED** | CUDA 13 поддерживает Turing; альтернатива, не основной выбор |
| 16 | Фактические tok/s и задержка vision на целевой машине | **NOT VERIFIED** | только `[EST]`; нужны замеры |
| 17 | Точность Qwen3-VL vision в llama.cpp равна HF transformers | **RISKY** | #29251: F16 K/V в flash-attn, разница мала; тестировать на своих кадрах |
| 18 | Юридическая допустимость бандла cuBLAS/cuDNN DLL | **RISKY** | NVIDIA EULA; нужна проверка перед распространением |
| 19 | Точные версии cuBLAS/cuDNN в Purfview CUDA12 v3 | **NOT VERIFIED** | архив 849 МБ; не распаковывался |
| 20 | BtbN `latest` URL неизменяем | **NOT VERIFIED** | rolling-тег; фиксировать SHA-256 |
| 21 | Текущий код пинует b12810, cudart 12.4, gyan 9.1; пути `models\vlm\<id>`, `models\whisper\<size>` | **VERIFIED** | `components.py`, `model_manager.py`, `paths.py` |
| 22 | Текущий код использует `/resolve/main` и проверку installed по размеру; не передаёт `--alias/--image-max-tokens/--fit`; `_choose_ngl`=18 для 2B | **RISKY** | `model_manager.py`, `llm_engine.py`; исправления в §6 |

---

## 6. Чек-лист для Model Manager приложения

### 6.1 Манифест и каталог

- [ ] Один JSON-манифест на компонент: `id`, `kind` (`llm`/`mmproj`/`whisper`/`ffmpeg`/`runtime`), `repo`, `revision`, `file`, `url`, `size`, `sha256`, `license`, `dest`, `requires` (`cuda12`/`cpu`), `version`.
- [ ] URL — revision-pinned (`/resolve/<full-sha>/...`), не `main`. Сейчас `model_manager.py` использует `/resolve/main/` и для VLM, и для Whisper; это надо перевести на зафиксированные ревизии из §1.1/§4.4.
- [ ] Для llama.cpp — `asset` + `digest` из GitHub API; для HF — `lfs.oid`; для FFmpeg — `.sha256`/`checksums.sha256`.
- [ ] Хранить `manifest.json` рядом с файлами; статус `installed` только после проверки хеша. Сейчас `is_installed()` проверяет только размер, а `verify_vlm()` считает SHA; после скачивания нужно вызывать именно `verify_vlm()`.
- [ ] Не доверять хешу, полученному с того же URL при скачивании; expected hash — из подписанного/вшитого манифеста.

### 6.2 Скачивание и resume

- [ ] Скачивать в `<file>.part`; не показывать частичный файл как готовый.
- [ ] `Range: bytes=<offset>-`; ожидать `206` и `Content-Range` с общим размером; проверено для HF, GitHub, gyan.
- [ ] При `200` вместо `206` — начинать заново (сервер не поддержал Range).
- [ ] `If-Range`/`ETag`/`Last-Modified` — если доступны; иначе сверять размер и hash манифеста.
- [ ] HF/GitHub редиректят на подписанный CDN; при resume повторять запрос на исходный URL, не кэшировать подписанный.
- [ ] Retry с exponential backoff на 429/5xx/обрывы; таймауты connect/read; максимум попыток.
- [ ] Проверка свободного места до старта: `size × 1.05 + 2 ГБ` запаса.
- [ ] Блокировка файла/компонента, чтобы два окна не качали одно и то же.
- [ ] Pause/Cancel: `.part` сохраняется; после перезапуска — resume.
- [ ] Докачка после сбоя не должна смешивать версии: при несовпадении `Content-Range`/размера — удалить `.part`.

### 6.3 Проверка и распаковка

- [ ] SHA-256 потоково (1–4 МБ чанки) после завершения; при mismatch — удалить, retry 1 раз, затем ошибка.
- [ ] Атомарный `os.replace(.part, final)`; fsync при необходимости.
- [ ] ZIP: проверить, что все entries внутри целевой папки (zip-slip), ограничить размер распаковки, не запускать `.exe` из архива до проверки.
- [ ] Для llama.cpp: проверить наличие `llama-server.exe`, `mtmd.dll`, `ggml-cuda.dll` (CUDA) или `ggml-cpu-*.dll` (CPU); для cudart — `cublas64_12.dll`, `cublasLt64_12.dll`, `cudart64_12.dll`.
- [ ] Для FFmpeg: `ffmpeg -version` и `ffmpeg -hide_banner -filters` содержит `ass`; `ffprobe` рядом.
- [ ] Для Whisper: `model.bin` + `config.json` + `tokenizer.json` + `vocabulary.txt`; SHA `model.bin`.

### 6.4 Хранение

- [ ] Frozen: `%LOCALAPPDATA%\DrearCutAI`; dev: `<project>\data` (уже реализовано в `paths.py`).
- [ ] Модели: `models\vlm\<id>\` (id: `qwen3-vl-2b-q4`, `qwen3-vl-4b-q4`, `qwen3-vl-8b-q4`), `models\whisper\<size>\` (`small`, `medium`); компоненты: `components\llama\cuda124\`, `components\llama\cpu\`, `components\llama\vulkan\`, `components\ffmpeg\bin\`, `components\whisper-cuda\bin\` (последний — предлагаемый, сейчас приложением не создаётся).
- [ ] Не хранить модели в OneDrive-папке проекта: синхронизация может блокировать файлы и раздувать трафик; `LocalAppData` — безопаснее.
- [ ] Пути — ASCII/UTF-8; проверить кириллицу в пути (у пользователя `Документы`), но лучше использовать `%LOCALAPPDATA%`.
- [ ] `DREARCUT_DATA_DIR` для портативного режима/другого диска; `models_dir`, `components_root` уже учитывают.
- [ ] Оставлять предыдущую версию компонента для rollback; переключать указатель `current.json`, а не перезаписывать «на месте».
- [ ] Чистить старые `.part` (>7 дней) и неиспользуемые версии моделей по явной команде.

### 6.5 Выбор runtime и fallback

- [ ] При старте: `llama-server.exe --version`, `--list-devices`; искать `CUDA0`; Vulkan — только резерв, iGPU не выбирать.
- [ ] Профиль по умолчанию — 2B Q4 + Q8 mmproj, ctx 8192, `-ngl 99`, `-np 1`, `--image-max-tokens 1024`.
- [ ] Сейчас `_choose_ngl()` на 4 ГБ обычно возвращает 18 слоёв для 2B; после smoke-test поднять до 99 (или скорректировать формулу), иначе теряется скорость.
- [ ] `VlmModel.compatible_note()` проверяет только `min_vram_gb` (у 4B — 4.0), поэтому на 4 ГБ показывает «Совместимо», хотя `recommended_vram_gb=6.0`; для 4B нужен статус «частичный GPU / tight».
- [ ] Профиль 4B включать только если свободно ≥3,8 ГБ VRAM; иначе 2B.
- [ ] 8B — скрытый/experimental, с предупреждением о скорости; не авто-выбор.
- [ ] `--fit on --fit-target 512–768` как страховка для незаданных параметров; при OOM — уменьшать `-ngl`, `--no-mmproj-offload`, `-c 2048`.
- [ ] Если CUDA-бинарник не стартует/нет DLL — попробовать Vulkan, затем CPU-сборку (`--gpu-layers 0`), залогировать причину.
- [ ] `ensure_started()` добавляет CPU-попытку только при `gpu_ngl > 0`; для 4B/8B, где `_choose_ngl()` даёт 0, заранее выбирайте CPU-variant или проверяйте запуск `cuda124` с `--gpu-layers 0`.
- [ ] Whisper: сначала GPU `int8_float16`; при `cublas64_12.dll`/cuDNN ошибке — CPU `int8`, без падения приложения.
- [ ] Не запускать Qwen 4B и Whisper medium одновременно; очередь/выгрузка.
- [ ] Health-check: `GET /health` → ok; `GET /v1/models` → alias; тестовый 1×1 PNG data URI → 200 и непустой ответ.
- [ ] Проверять лог на `CUDA error`, `out of memory`, `failed to load model`, `unknown model architecture`.
- [ ] Таймаут загрузки модели и первого запроса; прогресс в UI, возможность отмены.

### 6.6 Лицензии и поставка

- [ ] Показывать лицензии компонентов в «О программе»: Apache-2.0 (Qwen), MIT (llama.cpp, faster-whisper, CTranslate2, Whisper-модели), GPLv3 (gyan FFmpeg) / LGPLv2.1+ (BtbN FFmpeg), ISC (libass), NVIDIA EULA (cuBLAS/cuDNN).
- [ ] Включить `THIRD_PARTY_NOTICES.md`; для Apache-2.0 — текст лицензии и attribution; для MIT — copyright notice.
- [ ] Для GPL-сборки FFmpeg — предложение исходников/ссылка; для LGPL — notices и возможность замены библиотек.
- [ ] Не бандлить NVIDIA DLL без проверки EULA; альтернатива — отдельная загрузка с согласием.
- [ ] Не бандлить модели в установщик по умолчанию (размер/лицензии); скачивать по кнопке или pre-seed.

### 6.7 Приёмочные тесты

- [ ] Чистая Windows 11 без CUDA Toolkit: установка, запуск CPU fallback, анализ 1 видео.
- [ ] CUDA-профиль: `--list-devices` видит GTX 1650 SUPER; 2B Q4 + mmproj; 1 image request → 200.
- [ ] 4B профиль: загрузка с `-ngl 28 -c 4096`; при OOM — корректный fallback, без зависания.
- [ ] 8B профиль: предупреждение, загрузка не блокирует UI, отмена работает.
- [ ] Обрыв сети на 50% загрузки → resume → SHA совпал.
- [ ] Порча одного байта → `checksum mismatch`, файл не установлен.
- [ ] Нет `cublas64_12.dll` → Whisper GPU ошибка → CPU fallback.
- [ ] Нет `cudnn64_9.dll` → проверить, нужен ли он для `small`/`medium`; если да — понятная ошибка/бандл.
- [ ] ASS-субтитры с кириллицей → корректный рендер; шрифт найден.
- [ ] Диск заполнен → понятная ошибка, `.part` не удаляет пользовательские данные.
- [ ] Офлайн-режим: все компоненты Installed → приложение работает без сети.

### 6.8 Бюджет диска (оценка)

| Компонент | Скачивание | На диске |
|---|---:|---:|
| llama.cpp CUDA 12.4 + cudart | 762 МБ | ~1,5–2,0 ГБ |
| llama.cpp CPU fallback | 25 МБ | ~100 МБ |
| Qwen3-VL 2B Q4 + mmproj Q8 | 1,55 ГБ | 1,55 ГБ |
| Qwen3-VL 4B Q4 + mmproj Q8 | 2,95 ГБ | 2,95 ГБ |
| Whisper small | 0,49 ГБ | 0,49 ГБ |
| Whisper medium | 1,53 ГБ | 1,53 ГБ |
| FFmpeg gyan essentials | 119 МБ | ~300 МБ |
| Python-зависимости (PySide6, faster-whisper, CTranslate2, PyAV, huggingface_hub) | ~200 МБ | ~600–900 МБ |

Дефолтная установка (2B + small + FFmpeg + CUDA runtime) — примерно **3,2 ГБ скачивания и 5–5,5 ГБ на диске**. Если заменить 2B/small на 4B/medium — **~5,7 ГБ скачивания и ~7,5 ГБ на диске**; если держать оба профиля — **~7,7 ГБ и ~9,5 ГБ**. Точные распакованные размеры зависят от архива; цифры `[EST]`.

---

## 7. Источники

### Hugging Face

- `https://huggingface.co/api/models/Qwen/Qwen3-VL-2B-Instruct-GGUF` (и 4B/8B) — license, revision, lastModified.
- `https://huggingface.co/api/models/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/main?recursive=true` — files, sizes, LFS OID.
- `https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF` — README, Apache-2.0, состав файлов.
- `https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct` — базовая карточка, Apache-2.0.
- `https://huggingface.co/Systran/faster-whisper-small` (medium, large-v3) — MIT, `model.bin`.
- `https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/raw/main/README.md` — Q4_K_M/Q8_0/mmproj.

### llama.cpp

- `https://github.com/ggml-org/llama.cpp/releases/tag/b12810`
- `https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12810` — assets, `digest`.
- `https://github.com/ggml-org/llama.cpp/blob/b12810/docs/multimodal.md`
- `https://github.com/ggml-org/llama.cpp/blob/b12810/tools/server/README.md`
- `https://github.com/ggml-org/llama.cpp/blob/b12810/tools/mtmd/README.md`
- `https://github.com/ggml-org/llama.cpp/pull/16780` — Qwen3-VL support (merged 2025-10-30).
- `https://github.com/ggml-org/llama.cpp/pull/25781` — align_corners Qwen3-VL.
- `https://github.com/ggml-org/llama.cpp/pull/30736` — Qwen-VL resize.
- `https://github.com/ggml-org/llama.cpp/pull/32130` — 2×2 spatial merge; Qwen3-VL mmproj works.
- `https://github.com/ggml-org/llama.cpp/issues/29251` — vision precision/flash-attn, order sensitivity.
- `https://github.com/ggml-org/llama.cpp/blob/master/LICENSE` — MIT.

### Whisper / CTranslate2

- `https://pypi.org/pypi/faster-whisper/1.2.1/json`
- `https://pypi.org/pypi/ctranslate2/4.9.1/json`
- `https://pypi.org/pypi/av/19.0.2/json`
- `https://github.com/SYSTRAN/faster-whisper` — GPU requirements, cuBLAS CUDA 12, cuDNN 9.
- `https://github.com/SYSTRAN/faster-whisper/issues/1726` — Windows cuBLAS DLL recipe, tested 1.2.1/4.9.1.
- `https://opennmt.net/CTranslate2/installation.html` — CUDA 12, Windows wheels.

### FFmpeg

- `https://www.gyan.dev/ffmpeg/builds/` — 9.1, essentials, libass/libx264, GPLv3.
- `https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip` — точный URL, используемый приложением.
- `https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip.sha256`
- `https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/latest` — n9.0 LGPL shared, checksums.
- `https://github.com/FFmpeg-Builds/FFmpeg-Builds/blob/master/scripts.d/50-libass.sh`
- `https://github.com/FFmpeg-Builds/FFmpeg-Builds/blob/master/scripts.d/50-x264.sh`
- `https://github.com/FFmpeg-Builds/FFmpeg-Builds/blob/master/scripts.d/50-ffnvcodec.sh`
- `https://ffmpeg.org/legal.html` — GPL/LGPL.

### NVIDIA / CUDA

- `https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html` — CUDA 13 поддерживает Turing, pre-7.5 удалён.
- `https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/` — feature-complete pre-Turing.
- `https://docs.nvidia.com/deploy/cuda-compatibility/` — обратная совместимость драйверов.
- `https://pypi.org/project/nvidia-cublas-cu12/12.9.2.10/` — последний Windows wheel cuBLAS.
- `https://pypi.org/project/nvidia-cudnn-cu12/9.28.1.4/` — Windows wheel cuDNN 9.
- `https://docs.nvidia.com/cuda/eula/index.html` — EULA.

---

**Ограничение аудита:** runtime-проверки (запуск llama-server, замер tok/s, загрузка моделей, проверка cuDNN на `small`/`medium`) на целевой машине не выполнялись, чтобы не скачивать большие файлы. Все «VERIFIED» относятся к метаданным, файлам, лицензиям, API и документации; «RISKY» — к предположениям о поведении на конкретном железе.
