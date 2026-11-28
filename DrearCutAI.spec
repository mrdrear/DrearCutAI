# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for DrearCut AI (Windows x64, onedir)."""

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "drearcut" / "resources"), "drearcut/resources"),
    (str(ROOT / "drearcut" / "locales"), "drearcut/locales"),
]
datas += collect_data_files("faster_whisper")
datas += collect_data_files("ctranslate2")
datas += collect_data_files("onnxruntime", include_py_files=False)

binaries = []
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("av")

hiddenimports = []
for package in ("faster_whisper", "ctranslate2", "av"):
    hiddenimports += collect_submodules(package)
hiddenimports += [
    "onnxruntime",
    "onnxruntime.capi",
    "onnxruntime.capi.onnxruntime_pybind11_state",
    "tokenizers",
    "huggingface_hub",
    "huggingface_hub.utils",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtSvg",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
]

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "tensorflow",
    "matplotlib",
    "scipy",
    "pandas",
    "IPython",
    "tkinter",
    "pytest",
    "make",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DrearCutAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "drearcut" / "resources" / "app.ico"),
    version=str(ROOT / "packaging" / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DrearCutAI",
)
