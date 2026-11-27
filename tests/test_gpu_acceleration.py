"""Tests for CUDA/Vulkan GPU selection and llama.cpp launch arguments."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from drearcut.core import components as components_module
from drearcut.core import hardware
from drearcut.core.components import (
    CUDA12_DLLS,
    LLAMA_VARIANTS,
    ComponentManager,
    RuntimeVariant,
)
from drearcut.core.llm_engine import (
    LlamaEngine,
    _backend_name,
    _parse_gpu_log,
    _server_args,
)
from drearcut.core.models import HardwareInfo


def make_hardware(**kwargs) -> HardwareInfo:
    defaults = dict(
        cpu_name="Test CPU",
        cpu_cores=8,
        cpu_threads=16,
        ram_total_gb=32.0,
        ram_available_gb=24.0,
        gpu_name="NVIDIA GeForce GTX 1650 SUPER",
        vram_total_mb=4096,
        vram_free_mb=3000,
        cuda_available=True,
        compute_capability="7.5",
        recommended_profile="balanced",
    )
    defaults.update(kwargs)
    return HardwareInfo(**defaults)


class ComputeCapabilityTests(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(hardware.parse_compute_capability("7.5"), (7, 5))
        self.assertEqual(hardware.parse_compute_capability("8,6"), (8, 6))
        self.assertEqual(hardware.parse_compute_capability("10.0"), (10, 0))
        self.assertEqual(hardware.parse_compute_capability("n/a"), (0, 0))
        self.assertEqual(hardware.parse_compute_capability(None), (0, 0))

    def test_gtx_10_and_16_use_cuda124(self) -> None:
        for capability in ("6.1", "6.2", "7.0", "7.5"):
            with self.subTest(capability=capability):
                info = make_hardware(
                    gpu_name="NVIDIA GeForce GTX 1060",
                    compute_capability=capability,
                )
                self.assertEqual(hardware.cuda_variant_for(info), "cuda124")

    def test_rtx_20_30_40_use_cuda124(self) -> None:
        for capability in ("7.5", "8.6", "8.9"):
            with self.subTest(capability=capability):
                info = make_hardware(compute_capability=capability)
                self.assertEqual(hardware.cuda_variant_for(info), "cuda124")

    def test_rtx_50_uses_cuda135(self) -> None:
        for capability in ("10.0", "12.0"):
            with self.subTest(capability=capability):
                info = make_hardware(
                    gpu_name="NVIDIA GeForce RTX 5080",
                    vram_total_mb=16384,
                    compute_capability=capability,
                )
                self.assertEqual(hardware.cuda_variant_for(info), "cuda135")

    def test_blackwell_name_without_capability_uses_cuda135(self) -> None:
        info = make_hardware(
            gpu_name="NVIDIA GeForce RTX 5070 Ti",
            compute_capability="",
        )
        self.assertEqual(hardware.cuda_variant_for(info), "cuda135")

    def test_ada_workstation_rtx_5000_stays_on_cuda124(self) -> None:
        info = make_hardware(
            gpu_name="NVIDIA RTX 5000 Ada Generation",
            compute_capability="",
        )
        self.assertEqual(hardware.cuda_variant_for(info), "cuda124")

    def test_unsupported_gpus_return_none(self) -> None:
        self.assertIsNone(
            hardware.cuda_variant_for(
                make_hardware(
                    gpu_name="AMD Radeon RX 6700",
                    cuda_available=False,
                )
            )
        )
        self.assertIsNone(
            hardware.cuda_variant_for(
                make_hardware(
                    gpu_name="NVIDIA GeForce GTX 750 Ti",
                    compute_capability="5.0",
                )
            )
        )
        self.assertIsNone(
            hardware.cuda_variant_for(
                make_hardware(gpu_name="NVIDIA", vram_total_mb=256)
            )
        )

    def test_mapping_input_is_supported(self) -> None:
        payload = make_hardware(compute_capability="8.9").to_dict()
        self.assertEqual(hardware.cuda_variant_for(payload), "cuda124")


class ServerArgumentsTests(unittest.TestCase):
    def args(self, ngl) -> list[str]:
        return _server_args(
            exe=Path("llama-server.exe"),
            model_path=Path("model.gguf"),
            mmproj_path=Path("mmproj.gguf"),
            port=1234,
            context=8192,
            threads=6,
            ngl=ngl,
        )

    def test_gpu_auto_uses_fit_and_keeps_mmproj_on_gpu(self) -> None:
        args = self.args("auto")
        self.assertEqual(args[args.index("--gpu-layers") + 1], "auto")
        self.assertIn("--fit", args)
        self.assertEqual(args[args.index("--fit") + 1], "on")
        self.assertIn("--fit-target", args)
        self.assertIn("--verbosity", args)
        self.assertEqual(args[args.index("--verbosity") + 1], "4")
        self.assertNotIn("--no-mmproj-offload", args)
        self.assertNotIn("--no-warmup", args)
        self.assertIn("--jinja", args)

    def test_all_layers_also_uses_fit(self) -> None:
        args = self.args("all")
        self.assertEqual(args[args.index("--gpu-layers") + 1], "all")
        self.assertIn("--fit", args)

    def test_cpu_disables_gpu_and_warmup(self) -> None:
        args = self.args(0)
        self.assertEqual(args[args.index("--gpu-layers") + 1], "0")
        self.assertIn("--no-mmproj-offload", args)
        self.assertIn("--no-warmup", args)
        self.assertNotIn("--fit", args)
        self.assertNotIn("--verbosity", args)


class EngineSelectionTests(unittest.TestCase):
    def make_engine(self) -> LlamaEngine:
        return object.__new__(LlamaEngine)

    def test_backend_names(self) -> None:
        self.assertEqual(_backend_name("cuda124"), "CUDA")
        self.assertEqual(_backend_name("cuda135"), "CUDA")
        self.assertEqual(_backend_name("vulkan"), "Vulkan")
        self.assertEqual(_backend_name("cpu"), "CPU")

    def test_cuda_variant_order(self) -> None:
        engine = self.make_engine()
        self.assertEqual(
            engine._cuda_variants(make_hardware(compute_capability="7.5")),
            ["cuda124", "cuda135"],
        )
        self.assertEqual(
            engine._cuda_variants(make_hardware(compute_capability="6.1")),
            ["cuda124"],
        )
        self.assertEqual(
            engine._cuda_variants(make_hardware(compute_capability="10.0")),
            ["cuda135"],
        )
        self.assertEqual(
            engine._cuda_variants(
                make_hardware(gpu_name="AMD Radeon RX 6700", cuda_available=False)
            ),
            [],
        )

    def test_resolve_ngl(self) -> None:
        engine = self.make_engine()

        def resolve(value, variant="vulkan", force_cpu=False):
            settings = mock.Mock()
            settings.get.side_effect = lambda key, default=None: (
                value if key == "models.llama_gpu_layers" else default
            )
            with mock.patch("drearcut.core.llm_engine.get_settings", return_value=settings):
                return engine._resolve_ngl(variant, force_cpu)

        self.assertEqual(resolve("auto"), "auto")
        self.assertEqual(resolve("all"), "all")
        self.assertEqual(resolve("0"), 0)
        self.assertEqual(resolve(12), 12)
        self.assertEqual(resolve("14"), 14)
        self.assertEqual(resolve("garbage"), "auto")
        self.assertEqual(resolve("all", variant="cpu"), 0)
        self.assertEqual(resolve("all", force_cpu=True), 0)

    def test_parse_gpu_log(self) -> None:
        text = (
            "llama_prepare_model_devices: using device CUDA0 "
            "(NVIDIA GeForce GTX 1650 SUPER) (0000:01:00.0) - 3282 MiB free\n"
            "load_tensors: offloaded 24/29 layers to GPU\n"
        )
        offloaded, total, device = _parse_gpu_log(text, "cuda124")
        self.assertEqual((offloaded, total), (24, 29))
        self.assertIn("CUDA0", device)
        self.assertIn("GTX 1650 SUPER", device)

    def test_parse_gpu_log_falls_back_to_backend_name(self) -> None:
        self.assertEqual(_parse_gpu_log("", "vulkan"), (0, 0, "Vulkan"))


class ComponentTests(unittest.TestCase):
    def test_variants_have_matching_cudart(self) -> None:
        expected = {"cuda124": "12.4", "cuda135": "13.5"}
        for name, version in expected.items():
            with self.subTest(name=name):
                variant = LLAMA_VARIANTS[name]
                self.assertIn(f"cuda-{version}-x64.zip", variant.url)
                self.assertIn(f"cudart-llama-bin-win-cuda-{version}-x64.zip",
                              variant.cudart_url)
                self.assertGreater(variant.cudart_size, 0)
                self.assertEqual(
                    variant.download_size, variant.approx_size + variant.cudart_size
                )

    def test_cudart_presence_detection(self) -> None:
        spec = LLAMA_VARIANTS["cuda124"]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            self.assertFalse(ComponentManager._cudart_present(spec, target))
            (target / "cublas64_12.dll").write_bytes(b"x")
            (target / "cudart64_12.dll").write_bytes(b"x")
            self.assertTrue(ComponentManager._cudart_present(spec, target))
        self.assertTrue(ComponentManager._cudart_present(LLAMA_VARIANTS["cpu"], target))

    def test_remove_cuda_removes_both_builds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = ComponentManager(Path(tmp))
            for name in ("cuda124", "cuda135", "vulkan"):
                folder = Path(tmp) / "llama" / name
                folder.mkdir(parents=True)
                (folder / "llama-server.exe").write_bytes(b"x")
            manager.remove_component("cuda")
            self.assertFalse((Path(tmp) / "llama" / "cuda124").exists())
            self.assertFalse((Path(tmp) / "llama" / "cuda135").exists())
            self.assertTrue((Path(tmp) / "llama" / "vulkan").exists())

    def test_preferred_variant_follows_detected_gpu(self) -> None:
        manager = object.__new__(ComponentManager)
        installed = {
            "cuda124": Path("cuda124/llama-server.exe"),
            "vulkan": Path("vulkan/llama-server.exe"),
            "cpu": Path("cpu/llama-server.exe"),
        }
        with mock.patch.object(
            ComponentManager, "llama_runtime_paths", return_value=installed
        ), mock.patch(
            "drearcut.core.hardware.detect_hardware",
            return_value=make_hardware(compute_capability="7.5"),
        ), mock.patch(
            "drearcut.core.hardware.cuda_variant_for", return_value="cuda124"
        ):
            self.assertEqual(manager.preferred_llama_variant(), "cuda124")

    def test_cuda_runtime_dir_finds_managed_dlls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cuda_dir = Path(tmp) / "llama" / "cuda124"
            cuda_dir.mkdir(parents=True)
            for name in CUDA12_DLLS:
                (cuda_dir / name).write_bytes(b"x")
            manager = ComponentManager(Path(tmp))
            with mock.patch.object(
                components_module,
                "component_search_roots",
                return_value=[Path(tmp)],
            ):
                self.assertEqual(manager.cuda_runtime_dir(), cuda_dir)
                self.assertTrue(manager.cuda_runtime_ready())


class TranscriptionDllTests(unittest.TestCase):
    def test_runtime_dirs_include_ctranslate2_and_managed_cuda(self) -> None:
        from drearcut.core import transcription

        with tempfile.TemporaryDirectory() as tmp:
            cuda_dir = Path(tmp)
            fake_package = Path(tmp) / "ctranslate2"
            fake_package.mkdir()
            manager = mock.Mock()
            manager.cuda_runtime_dir.return_value = cuda_dir
            with mock.patch.object(
                transcription, "ComponentManager", return_value=manager
            ), mock.patch.object(
                transcription, "_ctranslate2_dir", return_value=fake_package
            ):
                dirs = transcription._cuda_runtime_dirs()
            self.assertEqual(dirs, [cuda_dir, fake_package])

    def test_runtime_available_requires_all_cuda12_dlls(self) -> None:
        from drearcut.core import transcription

        with tempfile.TemporaryDirectory() as tmp:
            cuda_dir = Path(tmp)
            manager = mock.Mock()
            manager.cuda_runtime_dir.return_value = cuda_dir
            with mock.patch.object(
                transcription, "ComponentManager", return_value=manager
            ), mock.patch.object(transcription, "_ctranslate2_dir", return_value=None):
                self.assertFalse(transcription._cuda_runtime_available())
                for name in CUDA12_DLLS:
                    (cuda_dir / name).write_bytes(b"x")
                self.assertTrue(transcription._cuda_runtime_available())

    def test_register_cuda_dlls_updates_path(self) -> None:
        from drearcut.core import transcription

        with tempfile.TemporaryDirectory() as tmp:
            cuda_dir = Path(tmp)
            for name in CUDA12_DLLS:
                (cuda_dir / name).write_bytes(b"x")
            manager = mock.Mock()
            manager.cuda_runtime_dir.return_value = cuda_dir
            old_path = os.environ.get("PATH", "")
            transcription._REGISTERED_DLL_DIRS.clear()
            try:
                with mock.patch.object(
                    transcription, "ComponentManager", return_value=manager
                ), mock.patch.object(
                    transcription, "_ctranslate2_dir", return_value=None
                ):
                    dirs = transcription._register_cuda_dlls()
                self.assertEqual(dirs, [cuda_dir])
                self.assertIn(str(cuda_dir), os.environ.get("PATH", ""))
            finally:
                os.environ["PATH"] = old_path
                transcription._REGISTERED_DLL_DIRS.clear()


if __name__ == "__main__":
    unittest.main()
