"""Unit tests for :mod:`drearcut.core.hardware`.

The tests deliberately avoid depending on the machine they run on: detection
is mocked unless a test is explicitly about parsing or orchestration.
"""

from __future__ import annotations

import json
import re
import subprocess
import unittest
from unittest import mock

from drearcut.core import hardware
from drearcut.core.models import HardwareInfo


RECOMMENDATION_KEYS = {
    "default_vlm",
    "quality_vlm",
    "whisper_model",
    "whisper_device",
    "whisper_compute",
    "llama_ngl",
    "context",
    "sample_fps",
    "explanation",
}

CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def make_hardware(
    *,
    ram_gb: float = 16.0,
    vram_mb: int = 8192,
    gpu_name: str = "NVIDIA GeForce RTX 3060",
    cuda: bool = True,
    cpu_name: str = "Test CPU",
    cores: int = 8,
    threads: int = 16,
    available_gb: float | None = None,
) -> HardwareInfo:
    free_mb = int(vram_mb * 0.75) if vram_mb else 0
    return HardwareInfo(
        cpu_name=cpu_name,
        cpu_cores=cores,
        cpu_threads=threads,
        ram_total_gb=ram_gb,
        ram_available_gb=ram_gb / 2 if available_gb is None else available_gb,
        gpu_name=gpu_name,
        vram_total_mb=vram_mb,
        vram_free_mb=free_mb,
        cuda_available=cuda,
        driver_version="551.00" if gpu_name else "",
        os_name="Windows 11 Test",
        python_version="3.12.0",
        recommended_profile="balanced",
        notes=[],
    )


class DetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        hardware.clear_cache()

    def tearDown(self) -> None:
        hardware.clear_cache()

    def test_detect_uses_cache_and_force_refreshes(self) -> None:
        sample = make_hardware(ram_gb=32.0, vram_mb=12288)
        with mock.patch.object(
            hardware, "_collect_hardware", return_value=sample
        ) as collect:
            first = hardware.detect_hardware()
            second = hardware.detect_hardware()
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(first, sample)
            self.assertIsNot(first, second)

            hardware.detect_hardware(force=True)
            self.assertEqual(collect.call_count, 2)

    def test_cached_result_cannot_be_mutated_by_callers(self) -> None:
        sample = make_hardware()
        sample.notes = ["original"]
        expected_ram = sample.ram_total_gb
        with mock.patch.object(hardware, "_collect_hardware", return_value=sample):
            first = hardware.detect_hardware()
            first.notes.append("caller mutation")
            first.ram_total_gb = 0.0
            fresh = hardware.detect_hardware()
        self.assertEqual(fresh.ram_total_gb, expected_ram)
        self.assertNotIn("caller mutation", fresh.notes)

    def test_clear_cache_forces_new_detection(self) -> None:
        sample = make_hardware()
        with mock.patch.object(
            hardware, "_collect_hardware", return_value=sample
        ) as collect:
            hardware.detect_hardware()
            hardware.clear_cache()
            hardware.detect_hardware()
            self.assertEqual(collect.call_count, 2)

    def test_detection_failure_returns_empty_safe_result(self) -> None:
        with mock.patch.object(
            hardware, "_collect_hardware", side_effect=RuntimeError("probe boom")
        ):
            info = hardware.detect_hardware(force=True)
        self.assertIsInstance(info, HardwareInfo)
        self.assertEqual(info.ram_total_gb, 0.0)
        self.assertEqual(info.gpu_name, "")
        self.assertEqual(info.recommended_profile, "light")
        self.assertTrue(info.notes)
        self.assertIn("probe boom", info.notes[0])

    def test_collect_hardware_assembles_known_values(self) -> None:
        gpu = hardware._GpuInfo(
            name="NVIDIA Test GPU",
            vram_total_mb=8192,
            vram_free_mb=5000,
            driver_version="551.00",
            cuda_available=True,
            source="nvidia-smi",
        )
        with (
            mock.patch.object(
                hardware, "_detect_cpu", return_value=("Test CPU", 8, 16, [])
            ),
            mock.patch.object(
                hardware, "_read_ram", return_value=(16.0, 10.0, "psutil", "")
            ),
            mock.patch.object(hardware, "_detect_gpu", return_value=gpu),
            mock.patch.object(
                hardware, "_detect_os_name", return_value=("Windows 11 Test", "")
            ),
        ):
            info = hardware._collect_hardware()

        self.assertEqual(info.cpu_name, "Test CPU")
        self.assertEqual(info.cpu_cores, 8)
        self.assertEqual(info.cpu_threads, 16)
        self.assertEqual(info.ram_total_gb, 16.0)
        self.assertEqual(info.ram_available_gb, 10.0)
        self.assertEqual(info.gpu_name, "NVIDIA Test GPU")
        self.assertEqual(info.vram_total_mb, 8192)
        self.assertTrue(info.cuda_available)
        self.assertEqual(info.driver_version, "551.00")
        self.assertEqual(info.os_name, "Windows 11 Test")
        self.assertEqual(info.python_version, hardware.platform.python_version())
        self.assertEqual(info.recommended_profile, "quality")

    def test_collect_hardware_records_failed_probes(self) -> None:
        with (
            mock.patch.object(
                hardware, "_detect_cpu", return_value=("", 0, 0, ["cpu failed"])
            ),
            mock.patch.object(
                hardware,
                "_read_ram",
                return_value=(0.0, 0.0, "unavailable", "ram failed"),
            ),
            mock.patch.object(
                hardware,
                "_detect_gpu",
                return_value=hardware._GpuInfo(notes=["gpu failed"]),
            ),
            mock.patch.object(
                hardware, "_detect_os_name", return_value=("", "os failed")
            ),
        ):
            info = hardware._collect_hardware()

        self.assertEqual(info.cpu_name, "")
        self.assertEqual(info.cpu_cores, 0)
        self.assertEqual(info.cpu_threads, 0)
        self.assertEqual(info.ram_total_gb, 0.0)
        self.assertEqual(info.ram_available_gb, 0.0)
        self.assertEqual(info.gpu_name, "")
        self.assertEqual(info.vram_total_mb, 0)
        self.assertEqual(info.os_name, "")
        self.assertEqual(info.recommended_profile, "light")
        joined = " ".join(info.notes)
        for marker in ("cpu failed", "ram failed", "gpu failed", "os failed"):
            self.assertIn(marker, joined)


class ProfileTests(unittest.TestCase):
    def test_profile_boundaries(self) -> None:
        cases = [
            (4.0, 0, "", "light"),
            (7.9, 8192, "NVIDIA", "light"),
            (32.0, 0, "", "light"),
            (8.0, 4096, "NVIDIA", "balanced"),
            (16.0, 4096, "NVIDIA", "balanced"),
            (15.9, 8192, "NVIDIA", "balanced"),
            (16.0, 8192, "NVIDIA", "quality"),
            (32.0, 12288, "NVIDIA", "quality"),
        ]
        for ram, vram, gpu, expected in cases:
            with self.subTest(ram=ram, vram=vram, gpu=gpu):
                self.assertEqual(
                    hardware._recommend_profile(ram, vram, gpu), expected
                )

    def test_profile_is_one_of_public_values(self) -> None:
        profile = hardware._recommend_profile(16.0, 8192, "NVIDIA")
        self.assertIn(profile, hardware.PROFILES)


class RecommendationTests(unittest.TestCase):
    def assert_recommendation_shape(self, recommendation: dict) -> None:
        self.assertEqual(set(recommendation), RECOMMENDATION_KEYS)
        self.assertIsInstance(recommendation["default_vlm"], str)
        self.assertTrue(recommendation["default_vlm"])
        self.assertIsInstance(recommendation["quality_vlm"], str)
        self.assertTrue(recommendation["quality_vlm"])
        self.assertIn(recommendation["whisper_model"], hardware.WHISPER_MODELS)
        self.assertIn(recommendation["whisper_device"], {"cpu", "cuda"})
        self.assertIn(
            recommendation["whisper_compute"], {"int8", "float16", "int8_float16"}
        )
        self.assertIsInstance(recommendation["llama_ngl"], int)
        self.assertGreaterEqual(recommendation["llama_ngl"], 0)
        self.assertLessEqual(recommendation["llama_ngl"], 99)
        self.assertIsInstance(recommendation["context"], int)
        self.assertGreater(recommendation["context"], 0)
        self.assertIsInstance(recommendation["sample_fps"], float)
        self.assertGreater(recommendation["sample_fps"], 0.0)
        self.assertIsInstance(recommendation["explanation"], str)
        self.assertTrue(CYRILLIC.search(recommendation["explanation"]))

    def test_recommendation_keys_and_invariants(self) -> None:
        recommendation = hardware.recommend_models(make_hardware())
        self.assert_recommendation_shape(recommendation)

    def test_four_gb_vram_recommends_2b_with_partial_offload(self) -> None:
        info = make_hardware(
            ram_gb=16.0,
            vram_mb=4096,
            gpu_name="NVIDIA GeForce GTX 1650 SUPER",
        )
        recommendation = hardware.recommend_models(info)
        self.assertEqual(recommendation["default_vlm"], hardware.VLM_2B)
        self.assertEqual(recommendation["quality_vlm"], hardware.VLM_2B)
        self.assertGreater(recommendation["llama_ngl"], 0)
        self.assertLess(recommendation["llama_ngl"], 99)
        self.assertIn(recommendation["whisper_model"], {"small", "medium"})
        self.assertEqual(recommendation["whisper_device"], "cuda")
        self.assertEqual(recommendation["whisper_compute"], "float16")
        self.assertIn("4 ГБ", recommendation["explanation"])

    def test_no_gpu_uses_cpu_and_light_profile(self) -> None:
        info = make_hardware(ram_gb=32.0, vram_mb=0, gpu_name="", cuda=False)
        recommendation = hardware.recommend_models(info)
        self.assertEqual(
            hardware._recommend_profile(
                info.ram_total_gb, info.vram_total_mb, info.gpu_name
            ),
            "light",
        )
        self.assertEqual(recommendation["default_vlm"], hardware.VLM_2B)
        self.assertEqual(recommendation["quality_vlm"], hardware.VLM_2B)
        self.assertEqual(recommendation["llama_ngl"], 0)
        self.assertEqual(recommendation["whisper_device"], "cpu")
        self.assertEqual(recommendation["whisper_compute"], "int8")
        self.assertIn("CPU", recommendation["explanation"])

    def test_quality_tier_offers_larger_model(self) -> None:
        recommendation = hardware.recommend_models(
            make_hardware(ram_gb=16.0, vram_mb=8192)
        )
        self.assertEqual(recommendation["default_vlm"], hardware.VLM_4B)
        self.assertEqual(recommendation["quality_vlm"], hardware.VLM_8B)
        self.assertEqual(recommendation["whisper_model"], "medium")
        self.assertEqual(recommendation["whisper_device"], "cuda")
        self.assertGreaterEqual(recommendation["context"], 8192)
        self.assertEqual(recommendation["sample_fps"], 1.5)

    def test_large_machine_uses_8b_and_full_offload(self) -> None:
        recommendation = hardware.recommend_models(
            make_hardware(ram_gb=32.0, vram_mb=12288)
        )
        self.assertEqual(recommendation["default_vlm"], hardware.VLM_8B)
        self.assertEqual(recommendation["quality_vlm"], hardware.VLM_8B)
        self.assertEqual(recommendation["llama_ngl"], 99)
        self.assertEqual(recommendation["context"], 16384)

    def test_low_ram_is_safe_and_warns(self) -> None:
        recommendation = hardware.recommend_models(
            make_hardware(
                ram_gb=4.0,
                vram_mb=0,
                gpu_name="",
                cuda=False,
                available_gb=1.0,
            )
        )
        self.assertEqual(recommendation["default_vlm"], hardware.VLM_2B)
        self.assertEqual(recommendation["llama_ngl"], 0)
        self.assertIn("меньше минимальных", recommendation["explanation"])

    def test_vram_only_snapshot_is_handled(self) -> None:
        info = HardwareInfo(ram_total_gb=16.0, vram_total_mb=8192)
        recommendation = hardware.recommend_models(info)
        self.assert_recommendation_shape(recommendation)
        self.assertEqual(recommendation["quality_vlm"], hardware.VLM_8B)

    def test_accepts_mapping_and_none(self) -> None:
        info = make_hardware()
        self.assertEqual(
            hardware.recommend_models(info.to_dict())["default_vlm"],
            hardware.recommend_models(info)["default_vlm"],
        )
        with mock.patch.object(hardware, "detect_hardware", return_value=info):
            recommendation = hardware.recommend_models(None)
        self.assert_recommendation_shape(recommendation)

    def test_vlm_selection_boundaries(self) -> None:
        cases = [
            (4.0, 0.0, False, (hardware.VLM_2B, hardware.VLM_2B)),
            (16.0, 4.0, True, (hardware.VLM_2B, hardware.VLM_2B)),
            (10.0, 4.5, True, (hardware.VLM_2B, hardware.VLM_4B)),
            (16.0, 8.0, True, (hardware.VLM_4B, hardware.VLM_8B)),
            (32.0, 12.0, True, (hardware.VLM_8B, hardware.VLM_8B)),
        ]
        for ram, vram, cuda, expected in cases:
            with self.subTest(ram=ram, vram=vram):
                self.assertEqual(
                    hardware._select_vlm_models(ram, vram, cuda), expected
                )


class MemoryStatusTests(unittest.TestCase):
    def test_status_reports_ram_and_vram(self) -> None:
        gpu = hardware._GpuInfo(
            name="NVIDIA Test GPU",
            vram_total_mb=8192,
            vram_free_mb=2048,
            cuda_available=True,
            source="nvidia-smi",
        )
        with (
            mock.patch.object(
                hardware, "_read_ram", return_value=(16.0, 8.0, "psutil", "")
            ),
            mock.patch.object(hardware, "_query_nvidia_smi", return_value=gpu),
        ):
            status = hardware.get_memory_status()

        self.assertEqual(status["ram_total_gb"], 16.0)
        self.assertEqual(status["ram_available_gb"], 8.0)
        self.assertEqual(status["ram_used_gb"], 8.0)
        self.assertEqual(status["ram_percent"], 50.0)
        self.assertEqual(status["vram_total_mb"], 8192)
        self.assertEqual(status["vram_free_mb"], 2048)
        self.assertEqual(status["vram_used_mb"], 6144)
        self.assertEqual(status["vram_percent"], 75.0)
        self.assertEqual(status["gpu_name"], "NVIDIA Test GPU")
        self.assertEqual(status["ram_source"], "psutil")
        self.assertEqual(status["vram_source"], "nvidia-smi")

    def test_status_safe_fallbacks_are_zero(self) -> None:
        with (
            mock.patch.object(
                hardware, "_read_ram", return_value=(0.0, 0.0, "unavailable", "x")
            ),
            mock.patch.object(
                hardware,
                "_query_nvidia_smi",
                return_value=hardware._GpuInfo(notes=["missing"]),
            ),
        ):
            status = hardware.get_memory_status()

        for key in (
            "ram_total_gb",
            "ram_available_gb",
            "ram_used_gb",
            "ram_percent",
            "vram_total_mb",
            "vram_free_mb",
            "vram_used_mb",
            "vram_percent",
        ):
            self.assertEqual(status[key], 0, key)
        self.assertEqual(status["gpu_name"], "")
        self.assertEqual(status["vram_source"], "unavailable")


class CanRunModelTests(unittest.TestCase):
    def test_enough_memory(self) -> None:
        ok, message = hardware.can_run_model(8.0, 4.0, make_hardware())
        self.assertTrue(ok)
        self.assertIn("достаточно", message.lower())

    def test_not_enough_ram(self) -> None:
        ok, message = hardware.can_run_model(32.0, 4.0, make_hardware())
        self.assertFalse(ok)
        self.assertIn("ОЗУ", message)

    def test_not_enough_vram(self) -> None:
        ok, message = hardware.can_run_model(8.0, 16.0, make_hardware())
        self.assertFalse(ok)
        self.assertIn("видеопамяти", message.lower())

    def test_no_gpu_blocks_vram_requirement(self) -> None:
        info = make_hardware(ram_gb=16.0, vram_mb=0, gpu_name="", cuda=False)
        ok, message = hardware.can_run_model(4.0, 2.0, info)
        self.assertFalse(ok)
        self.assertIn("Видеокарта", message)

    def test_zero_requirements_are_safe(self) -> None:
        ok, message = hardware.can_run_model(0, 0, make_hardware())
        self.assertTrue(ok)
        self.assertTrue(message)

    def test_unknown_ram_blocks_confirmation(self) -> None:
        info = HardwareInfo(ram_total_gb=0.0, vram_total_mb=8192)
        ok, message = hardware.can_run_model(4.0, 0.0, info)
        self.assertFalse(ok)
        self.assertIn("оперативной", message)

    def test_accepts_mapping(self) -> None:
        ok, _message = hardware.can_run_model(8.0, 4.0, make_hardware().to_dict())
        self.assertTrue(ok)


class ParserTests(unittest.TestCase):
    def test_nvidia_smi_csv_parser(self) -> None:
        text = (
            "NVIDIA GeForce RTX 3060, 12288, 8000, 551.23, 8.6\n"
            "NVIDIA GeForce GTX 1650, 4096, 3000, 551.23, 7.5\n"
        )
        rows = hardware._parse_nvidia_smi_csv(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(rows[0]["vram_total_mb"], 12288)
        self.assertEqual(rows[0]["vram_free_mb"], 8000)
        self.assertEqual(rows[0]["driver_version"], "551.23")
        self.assertEqual(rows[0]["compute_capability"], "8.6")

    def test_nvidia_smi_parser_skips_header_and_handles_units(self) -> None:
        text = (
            "name, memory.total [MiB], memory.free [MiB], driver_version\n"
            "NVIDIA Test, 4096 MiB, 1024 MiB, 551.00\n"
        )
        rows = hardware._parse_nvidia_smi_csv(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["vram_total_mb"], 4096)
        self.assertEqual(rows[0]["vram_free_mb"], 1024)

    def test_nvidia_smi_query_picks_largest_gpu(self) -> None:
        text = (
            "NVIDIA GeForce GTX 1650, 4096, 3000, 551.23, 7.5\n"
            "NVIDIA GeForce RTX 4090, 24576, 20000, 551.23, 8.9\n"
        )
        result = hardware._CommandResult(True, stdout=text)
        with (
            mock.patch.object(hardware, "_find_nvidia_smi", return_value="nvidia-smi"),
            mock.patch.object(hardware, "_run_capture", return_value=result) as run,
        ):
            gpu = hardware._query_nvidia_smi()
        self.assertEqual(gpu.name, "NVIDIA GeForce RTX 4090")
        self.assertEqual(gpu.vram_total_mb, 24576)
        self.assertEqual(gpu.vram_free_mb, 20000)
        self.assertTrue(gpu.cuda_available)
        self.assertEqual(gpu.compute_capability, "8.9")
        self.assertEqual(run.call_count, 1)
        self.assertIn("2", " ".join(gpu.notes))

    def test_nvidia_smi_retries_without_compute_capability(self) -> None:
        failure = hardware._CommandResult(
            False, stderr="Field 'compute_cap' is not a valid field", returncode=1
        )
        success = hardware._CommandResult(
            True, stdout="NVIDIA Test, 4096, 2048, 551.00\n"
        )
        with (
            mock.patch.object(hardware, "_find_nvidia_smi", return_value="nvidia-smi"),
            mock.patch.object(
                hardware, "_run_capture", side_effect=[failure, success]
            ) as run,
        ):
            gpu = hardware._query_nvidia_smi()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(gpu.name, "NVIDIA Test")
        self.assertEqual(gpu.compute_capability, "")

    def test_nvidia_smi_timeout_does_not_retry(self) -> None:
        timeout = hardware._CommandResult(
            False, stderr="timeout after 5 seconds", timed_out=True
        )
        with (
            mock.patch.object(hardware, "_find_nvidia_smi", return_value="nvidia-smi"),
            mock.patch.object(hardware, "_run_capture", return_value=timeout) as run,
        ):
            gpu = hardware._query_nvidia_smi()
        self.assertEqual(run.call_count, 1)
        self.assertEqual(gpu.name, "")
        self.assertTrue(gpu.notes)
        self.assertIn("5", gpu.notes[0])

    def test_wmi_json_parser_single_gpu(self) -> None:
        text = json.dumps(
            {
                "Name": "NVIDIA GeForce GTX 1650 SUPER",
                "AdapterRAM": 4293918720,
                "DriverVersion": "32.0.16.2140",
            }
        )
        rows = hardware._parse_wmi_gpu_json(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "NVIDIA GeForce GTX 1650 SUPER")
        self.assertEqual(rows[0]["vram_total_mb"], 4095)
        self.assertEqual(rows[0]["driver_version"], "32.0.16.2140")

    def test_wmi_json_parser_filters_basic_adapter_and_wraps_ram(self) -> None:
        text = json.dumps(
            [
                {
                    "Name": "Microsoft Basic Display Adapter",
                    "AdapterRAM": None,
                    "DriverVersion": "10.0",
                },
                {
                    "Name": "AMD Radeon Test",
                    "AdapterRAM": -1073741824,
                    "DriverVersion": "31.0",
                },
            ]
        )
        rows = hardware._parse_wmi_gpu_json(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "AMD Radeon Test")
        self.assertEqual(rows[0]["vram_total_mb"], 3072)

    def test_wmi_query_marks_nvidia_cuda_as_approximate(self) -> None:
        payload = json.dumps(
            {
                "Name": "NVIDIA GeForce GTX 1650 SUPER",
                "AdapterRAM": 4293918720,
                "DriverVersion": "32.0.16.2140",
            }
        )
        result = hardware._CommandResult(True, stdout=payload)
        with (
            mock.patch.object(hardware.os, "name", "nt"),
            mock.patch.object(hardware.shutil, "which", return_value="powershell.exe"),
            mock.patch.object(hardware, "_run_capture", return_value=result),
        ):
            gpu = hardware._query_wmi_gpu()
        self.assertEqual(gpu.name, "NVIDIA GeForce GTX 1650 SUPER")
        self.assertTrue(gpu.cuda_available)
        self.assertEqual(gpu.source, "wmi")
        self.assertTrue(any("приблизительно" in note for note in gpu.notes))


class SubprocessSafetyTests(unittest.TestCase):
    def test_run_capture_uses_list_args_timeout_and_no_shell(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["tool", "arg"], returncode=0, stdout=b"ok", stderr=b""
        )
        with mock.patch.object(
            hardware.subprocess, "run", return_value=completed
        ) as run:
            result = hardware._run_capture(["tool", "arg"], timeout=5)
        self.assertTrue(result.success)
        self.assertEqual(result.stdout, "ok")
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["tool", "arg"])
        self.assertFalse(kwargs["shell"])
        self.assertEqual(kwargs["timeout"], 5.0)
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["creationflags"], hardware._creation_flags())

    def test_run_capture_timeout_is_returned_not_raised(self) -> None:
        with mock.patch.object(
            hardware.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(["tool"], 1),
        ):
            result = hardware._run_capture(["tool"], timeout=1)
        self.assertFalse(result.success)
        self.assertTrue(result.timed_out)
        self.assertIn("timeout", result.stderr.lower())

    def test_run_capture_handles_missing_executable(self) -> None:
        with mock.patch.object(
            hardware.subprocess, "run", side_effect=FileNotFoundError("missing")
        ):
            result = hardware._run_capture(["missing"])
        self.assertFalse(result.success)
        self.assertFalse(result.timed_out)
        self.assertIn("missing", result.stderr.lower())

    def test_decode_output_handles_utf16_powershell(self) -> None:
        raw = "Привет, GPU".encode("utf-16")
        self.assertEqual(hardware._decode_output(raw), "Привет, GPU")


class SerializationTests(unittest.TestCase):
    def test_hardware_info_round_trip(self) -> None:
        info = make_hardware(ram_gb=24.0, vram_mb=12288)
        info.notes = ["first", "second"]
        payload = info.to_dict()
        restored = HardwareInfo.from_dict(payload)
        self.assertEqual(restored, info)
        self.assertIsNot(restored.notes, info.notes)

        encoded = json.loads(info.to_json())
        self.assertEqual(encoded["ram_total_gb"], 24.0)
        self.assertEqual(encoded["notes"], ["first", "second"])

    def test_detected_result_is_json_serializable(self) -> None:
        sample = make_hardware()
        with mock.patch.object(hardware, "_collect_hardware", return_value=sample):
            info = hardware.detect_hardware(force=True)
        payload = json.loads(json.dumps(info.to_dict(), ensure_ascii=False))
        restored = HardwareInfo.from_dict(payload)
        self.assertEqual(restored, info)


if __name__ == "__main__":
    unittest.main()



