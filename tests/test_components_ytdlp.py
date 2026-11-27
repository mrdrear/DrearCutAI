"""Managed yt-dlp component: discovery, install, version and removal."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from drearcut.core.components import ComponentManager


class YtDlpComponentTest(unittest.TestCase):
    def test_install_version_and_remove(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = ComponentManager(root=root)

            def fake_download(url, target, **kwargs):
                Path(target).write_bytes(b"fake-yt-dlp")

            with patch("drearcut.core.components.download_file", side_effect=fake_download):
                with patch(
                    "drearcut.core.components._run_version",
                    return_value="2026.11.23\n",
                ):
                    installed = manager.install_ytdlp()

            self.assertEqual(installed, root / "yt-dlp" / "yt-dlp.exe")
            self.assertTrue(installed.is_file())
            self.assertEqual(manager.ytdlp_path(), installed.resolve())
            self.assertEqual(manager.ytdlp_version(), "2026.11.23")
            self.assertTrue(manager.ytdlp_ready())

            status = manager.status()
            self.assertTrue(status["ytdlp"]["installed"])
            self.assertEqual(status["ytdlp"]["version"], "2026.11.23")

            manager.remove_component("ytdlp")
            self.assertFalse(installed.exists())
            self.assertIsNone(manager.ytdlp_path())

    def test_environment_override_is_used(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fake = root / "custom" / "yt-dlp.exe"
            fake.parent.mkdir()
            fake.write_bytes(b"exe")
            with patch.dict("os.environ", {"DREARCUT_YTDLP": str(fake)}):
                manager = ComponentManager(root=root / "managed")
                self.assertEqual(manager.ytdlp_path(), fake.resolve())

    def test_missing_component_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict("os.environ", {"DREARCUT_YTDLP": ""}):
                manager = ComponentManager(root=Path(folder))
                self.assertIsNone(manager.ytdlp_path())
                self.assertEqual(manager.ytdlp_version(), "")
                self.assertFalse(manager.ytdlp_ready())


if __name__ == "__main__":
    unittest.main()
