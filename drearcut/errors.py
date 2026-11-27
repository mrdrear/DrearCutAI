"""User-facing exception hierarchy.

Raw tracebacks stay in logs; the UI displays ``user_message`` plus a short
diagnostic and a hint about what can be done next.
"""

from __future__ import annotations


class DrearCutError(Exception):
    """Base class for errors that can be presented safely to the user."""

    title = "Ошибка DrearCut AI"
    user_message = "Не удалось выполнить операцию."

    def __init__(self, message: str = "", *, hint: str = "", details: str = ""):
        super().__init__(message or self.user_message)
        self.message = message or self.user_message
        self.hint = hint
        self.details = details


class MediaError(DrearCutError):
    title = "Проблема с видео"
    user_message = "Не удалось открыть или обработать видеофайл."


class LinkImportError(DrearCutError):
    title = "Не удалось скачать видео по ссылке"
    user_message = "Сервис не отдал видео по этой ссылке."
    hint = (
        "Проверьте, что ссылка открывается в браузере и ведёт на отдельное видео. "
        "Некоторые ролики доступны только после входа в аккаунт."
    )


class FFmpegNotFoundError(DrearCutError):
    title = "FFmpeg не найден"
    user_message = "Встроенный компонент FFmpeg отсутствует."
    hint = "Откройте «Настройки → AI и модели» и установите компоненты DrearCut."


class TranscriptionError(DrearCutError):
    title = "Ошибка распознавания речи"
    user_message = "Не удалось расшифровать аудио."


class ModelNotInstalledError(DrearCutError):
    title = "Модель не установлена"
    user_message = "Для этого действия нужна локальная AI-модель."
    hint = "Установите её в разделе «Настройки → AI и модели»."


class ModelDownloadError(DrearCutError):
    title = "Ошибка загрузки модели"
    user_message = "Не удалось скачать или проверить AI-модель."


class LlamaRuntimeError(DrearCutError):
    title = "AI-движок недоступен"
    user_message = "Локальный AI-движок не запустился."
    hint = "Проверьте свободную память и компоненты в настройках."


class OutOfMemoryError(DrearCutError):
    title = "Недостаточно памяти"
    user_message = "Не хватает оперативной или видеопамяти для выбранной модели."
    hint = "Выберите более лёгкую модель или CPU-режим."


class ExportError(DrearCutError):
    title = "Ошибка экспорта"
    user_message = "Не удалось создать видео."


class ProjectError(DrearCutError):
    title = "Ошибка проекта"
    user_message = "Не удалось сохранить или открыть проект."


class CancelledError(DrearCutError):
    title = "Операция отменена"
    user_message = "Операция отменена."


def friendly_error(exc: BaseException) -> tuple[str, str, str]:
    """Return ``(title, message, hint)`` suitable for a message box."""
    if isinstance(exc, DrearCutError):
        return exc.title, exc.message, exc.hint
    import errno

    text = str(exc) or exc.__class__.__name__
    if isinstance(exc, MemoryError) or "out of memory" in text.lower():
        return (
            "Недостаточно памяти",
            "Не хватает памяти для операции.",
            "Закройте другие приложения и выберите облегчённую модель.",
        )
    if isinstance(exc, FileNotFoundError):
        return (
            "Файл не найден",
            text,
            "Проверьте путь к файлу. Возможно, он был перемещён.",
        )
    if isinstance(exc, PermissionError) or getattr(exc, "errno", None) == errno.EACCES:
        return (
            "Нет доступа",
            "Windows не разрешил доступ к файлу или папке.",
            "Выберите другую папку или закройте программу, использующую файл.",
        )
    return (
        "Что-то пошло не так",
        "Операция не завершена. Технические детали сохранены в журнале.",
        "Попробуйте ещё раз или откройте журнал в настройках.",
    )
