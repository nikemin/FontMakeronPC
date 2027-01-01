"""Custom exception hierarchy for the MyFontMaker pipeline."""

from __future__ import annotations

from typing import Any


class MyFontMakerError(Exception):
    """Base exception for all pipeline errors with HTTP status metadata."""

    code: str = "INTERNAL_ERROR"
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.code,
            "message": self.message,
            "details": self.details,
        }


class InvalidImageError(MyFontMakerError):
    code = "INVALID_IMAGE"
    status_code = 400


class LowResolutionError(MyFontMakerError):
    code = "LOW_RESOLUTION"
    status_code = 400


class MarkerDetectionError(MyFontMakerError):
    code = "MARKER_DETECTION_FAILED"
    status_code = 422


class EmptySheetError(MyFontMakerError):
    code = "EMPTY_SHEET"
    status_code = 422


class TemplateError(MyFontMakerError):
    code = "TEMPLATE_ERROR"
    status_code = 400


class FontBuildError(MyFontMakerError):
    code = "FONT_BUILD_FAILED"
    status_code = 500
