from __future__ import annotations

import pytest

from app.api.dependencies import validate_file_upload
from app.core.exceptions import FileValidationError
from app.core.security import hash_password


def test_hash_password_rejects_overlong_password() -> None:
    with pytest.raises(ValueError):
        hash_password("a" * 129)


def test_validate_file_upload_rejects_pathlike_filename() -> None:
    with pytest.raises(FileValidationError):
        validate_file_upload("../secret.pdf", content_type="application/pdf", file_size_bytes=10)


def test_validate_file_upload_rejects_long_filename() -> None:
    with pytest.raises(FileValidationError):
        validate_file_upload("a" * 300 + ".pdf", content_type="application/pdf", file_size_bytes=10)
