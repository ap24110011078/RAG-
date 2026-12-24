"""Add structured document failure metadata fields (T072).

Revision ID: 0003_document_failure_metadata
Revises: 0002_evaluation_runs
Create Date: 2026-12-22 00:00:00 UTC
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0003_document_failure_metadata"
down_revision: Union[str, None] = "0002_evaluation_runs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column(
            "failure_metadata",
            sa.JSON(),
            nullable=True,
            comment="Structured safe processing failure metadata (no secrets/stack traces)",
        ),
    )
    op.add_column(
        "documents",
        sa.Column("failed_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("documents", "failed_at")
    op.drop_column("documents", "failure_metadata")
