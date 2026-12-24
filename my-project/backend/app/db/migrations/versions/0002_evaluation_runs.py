"""Add evaluation_runs table for persisted evaluation metrics (T070).

Revision ID: 0002_evaluation_runs
Revises: 0001_initial_schema
Create Date: 2026-12-22 00:00:00 UTC
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0002_evaluation_runs"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "evaluation_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("evaluation_case_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "case_name",
            sa.String(256),
            nullable=False,
            comment="Stable case identifier captured at run time",
        ),
        sa.Column(
            "status",
            sa.String(16),
            nullable=False,
            comment="PASSED | FAILED | ERROR",
        ),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column(
            "metrics",
            sa.JSON(),
            nullable=True,
            comment="Retrieval/answer quality metric values for this run",
        ),
        sa.Column(
            "details",
            sa.JSON(),
            nullable=True,
            comment="Structured run details (answer, citations, errors, diagnostics)",
        ),
        sa.ForeignKeyConstraint(
            ["evaluation_case_id"], ["evaluation_cases.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evaluation_runs_id", "evaluation_runs", ["id"])
    op.create_index(
        "ix_evaluation_runs_evaluation_case_id",
        "evaluation_runs",
        ["evaluation_case_id"],
    )
    op.create_index("ix_evaluation_runs_case_name", "evaluation_runs", ["case_name"])
    op.create_index(
        "ix_evaluation_runs_case_created",
        "evaluation_runs",
        ["evaluation_case_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_evaluation_runs_case_created", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_case_name", table_name="evaluation_runs")
    op.drop_index(
        "ix_evaluation_runs_evaluation_case_id", table_name="evaluation_runs"
    )
    op.drop_index("ix_evaluation_runs_id", table_name="evaluation_runs")
    op.drop_table("evaluation_runs")
