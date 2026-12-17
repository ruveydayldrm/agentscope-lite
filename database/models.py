"""SQLAlchemy ORM models: executions, spans (hierarchical) and evaluations."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Execution(Base):
    """One end-to-end agent run (the root of a trace)."""

    __tablename__ = "executions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    agent_name: Mapped[str] = mapped_column(String(100), index=True)
    user_input: Mapped[str] = mapped_column(Text)
    agent_output: Mapped[Optional[str]] = mapped_column(Text)
    start_time: Mapped[datetime] = mapped_column(DateTime, index=True)
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime)
    duration_ms: Mapped[Optional[float]] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16), index=True)  # success | error
    mode: Mapped[str] = mapped_column(String(16), default="live")  # live | mock | no_llm
    agent_version: Mapped[Optional[str]] = mapped_column(String(32), index=True)
    prompt_version: Mapped[Optional[str]] = mapped_column(String(32), index=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(100))
    input_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    output_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    estimated_cost: Mapped[Optional[float]] = mapped_column(Float)
    error: Mapped[Optional[str]] = mapped_column(Text)

    spans: Mapped[list["Span"]] = relationship(
        back_populates="execution", cascade="all, delete-orphan", order_by="Span.start_time"
    )
    evaluations: Mapped[list["Evaluation"]] = relationship(
        back_populates="execution", cascade="all, delete-orphan"
    )


class Span(Base):
    """A timed operation inside an execution (LLM call, tool call, ...)."""

    __tablename__ = "spans"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    execution_id: Mapped[str] = mapped_column(ForeignKey("executions.id", ondelete="CASCADE"), index=True)
    parent_id: Mapped[Optional[str]] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(32))  # router | llm | tool | response | custom
    start_time: Mapped[datetime] = mapped_column(DateTime)
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime)
    duration_ms: Mapped[Optional[float]] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    error: Mapped[Optional[str]] = mapped_column(Text)
    input: Mapped[Optional[str]] = mapped_column(Text)  # redacted + truncated
    output: Mapped[Optional[str]] = mapped_column(Text)  # redacted + truncated
    model_name: Mapped[Optional[str]] = mapped_column(String(100))
    input_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    output_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    estimated_cost: Mapped[Optional[float]] = mapped_column(Float)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    execution: Mapped[Execution] = relationship(back_populates="spans")


class Evaluation(Base):
    """A score attached to an execution. `kind` separates deterministic vs LLM-judge."""

    __tablename__ = "evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    execution_id: Mapped[str] = mapped_column(ForeignKey("executions.id", ondelete="CASCADE"), index=True)
    evaluator: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(16))  # deterministic | llm_judge
    score: Mapped[float] = mapped_column(Float)
    passed: Mapped[bool] = mapped_column(Boolean)
    reasoning: Mapped[Optional[str]] = mapped_column(Text)  # LLM judge only
    judge_model: Mapped[Optional[str]] = mapped_column(String(100))  # LLM judge only
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime)

    execution: Mapped[Execution] = relationship(back_populates="evaluations")


class ModelPrice(Base):
    """User-maintained price list. Source and date are stored so costs stay auditable."""

    __tablename__ = "model_prices"

    model: Mapped[str] = mapped_column(String(100), primary_key=True)
    input_per_million: Mapped[float] = mapped_column(Float)
    output_per_million: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(300))
    price_as_of: Mapped[Optional[str]] = mapped_column(String(32))  # date the price was published/checked
    updated_at: Mapped[datetime] = mapped_column(DateTime)
