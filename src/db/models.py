from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Index,
    Numeric,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Uuid

from src.db.database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    __table_args__ = (
        CheckConstraint("tx_amount > 0", name="ck_transactions_amount_positive"),
        Index(
            "ix_transactions_customer_datetime",
            "customer_id",
            "tx_datetime",
        ),
        Index(
            "ix_transactions_terminal_datetime",
            "terminal_id",
            "tx_datetime",
        ),
    )

    transaction_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
    )

    customer_id: Mapped[int] = mapped_column(nullable=False)
    terminal_id: Mapped[int] = mapped_column(nullable=False)

    tx_amount: Mapped[Decimal] = mapped_column(
        Numeric(18, 2),
        nullable=False,
    )

    tx_datetime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )