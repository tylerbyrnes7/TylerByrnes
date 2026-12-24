"""SQLAlchemy declarative base for all application database models."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Common base class for all SQLAlchemy ORM models."""
