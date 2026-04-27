#!/usr/bin/env python3
"""
Future production entrypoint for the refactored router-ollama project.

This file is intentionally minimal so the application can move behind a stable
entrypoint while implementation details are refactored within `app/`.
"""

from app.main import app

__all__ = ["app"]

