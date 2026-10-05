"""
analytics/__init__.py
─────────────────────
Analytics API package — exposes the FastAPI router for mounting in main.py.
"""

from analytics.routes import router

__all__ = ["router"]
