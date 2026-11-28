"""Existing API tests run without the dashboard login; test_auth.py turns it on explicitly."""
import os

os.environ.setdefault("DASHBOARD_AUTH_ENABLED", "0")
