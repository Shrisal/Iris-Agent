"""Commit-pinned plugin manager, manifest parser, and 26 built-in lazy plugins."""

from harness.plugins.builtin_catalog import BUILTIN_PLUGINS
from harness.plugins.manager import PluginManager
from harness.plugins.manifest import PluginManifest, compute_dir_sha256, load_plugin_manifest

__all__ = [
    "BUILTIN_PLUGINS",
    "PluginManager",
    "PluginManifest",
    "compute_dir_sha256",
    "load_plugin_manifest",
]
