"""StorageIQ - AI-powered intelligent storage optimizer for Linux.

The package is layered so that each piece is usable on its own:

    storageiq.core   filesystem work: walking, hashing, trash, reflink, archive
    storageiq.ai     the models: staleness, cold prediction, forecast, advisor
    storageiq.api    FastAPI service + the zero-build dashboard it serves
    storageiq.cli    the terminal interface

Nothing in `core` imports from `ai`, and nothing in either imports from `api`.
That is what lets the CLI run a full analysis with no server, and the test
suite exercise the filesystem layer without touching a model.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
