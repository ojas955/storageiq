"""Filesystem-facing layer: walking, hashing, trash, reflink, archiving.

Nothing here imports from `storageiq.ai` or `storageiq.api`. The dependency
arrow points one way so that the destructive-action code can be tested without
a model anywhere near it.
"""
