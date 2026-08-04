"""PageIQ — page-level document classification and tagging.

A classification and tagging layer that sits alongside the NYCFPF migration
pipeline. It ingests PDF blobs, classifies each page by document type, segments
pages into document instances, tags them with migration-ready metadata, scores
confidence, and routes uncertain/sensitive pages to human review. It tags and
hands off; it does not store documents.

See docs/context/ for the full build specification.
"""

__version__ = "0.1.0"
