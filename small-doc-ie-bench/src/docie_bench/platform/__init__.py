"""ADBI platform v2: product-line APIs layered on the inference core.

Each product owns a subpackage (``documents``, ``security``, ``workflows``);
every route module there exposes one ``router`` that ``platform.router``
mounts. Existing ``/v1/extract/*``, ``/v1/embeddings`` etc. stay where they are.
"""
