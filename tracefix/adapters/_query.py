"""Per-case queries for the adapters that reuse the native inference paths in `backbones/`.

Those paths read a module-level QUERY at call time (default "the abnormal region"). The query is set on the module
for the duration of one call and restored afterwards; with no query the native path runs unchanged.
"""
import contextlib


@contextlib.contextmanager
def using(module, query):
    old = module.QUERY
    module.QUERY = old if query is None else query
    try:
        yield module.QUERY
    finally:
        module.QUERY = old
