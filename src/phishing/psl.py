"""Offline PSL backend. Prefer tldextract; libpsl is an explicit Linux fallback."""
from types import SimpleNamespace
try:
    import tldextract
except ImportError:
    import ctypes as c
    import ctypes.util
    lib = c.CDLL(ctypes.util.find_library('psl') or 'libpsl.so.5')
    lib.psl_builtin.restype = c.c_void_p
    lib.psl_is_public_suffix2.argtypes = [c.c_void_p, c.c_char_p, c.c_int]
    lib.psl_is_public_suffix2.restype = c.c_int
    ctx = lib.psl_builtin()
    BACKEND = 'libpsl-builtin'

    def PSL(host):
        parts = host.split('.')
        for i in range(len(parts)):
            suffix = '.'.join(parts[i:])
            if lib.psl_is_public_suffix2(ctx, suffix.encode(), 7):
                return SimpleNamespace(suffix=suffix, domain=parts[i - 1] if i else '', subdomain='.'.join(parts[:max(i - 1, 0)]))
        return SimpleNamespace(suffix='', domain=parts[-1], subdomain='.'.join(parts[:-1]))
else:
    BACKEND = 'tldextract-offline-snapshot'
    PSL = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, fallback_to_snapshot=True, include_psl_private_domains=True)
