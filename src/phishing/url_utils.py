import hashlib
import ipaddress
import re
from urllib.parse import urlsplit

import idna
import tldextract

PSL = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    fallback_to_snapshot=True,
    include_psl_private_domains=True,
)

SCHEME_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_url(value):
    if not isinstance(value, str):
        raise ValueError("invalid_url_type")

    raw = value
    url = raw.strip()

    if not url:
        raise ValueError("empty_url")

    if any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError("control_character")

    if any(char.isspace() for char in url):
        raise ValueError("internal_whitespace")

    scheme_missing = not bool(SCHEME_PATTERN.match(url))

    if url.startswith("//"):
        candidate = "http:" + url

    elif scheme_missing:
        candidate = "http://" + url

    else:
        candidate = url

    parsed = urlsplit(candidate)

    scheme = parsed.scheme.lower()

    if scheme not in {"http", "https"}:
        raise ValueError("unsupported_scheme")

    if not parsed.hostname:
        raise ValueError("missing_hostname")

    # Validate the port without removing it.
    _ = parsed.port

    host = parsed.hostname.lower()

    try:
        ip = ipaddress.ip_address(host)
        hostname = str(ip)
        is_ip = True

    except ValueError:
        hostname = idna.encode(host, uts46=True).decode("ascii").lower()

        is_ip = False

    lookup_host = hostname.rstrip(".")

    if is_ip:
        registered_domain = ""
        public_suffix = ""
        subdomain = ""

    else:
        extracted = PSL(lookup_host)

        public_suffix = extracted.suffix
        subdomain = extracted.subdomain

        registered_domain = (
            f"{extracted.domain}.{extracted.suffix}"
            if extracted.domain and extracted.suffix
            else ""
        )

    # Preserve user information and explicit port.
    userinfo, separator, authority = parsed.netloc.rpartition("@")

    if not separator:
        authority = parsed.netloc

    port_suffix = ""

    if authority.startswith("["):
        closing = authority.index("]")
        port_suffix = authority[closing + 1 :]

    elif ":" in authority:
        port_suffix = ":" + authority.rsplit(":", 1)[1]

    normalized_host = hostname

    if ":" in hostname:
        normalized_host = f"[{hostname}]"

    netloc = (userinfo + "@" if separator else "") + normalized_host + port_suffix

    # Preserve path, query and fragment exactly.
    authority_start = candidate.index("://") + 3
    tail_start = authority_start + len(parsed.netloc)
    tail = candidate[tail_start:]

    if scheme_missing:
        prefix = "//" if url.startswith("//") else ""
    else:
        prefix = scheme + "://"

    normalized = prefix + netloc + tail

    return {
        "url_raw": raw,
        "url_normalized": normalized,
        "url_hash": sha256_text(normalized),
        "hostname": hostname,
        "registered_domain": registered_domain,
        "public_suffix": public_suffix,
        "subdomain": subdomain,
        "domain_group": registered_domain or lookup_host,
        "scheme_missing": scheme_missing,
    }
