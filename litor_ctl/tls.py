from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import ssl
import sys

mode: str | None = None

def is_certificate_error(exc: BaseException | None) -> bool:
    seen = 0
    while exc is not None and seen < 6:
        if isinstance(exc, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(exc):
            return True
        exc = getattr(exc, "reason", None) if isinstance(getattr(exc, "reason", None), BaseException) else (exc.__cause__ or exc.__context__)
        seen += 1
    return False

class CertificateProblem(OSError):

    def __init__(self, host: str | None = None):
        super().__init__(explain(host))
        self.host = host

def host_of(url: str) -> str | None:
    try:
        return url.split("/")[2]
    except IndexError:
        return None

if __name__ == "__main__":
    print(install(), sys.version.split()[0])
