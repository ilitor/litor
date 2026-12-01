from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import ssl
import sys

mode: str | None = None

def install() -> str:
    global mode
    if mode is not None:
        return mode
    try:
        from litor_ctl import sysinfo
        sysinfo.block_wmi()
    except Exception:
        pass
    try:
        import truststore
        truststore.inject_into_ssl()
        mode = "truststore"
        return mode
    except Exception:
        pass
    try:
        import certifi
        bundle = certifi.where()
        ssl._create_default_https_context = lambda *a, **k: ssl.create_default_context(cafile=bundle)
        mode = "certifi"
    except Exception:
        mode = "default"
    return mode

def is_certificate_error(exc: BaseException | None) -> bool:
    seen = 0
    while exc is not None and seen < 6:
        if isinstance(exc, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(exc):
            return True
        exc = getattr(exc, "reason", None) if isinstance(getattr(exc, "reason", None), BaseException) else (exc.__cause__ or exc.__context__)
        seen += 1
    return False

TRY = ("Things to try, in this order: 1) check that the date and time of this PC are right; 2) in your antivirus or security suite, switch off "
       "'HTTPS scanning' / 'web shield' for Litor, or add Litor and its Python to its exceptions, then try again; 3) if you use a company "
       "or school network or proxy, ask the person who runs it to trust the download addresses, or try another network (a phone hotspot "
       "is enough to tell); 4) run Windows Update, which refreshes the certificates the PC trusts. Litor will not skip the check: "
       "an unchecked download could be a different file.")

def explain(host: str | None = None) -> str:
    where = f"the server {host}" if host else "the download server"
    return (f"Litor could not confirm that it is really talking to {where}: its security certificate was not accepted. "
            "Something between this PC and the internet is probably intercepting secure (HTTPS) connections, most often antivirus "
            "web scanning or a company or school proxy. " + TRY)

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
