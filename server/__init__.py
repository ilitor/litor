import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None
