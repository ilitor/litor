import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import re
from pathlib import Path

SCHEMA_VERSION = 1

PRODUCT_VERSION = "0.2.17"

