from __future__ import annotations

import json
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Iterator, Protocol
from litor_ctl import engine_component
from litor_ctl import reader_room
from litor_ctl import gpu_roles

from server.server_parts.base import ENGINE_SILENCE_S

_echoing: set[str] = set()

_engine_texts: dict = {}

