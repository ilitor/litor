import json
import math
import re
import threading
from collections import OrderedDict

_CACHE_MIN = 64
_CACHE_MAX = 4
_lock = threading.Lock()

def normalize(value, vocab_size=None):
    return dict(_entry(value, vocab_size)[0])

