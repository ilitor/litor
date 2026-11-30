from __future__ import annotations

import collections
import ctypes
import os
from litor_ctl import sysinfo
import re
import struct
import subprocess
import sys
import threading
HISTORY = 60

PCIE_KB_S_MAX = 150 << 20

SYSFS = "/sys"

def amd_device_dir(index, sysfs=None):
    base = os.path.join(sysfs or SYSFS, "class", "kfd", "kfd", "topology", "nodes")
    try:
        nodes = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        return None
    gpus = []
    for n in nodes:
        try:
            with open(os.path.join(base, n, "properties"), encoding="utf-8") as f:
                props = dict(line.strip().partition(" ")[::2] for line in f if line.strip())
            if int(props.get("gfx_target_version") or 0) == 0 or int(props.get("simd_count") or 0) == 0:
                continue
            gpus.append(props)
        except (OSError, ValueError):
            continue
    if not 0 <= index < len(gpus) or not gpus[index].get("drm_render_minor"):
        return None
    dev = os.path.join(sysfs or SYSFS, "class", "drm", "renderD" + gpus[index]["drm_render_minor"].strip(), "device")
    return dev if os.path.isdir(dev) else None

class _Amd:

    def __init__(self, index=0, sysfs=None):
        self.dev = amd_device_dir(index, sysfs)
        self.hwmon = None
        if self.dev:
            try:
                hw = sorted(os.listdir(os.path.join(self.dev, "hwmon")))
                self.hwmon = os.path.join(self.dev, "hwmon", hw[0]) if hw else None
            except OSError:
                pass

    def ok(self):
        return self.dev is not None

    @staticmethod
    def _int(path):
        try:
            with open(path, encoding="utf-8") as f:
                return int(f.read().strip())
        except (OSError, ValueError, TypeError):
            return None

    def name(self):
        try:
            with open(os.path.join(self.dev, "product_name"), encoding="utf-8") as f:
                return f.read().strip() or "AMD Radeon"
        except (OSError, TypeError):
            return "AMD Radeon"

    @staticmethod
    def _gen(text):
        try:
            return {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}[float(str(text).split()[0])]
        except (ValueError, TypeError, IndexError, KeyError):
            return None

    @staticmethod
    def _bdf(s):
        return (len(s) == 12 and s[4] == ":" and s[7] == ":" and s[10] == "." and s[11] in "01234567"
                and all(c in "0123456789abcdef" for c in s[0:4] + s[5:7] + s[8:10]))

    @staticmethod
    def _read(d, name):
        try:
            with open(os.path.join(d, name), encoding="utf-8") as f:
                return f.read().strip()
        except (OSError, TypeError):
            return None

    def _hops(self):
        out, prefix = [], []
        for part in os.path.realpath(self.dev or "").split("/"):
            prefix.append(part)
            if self._bdf(part):
                out.append("/".join(prefix))
        return out

    def link(self):
        hops = self._hops()
        gens, widths, read = [], [], 0
        for d in hops:
            g = self._gen(_Amd._read(d, "max_link_speed"))
            w = self._int(os.path.join(d, "max_link_width"))
            read += 1 if (g is not None or w is not None) else 0
            if g:
                gens.append(g)
            if w:
                widths.append(w)
        own = self.dev or ""
        own_gen = self._gen(_Amd._read(own, "current_link_speed"))
        whole = bool(hops) and read == len(hops)
        gen = min(gens) if (whole and gens) else own_gen
        width = min(widths) if (whole and widths) else self._int(os.path.join(own, "current_link_width"))

        cap = self._int(os.path.join(own, "max_link_width")) if own else None
        if cap is None and hops:
            cap = self._int(os.path.join(hops[-1], "max_link_width"))
        return {"pcie_gen": gen, "pcie_gen_max": gen, "pcie_own_gen": own_gen, "pcie_width": width,
                "pcie_width_max": cap, "pcie_path": "%d/%d" % (read, len(hops))}

    def read(self):
        own = self.dev or ""
        out = {"util": self._int(os.path.join(own, "gpu_busy_percent")),
               "mem_used": self._int(os.path.join(own, "mem_info_vram_used")),
               "mem_total": self._int(os.path.join(own, "mem_info_vram_total"))}
        if self.hwmon:
            t = self._int(os.path.join(self.hwmon, "temp1_input"))
            out["temp"] = t / 1000.0 if t is not None else None
            p = self._int(os.path.join(self.hwmon, "power1_average"))
            if p is None:
                p = self._int(os.path.join(self.hwmon, "power1_input"))
            out["power"] = p / 1e6 if p is not None else None
            cap = self._int(os.path.join(self.hwmon, "power1_cap"))
            out["power_limit"] = cap / 1e6 if cap is not None else None
        out.update(self.link())
        return out

class _AdlSensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]

class _Adl:

    class AdapterInfo(ctypes.Structure):
        _fields_ = [("Size", ctypes.c_int), ("AdapterIndex", ctypes.c_int),
                    ("UDID", ctypes.c_char * 256), ("BusNumber", ctypes.c_int),
                    ("DeviceNumber", ctypes.c_int), ("FunctionNumber", ctypes.c_int),
                    ("VendorID", ctypes.c_int), ("AdapterName", ctypes.c_char * 256),
                    ("DisplayName", ctypes.c_char * 256), ("Present", ctypes.c_int),
                    ("Exist", ctypes.c_int), ("DriverPath", ctypes.c_char * 256),
                    ("DriverPathExt", ctypes.c_char * 256), ("PNPString", ctypes.c_char * 256),
                    ("OSDisplayIndex", ctypes.c_int)]

    class MemInfoX4(ctypes.Structure):
        _fields_ = [("iMemorySize", ctypes.c_longlong), ("strMemoryType", ctypes.c_char * 256),
                    ("iMemoryBandwidth", ctypes.c_longlong), ("iHyperMemorySize", ctypes.c_longlong),
                    ("iInvisibleMemorySize", ctypes.c_longlong), ("iVisibleMemorySize", ctypes.c_longlong),
                    ("iVramVendorRevId", ctypes.c_longlong), ("iMemoryBandwidthX2", ctypes.c_longlong),
                    ("iMemoryBitRateX2", ctypes.c_longlong)]

    class PmLogSupport(ctypes.Structure):
        _fields_ = [("usSensors", ctypes.c_ushort * 256), ("iReserved", ctypes.c_int * 16)]

    class PmLogStartInput(ctypes.Structure):
        _fields_ = [("usSensors", ctypes.c_ushort * 256), ("ulSampleRate", ctypes.c_uint),
                    ("iReserved", ctypes.c_int * 15)]

    class PmLogStartOutput(ctypes.Structure):
        _fields_ = [("pLoggingAddress", ctypes.c_void_p)]

    class PmLogDataOutput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_int), ("sensors", _AdlSensor * 256)]

    S_EDGE, S_MEM, S_ASIC_POWER, S_ACTIVITY_GFX, S_ACTIVITY_MEM = 8, 9, 23, 19, 20
    S_GFX_POWER, S_BUS_SPEED, S_BUS_LANES, S_TOTAL_POWERLIMIT = 30, 40, 41, 47
    S_BOARD_POWER = 73

    S_TEMPS = (8, 28, 27, 29, 9)

    def _alloc(self, size):

        p = self.crt.malloc(size) if size else None
        return ctypes.cast(p, ctypes.c_void_p).value if p else None

    def __init__(self):
        self.lib = None
        if os.name != "nt" or sys.platform != "win32":
            return
        try:
            self.lib = ctypes.CDLL("atiadlxx.dll")

            try:
                self.crt = ctypes.CDLL("ucrtbase.dll")
            except OSError:
                self.crt = ctypes.CDLL(None)
            self.crt.malloc.restype = ctypes.c_void_p
            self.crt.malloc.argtypes = [ctypes.c_size_t]
            self.ALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(self._alloc)
        except (OSError, TypeError, ValueError, AttributeError, ImportError):
            self.lib = None

def _adl_cards(buf, count):
    disc, integ, seen = [], [], set()
    for i in range(count):
        nm = buf[i].AdapterName
        if not nm or not (buf[i].Present or buf[i].Exist):
            continue
        udid = buf[i].UDID or b""
        if buf[i].VendorID not in (0x1002, 1002) and b"VEN_1002" not in udid.upper():
            continue
        dev = udid.split(b"DEV_", 1)[1].split(b"&", 1)[0] if b"DEV_" in udid else None
        key = dev or nm
        if key in seen:
            continue
        seen.add(key)
        row = (i, dev.decode(errors="replace").upper() if dev else None, nm.decode(errors="replace").strip())
        (integ if b"Graphics" in nm else disc).append(row)
    return [r + (False,) for r in disc] or [r + (True,) for r in integ]

class _AmdWin:

    STALL_LIMIT = 60

    def __init__(self, index=0):
        self.adl = _Adl()
        self.lib = self.adl.lib
        self.ctx = None
        self.adapter = None
        self.card_count = 0
        self.dev_code = None
        self.display_name = None
        self.integrated = False
        self.device = ctypes.c_uint(0)
        self.data = None
        self._stall = 0
        self._sig = None
        if self.lib is not None:
            try:
                self._setup(index)
            except Exception:
                self.adapter = None

    def _call(self, fn_name, *args):
        try:
            return getattr(self.lib, fn_name)(*args)
        except (AttributeError, OSError, ctypes.ArgumentError):
            return None

    def _setup(self, index):
        ctx = ctypes.c_void_p()
        if self._call("ADL2_Main_Control_Create", self.adl.ALLOC, 1, ctypes.byref(ctx)) != 0:
            return
        self.ctx = ctx
        n = ctypes.c_int(0)
        if self._call("ADL2_Adapter_NumberOfAdapters_Get", ctx, ctypes.byref(n)) != 0:
            return
        count = max(1, min(n.value, 40))
        buf = (self.adl.AdapterInfo * count)()
        if self._call("ADL2_Adapter_AdapterInfo_Get", ctx, ctypes.cast(buf, ctypes.c_void_p), ctypes.sizeof(buf)) != 0:
            return
        cards = _adl_cards(buf, count)
        self.card_count = len(cards)
        pick = _pick_card([c[2] for c in cards], index, [c["name"] for c in windows_amd_cards()])
        if pick is None:
            return
        self.adapter, self.dev_code, self.display_name, self.integrated = cards[pick]

        self._start_pmlog()

    def ok(self):
        return self.lib is not None and self.adapter is not None

    def name(self):
        return (self.display_name or "AMD Radeon") if self.ok() else "AMD Radeon"

    def _read_pmlog(self):
        if self.data is None:
            self.data = self.adl.PmLogDataOutput()
        if self._call("ADL2_New_QueryPMLogData_Get", self.ctx, ctypes.c_int(self.adapter), ctypes.byref(self.data)) != 0:
            return None
        return self.data

    def _start_pmlog(self):
        if not self.ok() or self.device.value:
            return
        if self._call("ADL2_Device_PMLog_Device_Create", self.ctx, ctypes.c_int(self.adapter), ctypes.byref(self.device)) != 0:
            return
        sup = self.adl.PmLogSupport()
        if self._call("ADL2_Adapter_PMLog_Support_Get", self.ctx, ctypes.c_int(self.adapter), ctypes.byref(sup)) != 0:
            self._destroy_device()
            return
        inp = self.adl.PmLogStartInput()
        for k in range(256):
            inp.usSensors[k] = sup.usSensors[k]
        inp.ulSampleRate = 1000
        out = self.adl.PmLogStartOutput()
        if self._call("ADL2_Adapter_PMLog_Start", self.ctx, ctypes.c_int(self.adapter), ctypes.byref(inp), ctypes.byref(out),
                      self.device) != 0:
            self._destroy_device()

    def _destroy_device(self):
        if self.device.value and self.ctx is not None and self.adapter is not None:
            self._call("ADL2_Device_PMLog_Device_Destroy", self.ctx, ctypes.c_int(self.adapter), self.device)
        self.device = ctypes.c_uint(0)

    def _restart_pmlog(self):
        if self.device.value and self.adapter is not None:
            self._call("ADL2_Adapter_PMLog_Stop", self.ctx, ctypes.c_int(self.adapter), self.device)
        self._destroy_device()
        self._start_pmlog()

    def _watch_stall(self, out):
        sig = (out.get("util"), out.get("power"))
        if sig == self._sig and sig != (None, None):
            self._stall += 1
        else:
            self._stall = 1
        self._sig = sig
        if self._stall >= self.STALL_LIMIT:
            self._restart_pmlog()
            self._stall = 0

    def close(self):
        if self.ctx is not None:
            self._destroy_device()
            self._call("ADL2_Main_Control_Destroy", self.ctx)
            self.ctx = None
        self.adapter = None
        self.card_count = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def read(self):
        out = {}
        if not self.ok():
            return out
        d = self._read_pmlog()
        if d is None:
            self._start_pmlog()
            d = self._read_pmlog()
        lanes = None
        if d is not None:
            def val(sid):
                s = d.sensors[sid]
                return s.value if s.supported else None
            u = [x for x in (val(self.adl.S_ACTIVITY_GFX), val(self.adl.S_ACTIVITY_MEM)) if x is not None]
            out["util"] = max(u) if u else None
            t = next((v for v in (val(sid) for sid in self.adl.S_TEMPS) if v is not None), None)
            out["temp"] = float(t) if t is not None else None

            p = val(self.adl.S_BOARD_POWER)
            if p is None:
                p = val(self.adl.S_ASIC_POWER)
            if p is None:
                p = val(self.adl.S_GFX_POWER)
            out["power"] = float(p) if p else None
            lim = val(self.adl.S_TOTAL_POWERLIMIT)
            out["power_limit"] = float(lim) if lim else None
            lanes = val(self.adl.S_BUS_LANES)
        used = ctypes.c_int(0)
        if self._call("ADL2_Adapter_DedicatedVRAMUsage_Get", self.ctx, ctypes.c_int(self.adapter), ctypes.byref(used)) == 0 \
                and used.value > 0:
            out["mem_used"] = used.value * 1024 * 1024
        mi = self.adl.MemInfoX4()
        if self._call("ADL2_Adapter_MemoryInfoX4_Get", self.ctx, ctypes.c_int(self.adapter), ctypes.byref(mi)) == 0 \
                and mi.iMemorySize > 0:
            out["mem_total"] = int(mi.iMemorySize)

        if not self.integrated:
            out.update(_adl_link(_dm_link_map().get(self.dev_code or ""), lanes))
        self._watch_stall(out)
        return out

def _pick_card(adl_names, index, hip_names):
    if hip_names:
        if not 0 <= index < len(hip_names):

            if index > 0 and len(hip_names) == 1:
                only = [r for r, n in enumerate(adl_names) if n.strip().lower() == hip_names[0].strip().lower()]
                if len(only) == 1:
                    return only[0]
            return None
        want = hip_names[index].strip().lower()
        k = sum(1 for n in hip_names[:index] if n.strip().lower() == want)
        rows = [r for r, n in enumerate(adl_names) if n.strip().lower() == want]
        return rows[k] if k < len(rows) else None
    return index if 0 <= index < len(adl_names) else None

def _adl_link(dm, lanes):
    out = {}
    if dm:
        cur_speed, _cur_width, max_speed, max_width = dm
        out["pcie_gen"] = cur_speed or None
        out["pcie_gen_max"] = max_speed or None
        out["pcie_width_max"] = max_width or None
    out["pcie_width"] = lanes or None
    return out

_DM_LINK = None
_DM_LINK_RETRY = 0.0
_DM_LINK_STARTED = False
_DM_LINK_LOCK = threading.Lock()

def metal_working_set():
    if sys.platform != "darwin":
        return None
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.object_getClass.argtypes = [ctypes.c_void_p]
        objc.object_getClass.restype = ctypes.c_void_p
        objc.class_respondsToSelector.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        objc.class_respondsToSelector.restype = ctypes.c_ubyte
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        objc.objc_msgSend.restype = ctypes.c_ulonglong
        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return None
        sel = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
        if not objc.class_respondsToSelector(objc.object_getClass(dev), sel):
            return None
        return int(objc.objc_msgSend(ctypes.c_void_p(dev), ctypes.c_void_p(sel))) or None
    except (OSError, AttributeError, ValueError):
        return None

class _SMCKeyData(ctypes.Structure):
    class _Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("type", ctypes.c_uint32), ("attr", ctypes.c_uint8)]

    _fields_ = [("key", ctypes.c_uint32), ("vers", ctypes.c_uint8 * 6), ("plimit", ctypes.c_uint8 * 16),
                ("info", _Info), ("result", ctypes.c_uint8), ("status", ctypes.c_uint8), ("data8", ctypes.c_uint8),
                ("data32", ctypes.c_uint32), ("bytes", ctypes.c_uint8 * 32)]

SMC_GPU_KEYS = {
    "M1": ("Tg05", "Tg0D", "Tg0L", "Tg0T"),
    "M2": ("Tg0f", "Tg0j"),
    "M3": ("Tf14", "Tf18", "Tf19", "Tf1A", "Tf24", "Tf28", "Tf29", "Tf2A"),
    "M4": ("Tg0K", "Tg0L", "Tg0d", "Tg0e", "Tg0j", "Tg0k"),
    "M5": ("Tg0U", "Tg0X", "Tg0d", "Tg0g", "Tg0j", "Tg1Y", "Tg1c", "Tg1g"),
    "M6": ("Tg1e", "Tg0d", "Tg0c", "Tg0b", "Tg1c", "Tg1d", "Tg07", "Tg1f", "Tg09", "Tg0a", "Tg1g", "Tg1h"),
    "A18 Pro": ("Tg05", "Tg0D", "Tg0L", "Tg0e"),
}
SMC_GPU_TIER_KEYS = {("M4", ""): ("Tg0G", "Tg0H"), ("M4", "Pro"): ("Tg1U", "Tg1k"), ("M4", "Max"): ("Tg1U", "Tg1k")}

def smc_gpu_keys(brand):
    m = re.search(r"\bApple (M\d+|A\d+ Pro)(?: (Pro|Max|Ultra))?\b", brand or "")
    keys = SMC_GPU_KEYS.get(m.group(1)) if m else None
    if not keys:
        return None
    if m.group(1) == "M4":
        first = SMC_GPU_TIER_KEYS.get(("M4", m.group(2) or ""))
        return first + keys if first else None
    return keys

def apple_sensors():
    if sys.platform != "darwin" or os.environ.get("LITOR_MACOS_SENSORS") != "1":
        return None
    return AppleSensors()

ARC_NAMES = {"e223": "Arc Pro B70", "e221": "Arc Pro B60", "e211": "Arc Pro B60", "e20b": "Arc B580", "e20c": "Arc B570",
             "e212": "Arc B50", "56a0": "Arc A770", "56a1": "Arc A750", "56a2": "Arc A580", "56a5": "Arc A380",
             "56a6": "Arc A310", "5690": "Arc A770M"}

class _ZesPciAddress(ctypes.Structure):
    _fields_ = [("domain", ctypes.c_uint32), ("bus", ctypes.c_uint32), ("device", ctypes.c_uint32), ("function", ctypes.c_uint32)]

class _ZesPciSpeed(ctypes.Structure):
    _fields_ = [("gen", ctypes.c_int32), ("width", ctypes.c_int32), ("max_bandwidth", ctypes.c_int64)]

class _ZesPciProps(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_uint32), ("pnext", ctypes.c_void_p), ("address", _ZesPciAddress), ("max_speed", _ZesPciSpeed),
                ("bw", ctypes.c_uint8), ("pkt", ctypes.c_uint8), ("replay", ctypes.c_uint8)]

class _ZesMemState(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_uint32), ("pnext", ctypes.c_void_p), ("health", ctypes.c_int32), ("free", ctypes.c_uint64),
                ("size", ctypes.c_uint64)]

class _ZesPciStats(ctypes.Structure):
    _fields_ = [("timestamp", ctypes.c_uint64), ("replayCounter", ctypes.c_uint64), ("packetCounter", ctypes.c_uint64),
                ("rxCounter", ctypes.c_uint64), ("txCounter", ctypes.c_uint64), ("speed", _ZesPciSpeed)]

class _Zes:

    STYPE_PCI_PROPERTIES, STYPE_MEM_STATE = 0x2, 0x1E

    def __init__(self, pci, lib=None):
        self.lib, self.mems, self.dev = None, [], None
        try:
            self.lib = lib or ctypes.CDLL("libze_loader.so.1")
            if self.lib.zesInit(ctypes.c_uint32(0)) != 0:
                return
            n = ctypes.c_uint32(0)
            if self.lib.zesDriverGet(ctypes.byref(n), None) != 0 or n.value == 0:
                return
            drivers = (ctypes.c_void_p * n.value)()
            self.lib.zesDriverGet(ctypes.byref(n), drivers)
            for drv in drivers:
                m = ctypes.c_uint32(0)
                if self.lib.zesDeviceGet(ctypes.c_void_p(drv), ctypes.byref(m), None) != 0:
                    continue
                devs = (ctypes.c_void_p * m.value)()
                self.lib.zesDeviceGet(ctypes.c_void_p(drv), ctypes.byref(m), devs)
                for dev in devs:
                    props = _ZesPciProps(stype=self.STYPE_PCI_PROPERTIES)
                    if self.lib.zesDevicePciGetProperties(ctypes.c_void_p(dev), ctypes.byref(props)) != 0:
                        continue
                    a = props.address
                    if f"{a.domain:04x}:{a.bus:02x}:{a.device:02x}.{a.function:x}" != pci:
                        continue
                    self.dev = ctypes.c_void_p(dev)
                    k = ctypes.c_uint32(0)
                    if self.lib.zesDeviceEnumMemoryModules(ctypes.c_void_p(dev), ctypes.byref(k), None) != 0:
                        continue
                    mods = (ctypes.c_void_p * k.value)()
                    self.lib.zesDeviceEnumMemoryModules(ctypes.c_void_p(dev), ctypes.byref(k), mods)
                    self.mems = list(mods)
        except (OSError, AttributeError, TypeError):
            self.mems = []

    def read(self):
        free = total = 0
        if self.lib is None or not self.mems:
            return None, None
        for mod in self.mems:
            st = _ZesMemState(stype=self.STYPE_MEM_STATE)
            try:
                if self.lib.zesMemoryGetState(ctypes.c_void_p(mod), ctypes.byref(st)) != 0:
                    return None, None
            except (OSError, AttributeError, TypeError):
                return None, None
            free += st.free
            total += st.size
        return (total - free, total) if total else (None, None)

    def integrated(self):
        if self.lib is None or self.dev is None:
            return None
        buf = ctypes.create_string_buffer(4096)
        ctypes.c_uint32.from_buffer(buf, 0).value = 0x1
        ctypes.c_uint32.from_buffer(buf, 16).value = 0x3
        try:
            if self.lib.zesDeviceGetProperties(self.dev, buf) != 0:
                return None
        except (OSError, AttributeError, TypeError):
            return None
        if ctypes.c_uint32.from_buffer(buf, 36).value != 0x8086:
            return None
        return bool(ctypes.c_uint32.from_buffer(buf, 44).value & 0x1)

    def pci_stats(self):
        if self.lib is None or self.dev is None:
            return None
        st = _ZesPciStats()
        try:
            if self.lib.zesDevicePciGetStats(self.dev, ctypes.byref(st)) != 0:
                return None
        except (OSError, AttributeError, TypeError):
            return None
        return st.rxCounter, st.txCounter, st.timestamp

def gpu_reader(index=0, amd=False):
    if amd:
        return _Amd(index)
    if sys.platform == "darwin":
        return _Metal(index)
    nv = _Nvml(index)
    if not nv.ok() and sys.platform.startswith("linux"):
        intel = _Intel(index)
        if intel.ok():
            return intel
    return nv

def monitor_reader(index=0, amd=False):
    g = gpu_reader(index, amd)
    if sys.platform == "darwin" and not amd and hasattr(g, "attach_sensors"):
        sensors = apple_sensors()
        if sensors is not None:
            g.attach_sensors(sensors)
    if amd and os.name == "nt" and not g.ok():
        return _AmdWin(index)
    return g

_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

def windows_display_adapters(vendor=None) -> list:
    if os.name != "nt":
        return []
    try:
        import winreg
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS)
    except OSError:
        return []
    out = []
    i = 0
    while True:
        try:
            sub = winreg.EnumKey(root, i)
        except OSError:
            break
        i += 1
        if not sub.isdigit():
            continue
        try:
            k = winreg.OpenKey(root, sub)
        except OSError:
            continue

        def val(name, k=k):
            try:
                return winreg.QueryValueEx(k, name)[0]
            except OSError:
                return None
        name = val("DriverDesc")
        if not isinstance(name, str) or not name.strip():
            continue
        mem = val("HardwareInformation.qwMemorySize")
        if mem is None:
            mem = val("HardwareInformation.MemorySize")
        if isinstance(mem, (bytes, bytearray)):
            mem = int.from_bytes(bytes(mem[:8]), "little") if mem else None
        out.append({"name": name.strip(), "provider": str(val("ProviderName") or ""), "driver": val("DriverVersion"),
                    "vram_bytes": mem if isinstance(mem, int) and mem > 0 else None})
    if vendor:
        keys = {"amd": ("advanced micro devices", "amd", "radeon"), "nvidia": ("nvidia",), "intel": ("intel",)}[vendor]
        out = [a for a in out if any(s in (a["provider"] + " " + a["name"]).lower() for s in keys)]
    return out

_DX_ADAPTERS = r"SOFTWARE\Microsoft\DirectX"

def _norm_card(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

def _dx_amd_absent() -> set:
    if os.name != "nt":
        return set()
    try:
        import winreg
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DX_ADAPTERS)
    except OSError:
        return set()
    live, gone = set(), set()
    i = 0
    while True:
        try:
            sub = winreg.EnumKey(root, i)
        except OSError:
            break
        i += 1
        try:
            k = winreg.OpenKey(root, sub)
            desc = str(winreg.QueryValueEx(k, "Description")[0] or "")
            vid = int(winreg.QueryValueEx(k, "VendorId")[0])
            luid = winreg.QueryValueEx(k, "AdapterLuid")[0]
        except (OSError, TypeError, ValueError):
            continue
        if isinstance(luid, (bytes, bytearray)):
            luid = int.from_bytes(bytes(luid[:8]), "little")
        if vid == 0x1002:
            (live if luid else gone).add(_norm_card(desc))
    return gone - live

def windows_amd_cards(adapters=None) -> list:
    cards = windows_display_adapters("amd") if adapters is None else adapters
    gone = _dx_amd_absent()
    if gone:
        cards = [c for c in cards if _norm_card(c["name"]) not in gone] or cards
    discrete = [c for c in cards if "graphics" not in c["name"].lower()]
    return discrete or cards

def free_vram_mib(index=0, amd=False):
    g = gpu_reader(index, amd)
    if not g.ok():
        return None
    r = g.read()
    if r.get("mem_total") is None or r.get("mem_used") is None:
        return None
    return int((r["mem_total"] - r["mem_used"]) >> 20)

def _cpu_topology(root: str = "/sys/devices/system"):
    try:
        if os.name == "nt":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            needed = ctypes.c_ulong(0)
            kernel32.GetLogicalProcessorInformationEx(3, None, ctypes.byref(needed))
            buf = ctypes.create_string_buffer(needed.value)
            sockets = None
            if needed.value and kernel32.GetLogicalProcessorInformationEx(3, buf, ctypes.byref(needed)):
                sockets, offset = 0, 0
                while offset + 8 <= needed.value:
                    relationship = int.from_bytes(buf.raw[offset:offset + 4], "little")
                    size = int.from_bytes(buf.raw[offset + 4:offset + 8], "little")
                    if size <= 0:
                        break
                    sockets += 1 if relationship == 3 else 0
                    offset += size
            high = ctypes.c_ulong(0)
            numa = high.value + 1 if kernel32.GetNumaHighestNodeNumber(ctypes.byref(high)) else None
            return (sockets or None), numa
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["sysctl", "-n", "hw.packages"], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=5).stdout.strip()
            return (int(out) if out.isdigit() else 1), None
        import glob
        packages = set()
        for f in glob.glob(os.path.join(root, "cpu", "cpu[0-9]*", "topology", "physical_package_id")):
            try:
                with open(f, encoding="utf-8") as fh:
                    packages.add(fh.read().strip())
            except OSError:
                continue
        nodes = len(glob.glob(os.path.join(root, "node", "node[0-9]*")))
        return (len(packages) or None), (nodes or None)
    except Exception:
        return None, None

def _cpu_name():
    if os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return sysinfo.processor() or None

class _CpuRamFallback:

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        if os.name == "nt":
            idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return idle.value, kern.value + user.value
            return None
        try:
            with open("/proc/stat") as fh:
                f = [int(x) for x in fh.readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys - m.ullAvailPhys, m.ullTotalPhys
            return None, None
        try:
            with open("/proc/meminfo") as fh:
                info = dict(line.split(":", 1) for line in fh)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError):
            return None, None

PCIE_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}

def pcie_bottleneck(reads) -> dict | None:
    best = None
    for index, r in reads:
        gen = r.get("pcie_gen_max") if r.get("pcie_gen_max") is not None else r.get("pcie_gen")
        width = r.get("pcie_width")
        if gen not in PCIE_LANE_GBS or not isinstance(width, (int, float)) or width <= 0:
            continue
        rate = PCIE_LANE_GBS[gen] * width
        if best is None or rate < best[0]:
            best = (rate, index, r)
    if best is None:
        return None
    _, index, r = best
    return {"card": index, "gen": r.get("pcie_gen"), "gen_max": r.get("pcie_gen_max"), "width": r.get("pcie_width"),
            "width_max": r.get("pcie_width_max")}

