"""Text recognition that is already built into Windows 10 and 11 (Windows.Media.Ocr). No extra package needed.

A Reader belongs to the thread that created it. Without a suitable language in Windows, Reader().ok is False."""
import ctypes
import time
import uuid
from ctypes import byref, c_float, c_int, c_uint32, c_void_p

import cv2

HRESULT = ctypes.c_long


class Rect(ctypes.Structure):
    _fields_ = [(n, c_float) for n in "xywh"]


def _guid(text):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


ENGINE = _guid("5BFFA85A-3384-3540-9940-699120D428A8")
BITMAP = _guid("DF0385DB-672F-4A9D-806E-C2442F343E86")
CRYPTO = _guid("320B7E22-3CB0-4CDF-8663-1D28910065EB")
ASYNC = _guid("00000036-0000-0000-C000-000000000046")


class Com:
    """Pointer to a Windows object; releases it by itself."""

    def __init__(self, ptr):
        self.ptr = ptr

    def call(self, slot, *args):
        table = ctypes.cast(self.ptr, ctypes.POINTER(ctypes.POINTER(c_void_p)))[0]
        kinds = [type(a) if isinstance(a, ctypes._SimpleCData) else c_void_p for a in args]
        hr = ctypes.WINFUNCTYPE(HRESULT, c_void_p, *kinds)(table[slot])(self.ptr, *args)
        if hr < 0:
            raise OSError("WinRT 0x%08X" % (hr & 0xFFFFFFFF))

    def get(self, slot, *args):
        out = c_void_p()
        self.call(slot, *args, byref(out))
        return Com(out) if out.value else None

    def number(self, slot, kind=c_uint32):
        out = kind()
        self.call(slot, byref(out))
        return out if kind is Rect else out.value

    def cast(self, iid):
        return self.get(0, iid)

    def __del__(self):
        if self.ptr:
            table = ctypes.cast(self.ptr, ctypes.POINTER(ctypes.POINTER(c_void_p)))[0]
            ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(table[2])(self.ptr)
            self.ptr = None


class Reader:
    def __init__(self):
        self.ok = False
        try:
            self.dll = d = ctypes.WinDLL("combase")
            d.WindowsCreateString.argtypes = [ctypes.c_wchar_p, c_uint32, c_void_p]
            d.WindowsDeleteString.argtypes = [c_void_p]
            d.WindowsGetStringRawBuffer.argtypes = [c_void_p, c_void_p]
            d.WindowsGetStringRawBuffer.restype = ctypes.c_wchar_p
            d.RoGetActivationFactory.argtypes = [c_void_p, c_void_p, c_void_p]
            d.RoInitialize(1)
            self.engine = self.factory("Windows.Media.Ocr.OcrEngine", ENGINE).get(10)      # the user's languages
            self.bitmaps = self.factory("Windows.Graphics.Imaging.SoftwareBitmap", BITMAP)
            self.buffers = self.factory("Windows.Security.Cryptography.CryptographicBuffer", CRYPTO)
            self.ok = self.engine is not None
        except (OSError, AttributeError):
            pass

    def factory(self, name, iid):
        s, out = c_void_p(), c_void_p()
        self.dll.WindowsCreateString(name, len(name), byref(s))
        hr = self.dll.RoGetActivationFactory(s, iid, byref(out))
        self.dll.WindowsDeleteString(s)
        if hr < 0 or not out.value:
            raise OSError("WinRT 0x%08X" % (hr & 0xFFFFFFFF))
        return Com(out)

    def text(self, obj, slot):
        s = c_void_p()
        obj.call(slot, byref(s))
        try:
            return self.dll.WindowsGetStringRawBuffer(s, None) or ""
        finally:
            self.dll.WindowsDeleteString(s)

    def words(self, img):
        """All words in the picture as (text, x, y, width, height)."""
        if not self.ok:
            return []
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        raw = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA).tobytes()
        buf = self.buffers.get(9, c_uint32(len(raw)), raw)
        bitmap = self.bitmaps.get(9, buf.ptr, c_int(87), c_int(w), c_int(h))                # 87 = Bgra8
        job = self.engine.get(6, bitmap.ptr)
        state, end = job.cast(ASYNC), time.perf_counter() + 3
        while state.number(7, c_int) == 0:
            if time.perf_counter() > end:
                return []
            time.sleep(0.002)
        if state.number(7, c_int) != 1:
            return []
        out, lines = [], job.get(8).get(6)
        for i in range(lines.number(7)):
            words = lines.get(6, c_uint32(i)).get(6)
            for k in range(words.number(7)):
                word = words.get(6, c_uint32(k))
                r = word.number(6, Rect)
                out.append((self.text(word, 7), r.x, r.y, r.w, r.h))
        return out

    def lines(self, img):
        """Words sorted into lines by their position. Windows itself sometimes mixes them up."""
        rows = []
        for w in sorted(self.words(img), key=lambda w: w[2] + w[4] / 2):
            mid = w[2] + w[4] / 2
            if rows and abs(mid - rows[-1][0]) < 0.6 * max(w[4], rows[-1][1]):
                rows[-1][2].append(w)
            else:
                rows.append([mid, w[4], [w]])
        return [" ".join(w[0] for w in sorted(r[2], key=lambda w: w[1])) for r in rows]
