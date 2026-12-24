"""Real-time Windows WASAPI loopback audio capture and beat/band analyzer."""

from __future__ import annotations

import ctypes
import threading
import time
import uuid
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AudioMetrics:
    """Thread-safe snapshot of current desktop audio energy and beat state."""

    active: bool = False
    energy: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    high: float = 0.0
    beat_pulse: float = 0.0
    beat_count: int = 0
    backend: str = "none"


class AudioAnalyzer:
    """Pure-NumPy spectral band & beat-onset analyzer (hardware-independent)."""

    def __init__(self, sample_rate: int = 48000, sensitivity: float = 1.0) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.sensitivity = max(0.25, min(3.0, float(sensitivity)))
        self._fft_size = 1024
        self._ring = np.zeros(self._fft_size, dtype=np.float32)
        self._window = np.hanning(self._fft_size).astype(np.float32)
        self._update_freq_masks()

        self._agc_ref = 0.04
        self._energy = 0.0
        self._bass = 0.0
        self._mid = 0.0
        self._high = 0.0

        self._bass_slow = 0.0
        self._prev_bass_raw = 0.0
        self._beat_pulse = 0.0
        self._beat_count = 0
        self._last_beat_t = -10.0

        self._active = False
        self._sound_accum = 0.0
        self._last_sound_t = -10.0
        self._now = 0.0

    def set_sample_rate(self, sample_rate: int) -> None:
        sr = max(8000, int(sample_rate))
        if sr != self.sample_rate:
            self.sample_rate = sr
            self._update_freq_masks()

    def set_sensitivity(self, sensitivity: float) -> None:
        self.sensitivity = max(0.25, min(3.0, float(sensitivity)))

    def _update_freq_masks(self) -> None:
        freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / self.sample_rate)
        self._mask_bass = (freqs >= 40.0) & (freqs < 180.0)
        self._mask_mid = (freqs >= 180.0) & (freqs < 2000.0)
        self._mask_high = (freqs >= 2000.0) & (freqs <= 8000.0)

    def reset(self) -> None:
        self._ring.fill(0.0)
        self._energy = 0.0
        self._bass = 0.0
        self._mid = 0.0
        self._high = 0.0
        self._beat_pulse = 0.0
        self._active = False
        self._sound_accum = 0.0

    def process_samples(self, mono_samples: np.ndarray | None, dt: float, backend: str = "wasapi_loopback") -> AudioMetrics:
        """Feed a chunk of mono float32 samples in [-1, 1] and return updated metrics."""
        dt = max(0.001, min(0.25, float(dt)))
        self._now += dt

        rms = 0.0
        bass_raw = 0.0
        mid_raw = 0.0
        high_raw = 0.0

        if mono_samples is not None and mono_samples.size > 0:
            arr = np.asarray(mono_samples, dtype=np.float32).ravel()
            if arr.size >= self._fft_size:
                self._ring[:] = arr[-self._fft_size :]
            else:
                shift = arr.size
                self._ring[:-shift] = self._ring[shift:]
                self._ring[-shift:] = arr

            rms = float(np.sqrt(np.mean(arr * arr)))
            if rms > 0.0018:
                spec = np.abs(np.fft.rfft(self._ring * self._window)) / (self._fft_size * 0.5)
                if np.any(self._mask_bass):
                    bass_raw = float(np.sqrt(np.mean(spec[self._mask_bass] ** 2))) * 2.4
                if np.any(self._mask_mid):
                    mid_raw = float(np.sqrt(np.mean(spec[self._mask_mid] ** 2))) * 3.0
                if np.any(self._mask_high):
                    high_raw = float(np.sqrt(np.mean(spec[self._mask_high] ** 2))) * 3.8

        return self._update_envelopes(rms, bass_raw, mid_raw, high_raw, dt, backend)

    def process_peak(self, peak: float, dt: float, backend: str = "wasapi_meter") -> AudioMetrics:
        """Fallback scalar peak analyzer when loopback PCM is unavailable."""
        dt = max(0.001, min(0.25, float(dt)))
        self._now += dt
        p = max(0.0, min(1.0, float(peak)))
        rms = p * 0.55
        return self._update_envelopes(rms, rms * 0.9, rms * 0.75, rms * 0.5, dt, backend)

    def _update_envelopes(
        self,
        rms: float,
        bass_raw: float,
        mid_raw: float,
        high_raw: float,
        dt: float,
        backend: str,
    ) -> AudioMetrics:
        # Activity gate with click rejection (0.18s) and song-pause holdover (1.6s)
        noise_floor = 0.0028 / max(0.6, self.sensitivity)
        if rms > noise_floor:
            self._sound_accum = min(1.0, self._sound_accum + dt)
            self._last_sound_t = self._now
            if self._sound_accum >= 0.18:
                self._active = True
        else:
            self._sound_accum = max(0.0, self._sound_accum - dt * 1.8)
            if (self._now - self._last_sound_t) > 1.6:
                self._active = False

        # Adaptive AGC so low-volume listening still animates nicely
        level = max(rms, bass_raw * 0.65)
        if level > self._agc_ref:
            self._agc_ref += (level - self._agc_ref) * (1.0 - np.exp(-dt * 7.0))
        else:
            self._agc_ref += (max(0.022, level) - self._agc_ref) * (1.0 - np.exp(-dt * 0.25))
        ref = max(0.018, self._agc_ref / self.sensitivity)

        target_energy = min(1.0, (rms / ref) * 0.85) if self._active else 0.0
        target_bass = min(1.0, bass_raw / ref) if self._active else 0.0
        target_mid = min(1.0, mid_raw / ref) if self._active else 0.0
        target_high = min(1.0, high_raw / ref) if self._active else 0.0

        rise = 1.0 - float(np.exp(-dt * 18.0))
        fall = 1.0 - float(np.exp(-dt * 7.5))
        self._energy += (target_energy - self._energy) * (rise if target_energy > self._energy else fall)
        self._bass += (target_bass - self._bass) * (rise if target_bass > self._bass else fall)
        self._mid += (target_mid - self._mid) * (rise if target_mid > self._mid else fall)
        self._high += (target_high - self._high) * (rise if target_high > self._high else fall)

        # Beat onset detection on bass transients
        slow_alpha = 1.0 - float(np.exp(-dt * 2.4))
        self._bass_slow += (bass_raw - self._bass_slow) * slow_alpha
        flux = max(0.0, bass_raw - self._prev_bass_raw)
        self._prev_bass_raw = bass_raw

        thresh = max(0.010 / self.sensitivity, self._bass_slow * 1.32)
        if (
            self._active
            and bass_raw > thresh
            and flux > max(0.004 / self.sensitivity, self._bass_slow * 0.14)
            and (self._now - self._last_beat_t) >= 0.24
        ):
            self._beat_count += 1
            self._last_beat_t = self._now
            self._beat_pulse = 1.0
        else:
            self._beat_pulse *= float(np.exp(-dt * 7.5))
            if self._beat_pulse < 0.01:
                self._beat_pulse = 0.0

        return AudioMetrics(
            active=self._active,
            energy=float(self._energy),
            bass=float(self._bass),
            mid=float(self._mid),
            high=float(self._high),
            beat_pulse=float(self._beat_pulse),
            beat_count=int(self._beat_count),
            backend=backend,
        )


# ---- Windows WASAPI ctypes bindings (zero external dependencies) ----

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str) -> _GUID:
        u = uuid.UUID(s)
        g = cls()
        g.Data1, g.Data2, g.Data3 = u.time_low, u.time_mid, u.time_hi_version
        g.Data4[:] = u.bytes[8:]
        return g

    def equals(self, other: _GUID) -> bool:
        return (
            self.Data1 == other.Data1
            and self.Data2 == other.Data2
            and self.Data3 == other.Data3
            and bytes(self.Data4) == bytes(other.Data4)
        )


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class _WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _fields_ = [
        ("Format", _WAVEFORMATEX),
        ("wValidBitsPerSample", wintypes.WORD),
        ("dwChannelMask", wintypes.DWORD),
        ("SubFormat", _GUID),
    ]


_CLSID_MMDeviceEnumerator = _GUID.from_str("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
_IID_IMMDeviceEnumerator = _GUID.from_str("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
_IID_IAudioClient = _GUID.from_str("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
_IID_IAudioCaptureClient = _GUID.from_str("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
_IID_IAudioMeterInformation = _GUID.from_str("{C02216F6-8C67-4B5B-9D00-D008E73E0064}")
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = _GUID.from_str("{00000003-0000-0010-8000-00AA00389B71}")
_KSDATAFORMAT_SUBTYPE_PCM = _GUID.from_str("{00000001-0000-0010-8000-00AA00389B71}")

_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_BUFFERFLAGS_SILENT = 0x00000002


def _com_vtbl(ptr: ctypes.c_void_p) -> ctypes.POINTER(ctypes.c_void_p):
    return ctypes.cast(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p)).contents,
        ctypes.POINTER(ctypes.c_void_p),
    )


def _com_release(ptr: ctypes.c_void_p | None) -> None:
    if ptr and ptr.value:
        try:
            vtbl = _com_vtbl(ptr)
            release_fn = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])
            release_fn(ptr)
        except Exception:
            pass


class _WasapiSession:
    """Manages COM WASAPI loopback (with AudioMeter fallback) inside worker thread."""

    def __init__(self) -> None:
        self._ole32 = ctypes.windll.ole32
        self._enum_ptr: ctypes.c_void_p | None = None
        self._dev_ptr: ctypes.c_void_p | None = None
        self._dev_id: str | None = None
        self._ac_ptr: ctypes.c_void_p | None = None
        self._cap_ptr: ctypes.c_void_p | None = None
        self._meter_ptr: ctypes.c_void_p | None = None

        self.sample_rate: int = 48000
        self.channels: int = 2
        self.sample_fmt: str = "float32"  # "float32" | "int16" | "int32"
        self.mode: str = "none"  # "loopback" | "meter" | "none"

        self._fn_get_next_pkt = None
        self._fn_get_buf = None
        self._fn_rel_buf = None
        self._fn_get_peak = None

    def open(self) -> bool:
        self.close_device()
        if self._enum_ptr is None:
            enum_ptr = ctypes.c_void_p()
            hr = self._ole32.CoCreateInstance(
                ctypes.byref(_CLSID_MMDeviceEnumerator),
                None,
                1,  # CLSCTX_INPROC_SERVER
                ctypes.byref(_IID_IMMDeviceEnumerator),
                ctypes.byref(enum_ptr),
            )
            if hr != 0 or not enum_ptr.value:
                return False
            self._enum_ptr = enum_ptr

        dev_ptr, dev_id = self._query_default_device()
        if dev_ptr is None:
            return False
        self._dev_ptr = dev_ptr
        self._dev_id = dev_id

        dev_vtbl = _com_vtbl(dev_ptr)
        activate_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(_GUID),
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(dev_vtbl[3])

        # Try full WASAPI loopback PCM first
        if self._init_loopback(activate_fn, dev_ptr):
            self.mode = "loopback"
            return True

        # Fallback: IAudioMeterInformation peak meter
        meter_ptr = ctypes.c_void_p()
        hr_m = activate_fn(dev_ptr, ctypes.byref(_IID_IAudioMeterInformation), 23, None, ctypes.byref(meter_ptr))
        if hr_m == 0 and meter_ptr.value:
            self._meter_ptr = meter_ptr
            m_vtbl = _com_vtbl(meter_ptr)
            self._fn_get_peak = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)
            )(m_vtbl[3])
            self.mode = "meter"
            return True

        self.close_device()
        return False

    def _query_default_device(self) -> tuple[ctypes.c_void_p | None, str | None]:
        if not self._enum_ptr:
            return None, None
        ev = _com_vtbl(self._enum_ptr)
        get_def = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
        )(ev[4])
        dev_ptr = ctypes.c_void_p()
        # eRender=0, eMultimedia=1
        hr = get_def(self._enum_ptr, 0, 1, ctypes.byref(dev_ptr))
        if hr != 0 or not dev_ptr.value:
            return None, None
        dev_id = self._read_device_id(dev_ptr)
        return dev_ptr, dev_id

    def _read_device_id(self, dev_ptr: ctypes.c_void_p) -> str | None:
        dv = _com_vtbl(dev_ptr)
        # IMMDevice::GetId is slot 5
        get_id = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR))(dv[5])
        pwstr = wintypes.LPWSTR()
        hr = get_id(dev_ptr, ctypes.byref(pwstr))
        if hr == 0 and pwstr.value is not None:
            val = str(pwstr.value)
            self._ole32.CoTaskMemFree(pwstr)
            return val
        return None

    def default_device_changed(self) -> bool:
        dev_ptr, dev_id = self._query_default_device()
        if dev_ptr is None:
            return False
        _com_release(dev_ptr)
        return dev_id is not None and dev_id != self._dev_id

    def _init_loopback(self, activate_fn, dev_ptr: ctypes.c_void_p) -> bool:
        ac_ptr = ctypes.c_void_p()
        hr = activate_fn(dev_ptr, ctypes.byref(_IID_IAudioClient), 23, None, ctypes.byref(ac_ptr))
        if hr != 0 or not ac_ptr.value:
            return False

        pwfx = ctypes.POINTER(_WAVEFORMATEX)()
        try:
            ac_vtbl = _com_vtbl(ac_ptr)
            get_mix = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(_WAVEFORMATEX))
            )(ac_vtbl[8])
            if get_mix(ac_ptr, ctypes.byref(pwfx)) != 0 or not pwfx:
                _com_release(ac_ptr)
                return False

            wfx = pwfx.contents
            self.channels = max(1, int(wfx.nChannels))
            self.sample_rate = max(8000, int(wfx.nSamplesPerSec))
            self.sample_fmt = self._detect_sample_fmt(pwfx)
            if self.sample_fmt == "unsupported":
                _com_release(ac_ptr)
                return False

            init_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_int,
                wintypes.DWORD,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(_WAVEFORMATEX),
                ctypes.c_void_p,
            )(ac_vtbl[3])
            # 60 ms buffer in 100ns units
            hr_init = init_fn(ac_ptr, 0, _AUDCLNT_STREAMFLAGS_LOOPBACK, 600_000, 0, pwfx, None)
            if hr_init != 0:
                _com_release(ac_ptr)
                return False

            get_svc = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
            )(ac_vtbl[14])
            cap_ptr = ctypes.c_void_p()
            if get_svc(ac_ptr, ctypes.byref(_IID_IAudioCaptureClient), ctypes.byref(cap_ptr)) != 0 or not cap_ptr.value:
                _com_release(ac_ptr)
                return False

            start_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(ac_vtbl[10])
            if start_fn(ac_ptr) != 0:
                _com_release(cap_ptr)
                _com_release(ac_ptr)
                return False

            cap_vtbl = _com_vtbl(cap_ptr)
            self._fn_get_buf = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(wintypes.UINT),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            )(cap_vtbl[3])
            self._fn_rel_buf = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT)(cap_vtbl[4])
            self._fn_get_next_pkt = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT)
            )(cap_vtbl[5])

            self._ac_ptr = ac_ptr
            self._cap_ptr = cap_ptr
            return True
        finally:
            if pwfx:
                self._ole32.CoTaskMemFree(pwfx)

    @staticmethod
    def _detect_sample_fmt(pwfx: ctypes.POINTER(_WAVEFORMATEX)) -> str:
        wfx = pwfx.contents
        tag = wfx.wFormatTag
        bits = wfx.wBitsPerSample
        if tag == 3 and bits == 32:
            return "float32"
        if tag == 1:
            if bits == 16:
                return "int16"
            if bits == 32:
                return "int32"
        if tag == 0xFFFE:
            ext = ctypes.cast(pwfx, ctypes.POINTER(_WAVEFORMATEXTENSIBLE)).contents
            if ext.SubFormat.equals(_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) and bits == 32:
                return "float32"
            if ext.SubFormat.equals(_KSDATAFORMAT_SUBTYPE_PCM):
                if bits == 16:
                    return "int16"
                if bits == 32:
                    return "int32"
        return "unsupported"

    def read_mono_chunk(self) -> tuple[np.ndarray | None, bool]:
        """Drain available loopback audio packets into a mono float32 array. Returns (samples, ok)."""
        if self.mode != "loopback" or not self._cap_ptr:
            return None, False

        chunks: list[np.ndarray] = []
        pkt_frames = wintypes.UINT()
        for _ in range(16):
            hr = self._fn_get_next_pkt(self._cap_ptr, ctypes.byref(pkt_frames))
            if hr != 0:
                return None, False
            if pkt_frames.value == 0:
                break

            p_data = ctypes.c_void_p()
            n_frames = wintypes.UINT()
            flags = wintypes.DWORD()
            hr2 = self._fn_get_buf(
                self._cap_ptr,
                ctypes.byref(p_data),
                ctypes.byref(n_frames),
                ctypes.byref(flags),
                None,
                None,
            )
            if hr2 != 0:
                return None, False

            try:
                frames = int(n_frames.value)
                if frames > 0 and not (flags.value & _AUDCLNT_BUFFERFLAGS_SILENT) and p_data.value:
                    count = frames * self.channels
                    if self.sample_fmt == "float32":
                        raw = (ctypes.c_float * count).from_address(p_data.value)
                        arr = np.ctypeslib.as_array(raw).astype(np.float32, copy=True)
                    elif self.sample_fmt == "int16":
                        raw = (ctypes.c_int16 * count).from_address(p_data.value)
                        arr = np.ctypeslib.as_array(raw).astype(np.float32) / 32768.0
                    else:
                        raw = (ctypes.c_int32 * count).from_address(p_data.value)
                        arr = np.ctypeslib.as_array(raw).astype(np.float32) / 2147483648.0
                    if self.channels > 1:
                        arr = arr.reshape(frames, self.channels).mean(axis=1)
                    chunks.append(arr)
            finally:
                self._fn_rel_buf(self._cap_ptr, n_frames.value)

        if not chunks:
            return None, True
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0], True

    def read_peak(self) -> tuple[float, bool]:
        if self.mode != "meter" or not self._meter_ptr:
            return 0.0, False
        peak = ctypes.c_float()
        hr = self._fn_get_peak(self._meter_ptr, ctypes.byref(peak))
        if hr != 0:
            return 0.0, False
        return float(peak.value), True

    def close_device(self) -> None:
        if self._ac_ptr and self._ac_ptr.value:
            try:
                vt = _com_vtbl(self._ac_ptr)
                stop_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vt[11])
                stop_fn(self._ac_ptr)
            except Exception:
                pass
        _com_release(self._cap_ptr)
        _com_release(self._ac_ptr)
        _com_release(self._meter_ptr)
        _com_release(self._dev_ptr)
        self._cap_ptr = None
        self._ac_ptr = None
        self._meter_ptr = None
        self._dev_ptr = None
        self._dev_id = None
        self.mode = "none"

    def close_all(self) -> None:
        self.close_device()
        _com_release(self._enum_ptr)
        self._enum_ptr = None


class MusicReactor:
    """Background daemon thread capturing Windows system audio & providing lock-free snapshots."""

    def __init__(self, enabled: bool = True, sensitivity: float = 1.0) -> None:
        self._enabled = bool(enabled)
        self._sensitivity = float(sensitivity)
        self._lock = threading.Lock()
        self._metrics = AudioMetrics()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._enabled or (self._thread is not None and self._thread.is_alive()):
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="RoxyMusicReactor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            self._metrics = AudioMetrics()

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        self._enabled = enabled
        if enabled:
            self.start()
        else:
            self.stop()

    def set_sensitivity(self, sensitivity: float) -> None:
        self._sensitivity = max(0.25, min(3.0, float(sensitivity)))

    def snapshot(self) -> AudioMetrics:
        if not self._enabled:
            return AudioMetrics()
        with self._lock:
            return self._metrics

    def _run(self) -> None:
        ole32 = ctypes.windll.ole32
        hr_co = ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
        co_inited = hr_co in (0, 1)  # S_OK or S_FALSE

        session = _WasapiSession()
        analyzer = AudioAnalyzer(sensitivity=self._sensitivity)
        last_t = time.monotonic()
        last_dev_check = last_t
        reopen_at = 0.0

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                dt = now - last_t
                last_t = now
                analyzer.set_sensitivity(self._sensitivity)

                if session.mode == "none":
                    if now >= reopen_at:
                        if session.open():
                            analyzer.set_sample_rate(session.sample_rate)
                            analyzer.reset()
                        else:
                            reopen_at = now + 2.0
                            with self._lock:
                                self._metrics = AudioMetrics(backend="none")
                    self._stop_event.wait(0.05)
                    continue

                if now - last_dev_check >= 2.5:
                    last_dev_check = now
                    if session.default_device_changed():
                        session.close_device()
                        reopen_at = now + 0.15
                        continue

                if session.mode == "loopback":
                    samples, ok = session.read_mono_chunk()
                    if not ok:
                        session.close_device()
                        reopen_at = now + 1.0
                        continue
                    m = analyzer.process_samples(samples, dt, backend="wasapi_loopback")
                else:
                    peak, ok = session.read_peak()
                    if not ok:
                        session.close_device()
                        reopen_at = now + 1.0
                        continue
                    m = analyzer.process_peak(peak, dt, backend="wasapi_meter")

                with self._lock:
                    self._metrics = m

                self._stop_event.wait(0.015)
        finally:
            session.close_all()
            if co_inited:
                ole32.CoUninitialize()
