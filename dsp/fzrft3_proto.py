import wave
import numpy as np
from scipy.signal.windows import gaussian

SAMPLE_RATE = 48000
SLOT_SECONDS = 5.0
BAUD_RATE = 25.0
SAMPLES_PER_SYM = int(SAMPLE_RATE / BAUD_RATE)
CENTER_FREQ = 1500.0
TONE_SPACING = 25.0
BT = 0.5


def crc16_ccitt(data: bytes, poly: int = 0x1021, init: int = 0xFFFF) -> int:
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def bytes_to_dibits(payload: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    if len(bits) % 2 != 0:
        bits = np.append(bits, 0)
    return ((bits[0::2] << 1) | bits[1::2]).astype(np.int32)


def dibits_to_bytes(dibits: np.ndarray, num_bytes: int) -> bytes:
    bits = np.empty(len(dibits) * 2, dtype=np.uint8)
    bits[0::2] = (dibits >> 1) & 1
    bits[1::2] = dibits & 1
    return bytes(np.packbits(bits[: num_bytes * 8])[:num_bytes])


def build_frame(text_msg: str, max_payload_len: int = 16) -> tuple[np.ndarray, int]:
    raw = text_msg.encode("ascii", errors="replace")[:max_payload_len]
    padded = raw.ljust(max_payload_len, b" ")
    crc = crc16_ccitt(padded)
    framed_bytes = padded + crc.to_bytes(2, byteorder="big")
    preamble = np.array([0, 3, 0, 3, 0, 3, 0, 3], dtype=np.int32)
    payload_syms = bytes_to_dibits(framed_bytes)
    return np.concatenate([preamble, payload_syms]), len(framed_bytes)


def modulate_4gfsk(symbols: np.ndarray) -> np.ndarray:
    levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
    impulse_train = np.repeat(levels[symbols], SAMPLES_PER_SYM)
    span_samples = 4 * SAMPLES_PER_SYM
    std = SAMPLES_PER_SYM / (BT * np.sqrt(np.log(2.0)) * 2.0 * np.pi)
    g_filter = gaussian(span_samples, std=std)
    g_filter /= np.sum(g_filter)
    shaped_freq_dev = np.convolve(impulse_train, g_filter, mode="same")
    inst_freq = CENTER_FREQ + shaped_freq_dev * (0.5 * TONE_SPACING)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / SAMPLE_RATE
    target_len = int(SLOT_SECONDS * SAMPLE_RATE)
    if len(phase) < target_len:
        last_phase = phase[-1]
        tail_t = np.arange(1, target_len - len(phase) + 1) / SAMPLE_RATE
        phase = np.concatenate([phase, last_phase + 2.0 * np.pi * CENTER_FREQ * tail_t])
    return np.cos(phase[:target_len]).astype(np.float64)


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = np.mean(signal ** 2)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return signal + rng.normal(0.0, np.sqrt(noise_power), size=len(signal))


def demodulate_4gfsk(rx_signal: np.ndarray, num_payload_syms: int) -> tuple[np.ndarray, int]:
    tone_freqs = CENTER_FREQ + np.array([-1.5, -0.5, 0.5, 1.5]) * TONE_SPACING
    preamble = np.array([0, 3, 0, 3, 0, 3, 0, 3], dtype=np.int32)
    total_syms = len(preamble) + num_payload_syms
    core_start = int(0.2 * SAMPLES_PER_SYM)
    core_end = int(0.8 * SAMPLES_PER_SYM)
    t_core = np.arange(core_end - core_start) / SAMPLE_RATE
    search_limit = min(len(rx_signal) - total_syms * SAMPLES_PER_SYM, int(0.5 * SAMPLE_RATE))
    best_offset = 0
    best_score = -np.inf

    for offset in range(0, max(1, search_limit), SAMPLES_PER_SYM // 4):
        score = 0
        for idx, expected_sym in enumerate(preamble):
            start = offset + idx * SAMPLES_PER_SYM + core_start
            seg = rx_signal[start : start + len(t_core)]
            if len(seg) < len(t_core):
                break
            energies = [
                np.dot(seg, np.cos(2 * np.pi * f * t_core)) ** 2 + np.dot(seg, np.sin(2 * np.pi * f * t_core)) ** 2
                for f in tone_freqs
            ]
            score += 1 if int(np.argmax(energies)) == expected_sym else -1
        if score > best_score:
            best_score = score
            best_offset = offset

    decoded_syms = []
    for idx in range(total_syms):
        start = best_offset + idx * SAMPLES_PER_SYM + core_start
        seg = rx_signal[start : start + len(t_core)]
        if len(seg) < len(t_core):
            decoded_syms.append(0)
            continue
        energies = [
            np.dot(seg, np.cos(2 * np.pi * f * t_core)) ** 2 + np.dot(seg, np.sin(2 * np.pi * f * t_core)) ** 2
            for f in tone_freqs
        ]
        decoded_syms.append(int(np.argmax(energies)))

    return np.array(decoded_syms[len(preamble) :], dtype=np.int32), best_offset


def save_wav_16bit(filename: str, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    peak = np.max(np.abs(samples))
    norm = samples / peak if peak > 0 else samples
    pcm16 = (norm * 32767.0 * 0.8).astype(np.int16)
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    tx_syms, framed_len = build_frame("IW1FZR JN45 -04", max_payload_len=16)
    tx_audio = modulate_4gfsk(tx_syms)
    for snr in [20.0, 5.0, -2.0]:
        rx_audio = add_awgn(tx_audio, snr_db=snr, rng=rng)
        rx_payload_syms, offset = demodulate_4gfsk(rx_audio, num_payload_syms=len(tx_syms) - 8)
        rx_bytes = dibits_to_bytes(rx_payload_syms, num_bytes=framed_len)
        body = rx_bytes[:-2]
        crc_ok = int.from_bytes(rx_bytes[-2:], "big") == crc16_ccitt(body)
        print(f"SNR={snr:+5.1f} dB | CRC_OK={str(crc_ok):5s} | RX='{body.decode('ascii', errors='replace').rstrip()}'")
