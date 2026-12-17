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
PREAMBLE_SYMS = np.array([0, 3, 0, 3, 1, 2, 1, 2, 0, 3, 3, 0], dtype=np.int32)
GEN_POLY_15_11 = 0b10011

SYNDROME_TO_BIT_POS = {}
for bit_idx in range(15):
    err_vec = 1 << (14 - bit_idx)
    rem = err_vec
    for shift in range(10, -1, -1):
        if rem & (1 << (shift + 4)):
            rem ^= GEN_POLY_15_11 << shift
    SYNDROME_TO_BIT_POS[rem] = bit_idx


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


def encode_block_15_11(msg_11bit: int) -> int:
    cw = (msg_11bit & 0x7FF) << 4
    rem = cw
    for shift in range(10, -1, -1):
        if rem & (1 << (shift + 4)):
            rem ^= GEN_POLY_15_11 << shift
    return cw | (rem & 0x0F)


def syndrome_15_11(cw_15bit: int) -> int:
    rem = cw_15bit & 0x7FFF
    for shift in range(10, -1, -1):
        if rem & (1 << (shift + 4)):
            rem ^= GEN_POLY_15_11 << shift
    return rem & 0x0F


def decode_block_15_11_soft(cw_15bit: int, soft_llr: np.ndarray) -> int:
    cw = cw_15bit & 0x7FFF
    syn = syndrome_15_11(cw)
    if syn == 0:
        return (cw >> 4) & 0x7FF
    if syn in SYNDROME_TO_BIT_POS:
        err_pos = SYNDROME_TO_BIT_POS[syn]
        cw ^= 1 << (14 - err_pos)
        if syndrome_15_11(cw) == 0:
            return (cw >> 4) & 0x7FF

    uncertain = np.argsort(np.abs(soft_llr))[:4]
    for pos in uncertain:
        cand = cw ^ (1 << (14 - int(pos)))
        if syndrome_15_11(cand) == 0:
            return (cand >> 4) & 0x7FF

    for i in range(len(uncertain)):
        for j in range(i + 1, len(uncertain)):
            p1, p2 = int(uncertain[i]), int(uncertain[j])
            cand = cw ^ (1 << (14 - p1)) ^ (1 << (14 - p2))
            if syndrome_15_11(cand) == 0:
                return (cand >> 4) & 0x7FF

    return (cw >> 4) & 0x7FF


def bits_to_dibits(bits: np.ndarray) -> np.ndarray:
    if len(bits) % 2 != 0:
        bits = np.append(bits, 0)
    return ((bits[0::2].astype(np.int32) << 1) | bits[1::2].astype(np.int32))


def interleave_array(arr: np.ndarray, rows: int = 8) -> np.ndarray:
    n = len(arr)
    if n == 0 or rows <= 1:
        return arr.copy()
    cols = int(np.ceil(n / rows))
    pad_len = rows * cols - n
    padded = np.concatenate([arr, np.zeros(pad_len, dtype=arr.dtype)]) if pad_len > 0 else arr
    return padded.reshape((rows, cols)).T.flatten()


def deinterleave_array(rx_arr: np.ndarray, orig_len: int, rows: int = 8) -> np.ndarray:
    if orig_len == 0 or rows <= 1:
        return rx_arr[:orig_len].copy()
    cols = int(np.ceil(orig_len / rows))
    total_padded = rows * cols
    padded = np.zeros(total_padded, dtype=rx_arr.dtype)
    take = min(len(rx_arr), total_padded)
    padded[:take] = rx_arr[:take]
    return padded.reshape((cols, rows)).T.flatten()[:orig_len]


def build_frame_v3(text_msg: str, payload_bytes_len: int = 12) -> dict:
    raw = text_msg.encode("ascii", errors="replace")[:payload_bytes_len]
    padded = raw.ljust(payload_bytes_len, b" ")
    crc = crc16_ccitt(padded)
    framed = padded + crc.to_bytes(2, byteorder="big")
    data_bits = np.unpackbits(np.frombuffer(framed, dtype=np.uint8))
    num_11bit_blocks = int(np.ceil(len(data_bits) / 11.0))
    padded_data_bits = np.zeros(num_11bit_blocks * 11, dtype=np.uint8)
    padded_data_bits[: len(data_bits)] = data_bits

    coded_bits_list = []
    for b_idx in range(num_11bit_blocks):
        chunk = padded_data_bits[b_idx * 11 : (b_idx + 1) * 11]
        val_11 = 0
        for bit in chunk:
            val_11 = (val_11 << 1) | int(bit)
        cw_15 = encode_block_15_11(val_11)
        for shift in range(14, -1, -1):
            coded_bits_list.append((cw_15 >> shift) & 1)

    coded_bits = np.array(coded_bits_list, dtype=np.uint8)
    interleaved = interleave_array(coded_bits, rows=8)
    payload_syms = bits_to_dibits(interleaved)
    return {
        "symbols": np.concatenate([PREAMBLE_SYMS, payload_syms]),
        "num_payload_syms": len(payload_syms),
        "coded_bits_len": len(coded_bits),
        "num_11bit_blocks": num_11bit_blocks,
        "data_bits_len": len(data_bits),
        "payload_bytes_len": payload_bytes_len,
    }


def modulate_4gfsk(symbols: np.ndarray, freq_offset_hz: float = 0.0, start_delay_s: float = 0.0) -> np.ndarray:
    levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
    impulse_train = np.repeat(levels[symbols], SAMPLES_PER_SYM)
    span_samples = 4 * SAMPLES_PER_SYM
    std = SAMPLES_PER_SYM / (BT * np.sqrt(np.log(2.0)) * 2.0 * np.pi)
    g_filter = gaussian(span_samples, std=std)
    g_filter /= np.sum(g_filter)
    shaped = np.convolve(impulse_train, g_filter, mode="same")
    inst_freq = CENTER_FREQ + freq_offset_hz + shaped * (0.5 * TONE_SPACING)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / SAMPLE_RATE
    tx_wave = np.cos(phase)
    delay_samples = int(round(start_delay_s * SAMPLE_RATE))
    if delay_samples > 0:
        tx_wave = np.concatenate([np.zeros(delay_samples, dtype=np.float64), tx_wave])
    target_len = int(SLOT_SECONDS * SAMPLE_RATE)
    if len(tx_wave) < target_len:
        pad_n = target_len - len(tx_wave)
        t_tail = np.arange(1, pad_n + 1) / SAMPLE_RATE
        last_p = phase[-1] if delay_samples == 0 else (
            2.0 * np.pi * (CENTER_FREQ + freq_offset_hz) * (delay_samples / SAMPLE_RATE) + phase[-1]
        )
        tx_wave = np.concatenate([tx_wave, np.cos(last_p + 2.0 * np.pi * (CENTER_FREQ + freq_offset_hz) * t_tail)])
    return tx_wave[:target_len]


def fft_symbol_power(seg: np.ndarray, fft_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    win = np.hanning(len(seg))
    spec = np.fft.rfft(seg * win, n=fft_size)
    psd = (np.abs(spec) ** 2) + 1e-15
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / SAMPLE_RATE)
    return freqs, psd


def interp_tone_power(freqs: np.ndarray, psd: np.ndarray, target_freq: float) -> float:
    idx = int(np.argmin(np.abs(freqs - target_freq)))
    if 0 < idx < len(psd) - 1:
        y0, y1, y2 = np.log(psd[idx - 1]), np.log(psd[idx]), np.log(psd[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            return float(np.exp(y1 - 0.25 * (y0 - y2) * delta))
    return float(psd[idx])


def estimate_dt_df_fft(rx_signal: np.ndarray, df_min: float = -80.0, df_max: float = 80.0, df_step: float = 0.5):
    core_start = int(0.25 * SAMPLES_PER_SYM)
    core_end = int(0.75 * SAMPLES_PER_SYM)
    core_len = core_end - core_start
    fft_size = 4096
    preamble_len = len(PREAMBLE_SYMS)
    max_start = max(1, len(rx_signal) - (preamble_len * SAMPLES_PER_SYM + core_end))
    coarse_step = max(1, SAMPLES_PER_SYM // 4)
    candidate_starts = list(range(0, max_start, coarse_step))

    pre_psds = [
        (
            start_idx,
            [
                fft_symbol_power(
                    rx_signal[start_idx + p * SAMPLES_PER_SYM + core_start : start_idx + p * SAMPLES_PER_SYM + core_end],
                    fft_size=fft_size,
                )
                for p in range(preamble_len)
            ],
        )
        for start_idx in candidate_starts
    ]

    tone_offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * TONE_SPACING
    best_score = -np.inf
    best_df = 0.0
    best_coarse_idx = 0

    for df in np.arange(df_min, df_max + 0.5 * df_step, df_step):
        t_freqs = CENTER_FREQ + float(df) + tone_offsets
        for start_idx, sym_psds in pre_psds:
            score = 0.0
            for p_idx, expected_sym in enumerate(PREAMBLE_SYMS):
                freqs, psd = sym_psds[p_idx]
                log_p = np.log(np.array([interp_tone_power(freqs, psd, tf) for tf in t_freqs]))
                score += float(log_p[expected_sym] - np.mean(np.delete(log_p, expected_sym)))
            if score > best_score:
                best_score = score
                best_df = float(df)
                best_coarse_idx = start_idx

    fine_step = max(1, SAMPLES_PER_SYM // 16)
    win_start = max(0, best_coarse_idx - coarse_step)
    win_end = min(max_start, best_coarse_idx + coarse_step + 1)
    best_fine_score = -np.inf
    best_fine_idx = best_coarse_idx
    t_freqs_fine = CENTER_FREQ + best_df + tone_offsets

    for start_idx in range(win_start, win_end, fine_step):
        score = 0.0
        for p_idx, expected_sym in enumerate(PREAMBLE_SYMS):
            s0 = start_idx + p_idx * SAMPLES_PER_SYM + core_start
            freqs, psd = fft_symbol_power(rx_signal[s0 : s0 + core_len], fft_size=fft_size)
            log_p = np.log(np.array([interp_tone_power(freqs, psd, tf) for tf in t_freqs_fine]))
            score += float(log_p[expected_sym] - np.mean(np.delete(log_p, expected_sym)))
        if score > best_fine_score:
            best_fine_score = score
            best_fine_idx = start_idx

    return best_fine_idx / SAMPLE_RATE, best_df, best_fine_idx, best_fine_score


def symbol_soft_llr_from_psd(freqs: np.ndarray, psd: np.ndarray, center_f: float) -> tuple[int, np.ndarray]:
<<<<<<< HEAD
    t_freqs = center_f + np.array([-1.5, -0.5, 0.5, 1.5]) * TONE
=======
    t_freqs = center_f + np.array([-1.5, -0.5, 0.5, 1.5]) * TONE_SPACING
    log_p = np.log(np.array([interp_tone_power(freqs, psd, tf) for tf in t_freqs], dtype=np.float64) + 1e-15)
    best_sym = int(np.argmax(log_p))
    llr_b1 = float(np.max(log_p[[2, 3]]) - np.max(log_p[[0, 1]]))
    llr_b0 = float(np.max(log_p[[1, 3]]) - np.max(log_p[[0, 2]]))
    return best_sym, np.array([llr_b1, llr_b0], dtype=np.float64)


def decode_frame_v3(rx_signal: np.ndarray, meta: dict) -> dict:
    dt_s, df_hz, start_sample, score = estimate_dt_df_fft(rx_signal)
    f_center = CENTER_FREQ + df_hz
    core_start = int(0.25 * SAMPLES_PER_SYM)
    core_end = int(0.75 * SAMPLES_PER_SYM)
    core_len = core_end - core_start
    fft_size = 4096
    payload_start = start_sample + len(PREAMBLE_SYMS) * SAMPLES_PER_SYM
    num_syms = meta["num_payload_syms"]
    coded_bits_len = meta["coded_bits_len"]

    rx_bits_interleaved = np.zeros(num_syms * 2, dtype=np.uint8)
    rx_llr_interleaved = np.zeros(num_syms * 2, dtype=np.float64)

    for idx in range(num_syms):
        s0 = payload_start + idx * SAMPLES_PER_SYM + core_start
        s1 = s0 + core_len
        if s1 <= len(rx_signal):
            freqs, psd = fft_symbol_power(rx_signal[s0:s1], fft_size=fft_size)
            _, llr_pair = symbol_soft_llr_from_psd(freqs, psd, f_center)
            rx_llr_interleaved[2 * idx : 2 * idx + 2] = llr_pair
            rx_bits_interleaved[2 * idx] = 1 if llr_pair[0] >= 0 else 0
            rx_bits_interleaved[2 * idx + 1] = 1 if llr_pair[1] >= 0 else 0

    rx_coded_bits = deinterleave_array(rx_bits_interleaved[:coded_bits_len], coded_bits_len, rows=8)
    rx_coded_llr = deinterleave_array(rx_llr_interleaved[:coded_bits_len], coded_bits_len, rows=8)

    decoded_bits_list = []
    for b_idx in range(meta["num_11bit_blocks"]):
        sl = slice(b_idx * 15, (b_idx + 1) * 15)
        cw_15 = 0
        for bit in rx_coded_bits[sl]:
            cw_15 = (cw_15 << 1) | int(bit)
        val_11 = decode_block_15_11_soft(cw_15, rx_coded_llr[sl])
        for shift in range(10, -1, -1):
            decoded_bits_list.append((val_11 >> shift) & 1)

    rx_data_bits = np.array(decoded_bits_list[: meta["data_bits_len"]], dtype=np.uint8)
    rx_bytes = bytes(np.packbits(rx_data_bits)[: meta["payload_bytes_len"] + 2])
    body = rx_bytes[:-2]
    crc_ok = int.from_bytes(rx_bytes[-2:], "big") == crc16_ccitt(body)
    return {
        "text": body.decode("ascii", errors="replace").rstrip(),
        "crc_ok": crc_ok,
        "dt_s": dt_s,
        "df_hz": df_hz,
        "sync_score": score,
    }


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = np.mean(signal ** 2)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return signal + rng.normal(0.0, np.sqrt(noise_power), size=len(signal))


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
    rng = np.random.default_rng(123)
    meta = build_frame_v3("IW1FZR JN45BL", payload_bytes_len=13)
    tx_sig = modulate_4gfsk(meta["symbols"], freq_offset_hz=25.0, start_delay_s=0.22)
    for snr in [20.0, 6.0, 1.0, -2.0]:
        res = decode_frame_v3(add_awgn(tx_sig, snr_db=snr, rng=rng), meta)
        print(f"SNR={snr:+5.1f} dB | CRC={str(res['crc_ok']):5s} | DT={res['dt_s']:.3f}s | dF={res['df_hz']:+5.1f}Hz | RX='{res['text']}'")
>>>>>>> c13849a (fix(dsp): refine DT/dF step and max-log LLR in fzrft3_proto_v3.py)
