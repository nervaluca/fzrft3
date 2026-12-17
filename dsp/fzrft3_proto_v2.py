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


def decode_block_15_11(cw_15bit: int) -> tuple[int, bool]:
    cw = cw_15bit & 0x7FFF
    rem = cw
    for shift in range(10, -1, -1):
        if rem & (1 << (shift + 4)):
            rem ^= GEN_POLY_15_11 << shift
    syndrome = rem & 0x0F
    if syndrome != 0 and syndrome in SYNDROME_TO_BIT_POS:
        err_pos = SYNDROME_TO_BIT_POS[syndrome]
        cw ^= 1 << (14 - err_pos)
    return (cw >> 4) & 0x7FF, True


def bits_to_dibits(bits: np.ndarray) -> np.ndarray:
    if len(bits) % 2 != 0:
        bits = np.append(bits, 0)
    return ((bits[0::2].astype(np.int32) << 1) | bits[1::2].astype(np.int32))


def dibits_to_bits(dibits: np.ndarray, total_bits: int) -> np.ndarray:
    bits = np.empty(len(dibits) * 2, dtype=np.uint8)
    bits[0::2] = (dibits >> 1) & 1
    bits[1::2] = dibits & 1
    return bits[:total_bits]


def interleave_bits(bits: np.ndarray, rows: int = 8) -> np.ndarray:
    n = len(bits)
    if n == 0 or rows <= 1:
        return bits.copy()
    cols = int(np.ceil(n / rows))
    pad_len = rows * cols - n
    padded = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])
    return padded.reshape((rows, cols)).T.flatten()


def deinterleave_bits(rx_bits: np.ndarray, orig_len: int, rows: int = 8) -> np.ndarray:
    if orig_len == 0 or rows <= 1:
        return rx_bits[:orig_len].copy()
    cols = int(np.ceil(orig_len / rows))
    total_padded = rows * cols
    padded = np.zeros(total_padded, dtype=np.uint8)
    padded[: min(len(rx_bits), total_padded)] = rx_bits[: min(len(rx_bits), total_padded)]
    return padded.reshape((cols, rows)).T.flatten()[:orig_len]


def build_frame_v2(text_msg: str, payload_bytes_len: int = 12) -> dict:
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
    interleaved = interleave_bits(coded_bits, rows=8)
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


def tone_energies_for_symbol(seg: np.ndarray, center_f: float) -> np.ndarray:
    t_vec = np.arange(len(seg)) / SAMPLE_RATE
    tone_freqs = center_f + np.array([-1.5, -0.5, 0.5, 1.5]) * TONE_SPACING
    energies = np.zeros(4, dtype=np.float64)
    for idx, f in enumerate(tone_freqs):
        i_val = np.dot(seg, np.cos(2.0 * np.pi * f * t_vec))
        q_val = np.dot(seg, np.sin(2.0 * np.pi * f * t_vec))
        energies[idx] = i_val * i_val + q_val * q_val
    return energies


def estimate_dt_and_df(rx_signal: np.ndarray, df_min: float = -60.0, df_max: float = 60.0, df_step: float = 5.0):
    core_start = int(0.2 * SAMPLES_PER_SYM)
    core_end = int(0.8 * SAMPLES_PER_SYM)
    core_len = core_end - core_start
    preamble_len = len(PREAMBLE_SYMS)
    max_start = max(1, len(rx_signal) - (preamble_len * SAMPLES_PER_SYM + core_end))
    coarse_step = max(1, SAMPLES_PER_SYM // 4)
    best_score = -np.inf
    best_df = 0.0
    best_coarse_idx = 0

    for df in np.arange(df_min, df_max + 0.5 * df_step, df_step):
        f_center = CENTER_FREQ + float(df)
        for start_idx in range(0, max_start, coarse_step):
            score = 0.0
            for p_idx, expected_sym in enumerate(PREAMBLE_SYMS):
                s0 = start_idx + p_idx * SAMPLES_PER_SYM + core_start
                en = tone_energies_for_symbol(rx_signal[s0 : s0 + core_len], f_center)
                best_tone = int(np.argmax(en))
                total_en = np.sum(en) + 1e-12
                margin = (en[expected_sym] - np.max(np.delete(en, expected_sym))) / total_en
                score += margin + (0.5 if best_tone == expected_sym else 0.0)
            if score > best_score:
                best_score = score
                best_df = float(df)
                best_coarse_idx = start_idx

    fine_step = max(1, SAMPLES_PER_SYM // 16)
    win_start = max(0, best_coarse_idx - coarse_step)
    win_end = min(max_start, best_coarse_idx + coarse_step + 1)
    best_fine_score = -np.inf
    best_fine_idx = best_coarse_idx
    f_center_fine = CENTER_FREQ + best_df

    for start_idx in range(win_start, win_end, fine_step):
        score = 0.0
        for p_idx, expected_sym in enumerate(PREAMBLE_SYMS):
            s0 = start_idx + p_idx * SAMPLES_PER_SYM + core_start
            en = tone_energies_for_symbol(rx_signal[s0 : s0 + core_len], f_center_fine)
            score += (en[expected_sym] - np.mean(en)) / (np.sum(en) + 1e-12)
        if score > best_fine_score:
            best_fine_score = score
            best_fine_idx = start_idx

    return best_fine_idx / SAMPLE_RATE, best_df, best_fine_idx, best_fine_score


def decode_frame_v2(rx_signal: np.ndarray, meta: dict) -> dict:
    dt_s, df_hz, start_sample, score = estimate_dt_and_df(rx_signal)
    f_center = CENTER_FREQ + df_hz
    core_start = int(0.2 * SAMPLES_PER_SYM)
    core_end = int(0.8 * SAMPLES_PER_SYM)
    core_len = core_end - core_start
    payload_start_sample = start_sample + len(PREAMBLE_SYMS) * SAMPLES_PER_SYM
    num_syms = meta["num_payload_syms"]
    rx_dibits = np.zeros(num_syms, dtype=np.int32)

    for idx in range(num_syms):
        s0 = payload_start_sample + idx * SAMPLES_PER_SYM + core_start
        s1 = s0 + core_len
        if s1 <= len(rx_signal):
            en = tone_energies_for_symbol(rx_signal[s0:s1], f_center)
            rx_dibits[idx] = int(np.argmax(en))

    rx_coded_bits = deinterleave_bits(dibits_to_bits(rx_dibits, meta["coded_bits_len"]), meta["coded_bits_len"], rows=8)
    decoded_bits_list = []
    for b_idx in range(meta["num_11bit_blocks"]):
        chunk = rx_coded_bits[b_idx * 15 : (b_idx + 1) * 15]
        cw_15 = 0
        for bit in chunk:
            cw_15 = (cw_15 << 1) | int(bit)
        val_11, _ = decode_block_15_11(cw_15)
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
    meta = build_frame_v2("IW1FZR JN45BL", payload_bytes_len=13)
    tx_sig = modulate_4gfsk(meta["symbols"], freq_offset_hz=25.0, start_delay_s=0.22)
    for snr in [20.0, 6.0, 1.0]:
        res = decode_frame_v2(add_awgn(tx_sig, snr_db=snr, rng=rng), meta)
        print(f"SNR={snr:+5.1f} dB | CRC={str(res['crc_ok']):5s} | DT={res['dt_s']:.3f}s | dF={res['df_hz']:+5.1f}Hz | RX='{res['text']}'")
