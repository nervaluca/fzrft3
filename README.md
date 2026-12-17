# FZRFT3

Experimental amateur radio digital mode combining fast slot timing (`5.0 s`) with **4-GFSK** modulation, block error correction `(15, 11)`, interleaving, FFT frequency/time (`Δf` / `DT`) estimation, soft-LLR decoding, and standard ADIF logging (`MODE: MFSK`, `SUBMODE: FZRFT3`).

## Repository Structure

- `docs/adif-spec.md`: ADIF logging specification (`<MODE:4>MFSK <SUBMODE:6>FZRFT3`), import/export rules, and LoTW/external logbook notes.
- `dsp/fzrft3_proto.py`: v1 prototype with 4-GFSK modulation, AWGN simulation, and `CRC-16`.
- `dsp/fzrft3_proto_v2.py`: v2 prototype with `(15, 11)` block coding, block interleaving, and `DT` / `Δf` preamble estimation.
- `dsp/fzrft3_proto_v3.py`: v3 prototype with FFT spectral estimation, parabolic interpolation, soft-LLR calculation, and soft-assisted `(15, 11)` decoding.
- `dsp/fzrft3_multi_sim.py`: Multi-signal SSB passband simulation with iterative Successive Interference Cancellation (SIC).
- `dsp/fzrft3_waterfall.py`: STFT average spectrum and waterfall plot generator (`fzrft3_waterfall.png`).
- `gui/fzrft3_gui.py`: Tkinter + Matplotlib GUI integrating interactive waterfall/spectrum, `rigctld` CAT control, `.WAV` loader, FZRFT3 v3 decoder, and `.ADI` logger.

## Requirements

```bash
pip install numpy scipy matplotlib
```

## Quick Start hh

```bash
python dsp/fzrft3_proto_v3.py
python dsp/fzrft3_multi_sim.py
python dsp/fzrft3_waterfall.py
python gui/fzrft3_gui.py
```

## ADIF Format

```text
<MODE:4>MFSK <SUBMODE:6>FZRFT3
```
