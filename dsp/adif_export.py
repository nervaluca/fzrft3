from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re


def _tag(name: str, value: str) -> str:
    clean = str(value).strip()
    return f"<{name}:{len(clean)}>{clean}"


def extract_callsign(text: str, default: str = "IW1FZR") -> str:
    tokens = re.findall(r"[A-Z0-9]{2,3}[0-9][A-Z0-9]{1,4}", text.upper())
    return tokens[0] if tokens else default


def extract_grid(text: str) -> str:
    m = re.search(r"\b([A-R]{2}[0-9]{2}(?:[A-X]{2})?)\b", text.upper())
    return m.group(1) if m else ""


def build_adif_record(
    text: str,
    snr_db: float,
    df_hz: float,
    dt_s: float = 0.180,
    freq_mhz: float = 14.074,
    mode: str = "FZRFT3",
    station_call: str = "IW1FZR",
    my_grid: str = "JN45BL",
    utc_dt: datetime | None = None,
) -> str:
    now = utc_dt.astimezone(timezone.utc) if utc_dt else datetime.now(timezone.utc)
    qso_date = now.strftime("%Y%m%d")
    time_on = now.strftime("%H%M%S")
    call = extract_callsign(text, default=station_call)
    grid = extract_grid(text)
    rst_rcvd = f"{snr_db:+.0f}" if snr_db < 0 else f"+{snr_db:.0f}"
    comment = f"FZRFT3 dF={df_hz:+.1f}Hz DT={dt_s:.3f}s RAW={text.strip()}"

    parts = [
        _tag("CALL", call),
        _tag("QSO_DATE", qso_date),
        _tag("TIME_ON", time_on),
        _tag("FREQ", f"{freq_mhz:.6f}"),
        _tag("MODE", mode),
        _tag("RST_RCVD", rst_rcvd),
        _tag("STATION_CALLSIGN", station_call),
        _tag("MY_GRIDSQUARE", my_grid),
    ]
    if grid:
        parts.append(_tag("GRIDSQUARE", grid))
    parts.append(_tag("COMMENT", comment))
    parts.append("<EOR>")
    return " ".join(parts)


def append_adif_qso(
    path: str | Path,
    text: str,
    snr_db: float,
    df_hz: float,
    dt_s: float = 0.180,
    freq_mhz: float = 14.074,
    mode: str = "FZRFT3",
    station_call: str = "IW1FZR",
    my_grid: str = "JN45BL",
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not out_path.exists():
        header = (
            "ADIF FZRFT3 Export\n"
            + _tag("ADIF_VER", "3.1.4") + "\n"
            + _tag("PROGRAMID", "FZRFT3-WSJTX-GUI") + "\n"
            + "<EOH>\n"
        )
        out_path.write_text(header, encoding="utf-8")

    record = build_adif_record(
        text=text,
        snr_db=snr_db,
        df_hz=df_hz,
        dt_s=dt_s,
        freq_mhz=freq_mhz,
        mode=mode,
        station_call=station_call,
        my_grid=my_grid,
    )
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(record + "\n")
    return out_path
