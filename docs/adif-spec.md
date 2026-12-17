# FZRFT3 ADIF Logging Specification

## Primary Mode and Submode

In ADIF (`3.x`), **FZRFT3** is logged under the `MFSK` mode family with `SUBMODE` set to `FZRFT3`:

```text
<MODE:4>MFSK <SUBMODE:6>FZRFT3
```

## Example QSO Record

```text
<CALL:6>IU1PJO <GRIDSQUARE:6>JN45BL <MODE:4>MFSK <SUBMODE:6>FZRFT3 <RST_SENT:3>-04 <RST_RCVD:3>-07 <QSO_DATE:8>20261217 <TIME_ON:6>100000 <TIME_OFF:6>100015 <BAND:2>6m <FREQ:8>50.31800 <MY_CALL:6>IW1FZR <MY_GRIDSQUARE:6>JN45BL <COMMENT:16>FZRFT3 QSO 5.0s <EOR>
```

## Parser & Logger Rules

1. **Import / Display:** When `MODE == "MFSK"` and `SUBMODE == "FZRFT3"`, display `FZRFT3` as the effective mode in the UI while preserving both `mode` and `submode` fields in storage.
2. **Export:** Always emit both `<MODE:4>MFSK` and `<SUBMODE:6>FZRFT3` so parsers without submode awareness still recognize the `MFSK` family.
3. **External Logbooks / LoTW:** Until `FZRFT3` is officially listed in external submode tables (such as TQSL), map or verify submode handling according to the target service's rules before uploading.
