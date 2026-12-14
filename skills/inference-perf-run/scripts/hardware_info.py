"""Read-only, best-effort snapshot of selected physical HCU devices."""

import re
import shutil
import subprocess
from datetime import datetime, timezone


_QUERIES = (("--showproductname",), ("--showmeminfo", "vram"), ("--showclocks",))
_HCU = re.compile(r"\bHCU\s*\[\s*(\d+)\s*\]\s*:\s*(.*?)(?=\bHCU\s*\[|$)", re.I)
_SERIES = re.compile(r"Card\s+Series\s*:\s*(.+)", re.I)
_MEMORY = re.compile(r"vram\s+Total\s+(?:(Used)\s+)?Memory\s*\(MiB\)\s*:\s*(\d+)", re.I)
_CLOCK = re.compile(r"(sclk|mclk)\s+clock\s+level\s*:\s*(\d+)\s*\(\s*(\d+(?:\.\d+)?)\s*MHz\s*\)", re.I)
_UNKNOWN = {"-", "n/a", "unknown", "none", "not available", "not supported", "unsupported"}


def _capacity(mib):
    """Only map a whole GiB or the observed 16 MiB shortfall to a display label."""
    if mib:
        for offset in (0, 16):
            gib, remainder = divmod(mib + offset, 1024)
            if not remainder and gib:
                return f"{gib}G"
    return None


def _parse(text, readings):
    for line in text.splitlines():
        for match in _HCU.finditer(line):
            device = int(match[1])
            if device not in readings:
                continue
            data = readings[device]
            value = match[2].strip()
            series = _SERIES.fullmatch(value)
            memory = _MEMORY.fullmatch(value)
            clock = _CLOCK.fullmatch(value)
            if series and series[1].strip().lower() not in _UNKNOWN:
                data["card_model"].add(series[1].strip())
            elif memory:
                if memory[1] or int(memory[2]) > 0:
                    data["vram_used_mib" if memory[1] else "vram_total_mib"].add(int(memory[2]))
            elif clock:
                mhz = float(clock[3])
                if 0 < mhz < float("inf"):
                    data[clock[1].lower()].add((int(clock[2]), mhz))


def probe(devices):
    """Return measured values by physical ID. Never change settings or infer unreported cards."""
    ids = list(devices)
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("devices must contain unique nonnegative integer HCU IDs")
    readings = {i: {k: set() for k in ("card_model", "vram_total_mib", "vram_used_mib",
                                         "sclk", "mclk")} for i in ids}
    cards, warnings = [], []
    sampled = None
    binary = shutil.which("hy-smi")
    if not ids:
        warnings.append("未提供物理 HCU 编号，未采集硬件信息")
    elif not binary:
        warnings.append("未找到 hy-smi，未采集硬件信息")
    else:
        for flags in _QUERIES:
            try:
                result = subprocess.run([binary, *flags], stdin=subprocess.DEVNULL,
                                        capture_output=True, text=True, encoding="utf-8",
                                        errors="replace", check=True, timeout=10)
            except subprocess.TimeoutExpired:
                warnings.append(f"hy-smi {flags[0]} 超时")
                continue
            except (OSError, subprocess.CalledProcessError) as exc:
                warnings.append(f"hy-smi {flags[0]} 失败 ({type(exc).__name__})")
                continue
            if flags == ("--showclocks",):
                sampled = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _parse(result.stdout, readings)

    for device, data in readings.items():
        # Repeated identical lines are harmless. Conflicting readings stay unknown.
        single = {key: next(iter(values)) if len(values) == 1 else None
                  for key, values in data.items()}
        card = dict(device=device, card_model=single["card_model"],
                    card_memory=_capacity(single["vram_total_mib"]),
                    vram_total_mib=single["vram_total_mib"], vram_used_mib=single["vram_used_mib"])
        for clock in ("sclk", "mclk"):
            card[clock + "_level"], card[clock + "_mhz"] = single[clock] or (None, None)
        missing = [k for k in ("card_model", "card_memory", "sclk_mhz", "mclk_mhz") if card[k] is None]
        if binary and missing:
            warnings.append(f"HCU[{device}] 缺失或无法确认 " + ", ".join(missing))
        cards.append(card)

    def common(key):
        values = {card[key] for card in cards}
        if len(values) == 1:
            return values.pop()
        if key in ("card_model", "card_memory") and len(values - {None}) > 1:
            warnings.append(f"所选 HCU 的 {key} 不一致")
        return None

    return dict(card_model=common("card_model"), card_memory=common("card_memory"),
                sclk_mhz=common("sclk_mhz"), mclk_mhz=common("mclk_mhz"),
                clocks_sampled_at_utc=sampled, cards=cards, warnings=warnings)
