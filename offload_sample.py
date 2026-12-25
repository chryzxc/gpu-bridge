"""Read-only Linux sysfs sampler for explicitly approved labs."""
import argparse
import json
from pathlib import Path
import re
import time


def gpu(root):
    try:
        state = (root / 'power/runtime_status').read_text().strip()
    except (ValueError, OSError):
        return {}
    if state != 'active':
        return {'suspended': state == 'suspended'}

    readings = {}
    try:
        readings['busy'] = int((root / 'gpu_busy_percent').read_text())
    except (ValueError, OSError):
        pass
    try:
        readings['used'] = round(int((root / 'mem_info_vram_used').read_text()) / 1048576, 1)
    except (ValueError, OSError, OverflowError):
        pass
    temperatures = []
    try:
        for sensor in root.glob('hwmon/*/temp*_input'):
            try:
                temperatures.append(int(sensor.read_text()) / 1000)
            except (ValueError, OSError, OverflowError):
                continue
    except OSError:
        pass
    if temperatures:
        readings['temp'] = max(temperatures)
    return readings

def cpu():
    with open('/proc/stat') as f: ticks=list(map(int,f.readline().split()[1:9]))
    return sum(ticks),sum(ticks[3:5])

def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--approved-lab', action='store_true', required=True)
    parser.add_argument('--slot', required=True)
    parser.add_argument('--seconds', type=int, default=10)
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]', args.slot):
        parser.error('Expected canonical PCI address')
    if not 1 <= args.seconds <= 3600:
        parser.error('Expected 1 to 3600 samples')
    root = Path('/sys/bus/pci/devices') / args.slot
    try:
        if not (root / 'class').read_text().strip().startswith(('0x03', '0x12')):
            parser.error('Expected graphics controller or accelerator')
        last, idle = cpu()
        for _ in range(args.seconds):
            time.sleep(1)
            total, now = cpu()
            usage = round(100 * (1 - (now - idle) / (total - last)), 1) if total > last else None
            print(json.dumps(dict(sample=True, cpu=usage, **gpu(root))), flush=True)
            last, idle = total, now
    except (OSError, ValueError):
        parser.error('Host counters unavailable')


if __name__ == '__main__':
    main()
