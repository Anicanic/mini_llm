#!/usr/bin/env python3
"""Detect Python / PyTorch / CUDA / GPU / bf16 and write ENV_REPORT.md."""

from __future__ import annotations

import argparse
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


def gather_report() -> str:
    lines: list[str] = []
    now = datetime.now(timezone.utc).isoformat()
    lines.append("# Environment Report")
    lines.append("")
    lines.append(f"Generated at: `{now}`")
    lines.append("")
    lines.append("## Python")
    lines.append("")
    lines.append(f"- Version: `{sys.version}`")
    lines.append(f"- Executable: `{sys.executable}`")
    lines.append(f"- Platform: `{platform.platform()}`")
    lines.append(f"- Machine: `{platform.machine()}`")
    lines.append("")

    try:
        import torch
    except ImportError:
        lines.append("## PyTorch / CUDA")
        lines.append("")
        lines.append("- torch: **NOT INSTALLED**")
        return "\n".join(lines) + "\n"

    lines.append("## PyTorch / CUDA")
    lines.append("")
    lines.append(f"- torch: `{torch.__version__}`")
    lines.append(f"- CUDA compiled: `{torch.version.cuda}`")
    lines.append(f"- CUDA available: `{torch.cuda.is_available()}`")
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    lines.append(f"- bf16 supported: `{bf16}`")
    lines.append(f"- cuDNN: `{torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}`")
    lines.append(f"- GPU count: `{torch.cuda.device_count() if torch.cuda.is_available() else 0}`")
    lines.append("")

    lines.append("## GPUs")
    lines.append("")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mem_gib = props.total_memory / (1024**3)
            lines.append(
                f"- GPU {i}: **{props.name}**, {mem_gib:.2f} GiB, SMs={props.multi_processor_count}"
            )
    else:
        lines.append("- No CUDA GPUs detected.")
    lines.append("")

    lines.append("## Other packages")
    lines.append("")
    for name in ("numpy", "yaml", "safetensors", "tokenizers", "tqdm"):
        try:
            mod = __import__(name if name != "yaml" else "yaml")
            ver = getattr(mod, "__version__", "unknown")
            key = "yaml_version" if name == "yaml" else f"{name}_version"
            lines.append(f"- {key}: `{ver}`")
        except ImportError:
            lines.append(f"- {name}: **NOT INSTALLED**")
    if torch.cuda.is_available():
        lines.append(f"- cudnn_version: `{torch.backends.cudnn.version()}`")
        lines.append(f"- torch_version: `{torch.__version__}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- This project prefers single-GPU bf16 training when available.")
    lines.append("- CUDA version is not pinned; use the locally installed PyTorch wheel.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ENV_REPORT.md"),
        help="Where to write the markdown report",
    )
    args = parser.parse_args()
    report = gather_report()
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
