#!/usr/bin/env python3
"""Compile all GLSL 4.60 compute shaders in core/kernels/gpu/vk/shaders/*.comp
to SPIR-V 1.6 C++ headers in core/kernels/gpu/vk/spv/<name>.spv.h."""
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER_DIR = ROOT / "core" / "kernels" / "gpu" / "vk" / "shaders"
OUT_DIR = ROOT / "core" / "kernels" / "gpu" / "vk" / "spv"

DEFAULT_GLSLANG = r"C:\Users\splen\Desktop\custom_inference\tools\glslang\bin\glslang.exe"


def main():
    glslang = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GLSLANG", DEFAULT_GLSLANG)
    if not Path(glslang).exists():
        print(f"ERROR: glslang not found at {glslang}", file=sys.stderr)
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comps = sorted(SHADER_DIR.glob("*.comp"))
    if not comps:
        print("No .comp shaders found.")
        return

    for comp in comps:
        stem = comp.stem
        spv_path = OUT_DIR / f"{stem}.spv"
        hdr_path = OUT_DIR / f"{stem}.spv.h"
        cmd = [glslang, "-V", "--target-env", "vulkan1.4", "-I" + str(SHADER_DIR), "-o", str(spv_path), str(comp)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FAIL {comp.name}:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
            sys.exit(res.returncode)

        raw = spv_path.read_bytes()
        assert len(raw) % 4 == 0, f"SPIR-V length not multiple of 4: {spv_path}"
        words = struct.unpack(f"<{len(raw) // 4}I", raw)

        lines = [
            f"// Auto-generated from {comp.name} — do not edit.",
            "#pragma once",
            "#include <cstdint>",
            f"static const uint32_t spv_{stem}[] = {{",
        ]
        for i in range(0, len(words), 12):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 12])
            lines.append(f"    {chunk},")
        lines.append("};")
        hdr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        spv_path.unlink(missing_ok=True)
        print(f"OK   {comp.name} -> {hdr_path.name} ({len(raw)} bytes)")


if __name__ == "__main__":
    main()
