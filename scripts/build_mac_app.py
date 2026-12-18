"""
Compile et assemble l'application Mac native « App LoRA vivante.app »
(Swift + WebKit Metal natif, ~150 Ko de binaire, zéro Electron, zéro dépendance).
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWIFT_SRC = ROOT / "mac_app" / "AppLoRAVivante.swift"
APP_OUT = ROOT / "App LoRA vivante.app"


def _write_png_rgba(path: Path, width: int, height: int, pixels: bytearray) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # filter type None
        raw.extend(pixels[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _render_icon_png(path: Path, size: int = 512) -> None:
    """Génère une icône obsidienne minimaliste (#07080d) avec cône soyeux rose-champagne & étoile."""
    px = bytearray(size * size * 4)
    cx = size * 0.50
    apex_y = size * 0.74
    top_y = size * 0.24
    half_top_w = size * 0.30
    radius = size * 0.22

    for y in range(size):
        for x in range(size):
            # Fond arrondi macOS (squircle approché)
            dx = max(0.0, abs(x - cx) - (size * 0.5 - radius))
            dy = max(0.0, abs(y - size * 0.5) - (size * 0.5 - radius))
            dist_corner = math.hypot(dx, dy)
            if dist_corner > radius + 1.0:
                continue
            alpha = 1.0 if dist_corner <= radius - 1.0 else max(0.0, (radius + 1.0 - dist_corner) * 0.5)

            # Base obsidienne avec halo subtil
            r, g, b = 7.0, 8.0, 14.0

            # Grille micro-points en bas et en haut
            if y > size * 0.66 and y < size * 0.84:
                gx = (x - cx) / (size * 0.42)
                gy = (y - size * 0.75) / (size * 0.10)
                if abs(gx) < 0.92 and abs(gy) < 0.92:
                    if (x % 14) < 2 and (y % 12) < 2:
                        fade = max(0.0, (1.0 - gx * gx) * (1.0 - gy * gy))
                        r += 95.0 * fade
                        g += 102.0 * fade
                        b += 122.0 * fade

            # Cône de soie (du foyer bas vers le plateau haut)
            if top_y <= y <= apex_y:
                t = (apex_y - y) / max(1.0, apex_y - top_y)  # 0 au foyer, 1 en haut
                half_w = 2.0 + half_top_w * t
                off = abs(x - cx)
                if off <= half_w:
                    norm_x = off / max(1.0, half_w)
                    # Filaments fins rayonnants
                    ray_phase = math.sin(norm_x * 26.0 * math.pi)
                    strand = 0.55 + 0.45 * max(0.0, ray_phase)
                    envelope = (1.0 - norm_x * norm_x) ** 0.7
                    intensity = envelope * strand * (0.45 + 0.55 * (1.0 - t * 0.55))
                    # Rose-champagne au centre, argent sur les bords
                    r += (232.0 * (1.0 - norm_x * 0.4) + 165.0 * (norm_x * 0.4)) * intensity * 0.78
                    g += (199.0 * (1.0 - norm_x * 0.4) + 178.0 * (norm_x * 0.4)) * intensity * 0.74
                    b += (188.0 * (1.0 - norm_x * 0.4) + 210.0 * (norm_x * 0.4)) * intensity * 0.82

            # Plateau lumineux supérieur
            if abs(y - top_y) < size * 0.028 and abs(x - cx) < half_top_w * 1.04:
                py_f = max(0.0, 1.0 - abs(y - top_y) / (size * 0.028))
                px_f = max(0.0, 1.0 - (abs(x - cx) / (half_top_w * 1.04)) ** 2)
                glow = py_f * px_f * 0.65
                r += 235.0 * glow
                g += 206.0 * glow
                b += 196.0 * glow

            # Étoile focale au sommet bas du cône
            d_star = math.hypot(x - cx, y - apex_y) / (size * 0.075)
            if d_star < 1.5:
                star = math.exp(-d_star * d_star * 2.8)
                r += 255.0 * star
                g += 238.0 * star
                b += 230.0 * star

            idx = (y * size + x) * 4
            px[idx] = min(255, int(r))
            px[idx + 1] = min(255, int(g))
            px[idx + 2] = min(255, int(b))
            px[idx + 3] = min(255, int(alpha * 255))

    _write_png_rgba(path, size, size, px)


def _build_icns(dest_icns: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        base_png = tmp_path / "icon_512.png"
        _render_icon_png(base_png, 512)

        iconset = tmp_path / "AppIcon.iconset"
        iconset.mkdir()
        sizes = [
            ("icon_16x16.png", 16),
            ("icon_16x16@2x.png", 32),
            ("icon_32x32.png", 32),
            ("icon_32x32@2x.png", 64),
            ("icon_128x128.png", 128),
            ("icon_128x128@2x.png", 256),
            ("icon_256x256.png", 256),
            ("icon_256x256@2x.png", 512),
            ("icon_512x512.png", 512),
        ]
        for fname, sz in sizes:
            subprocess.run(
                ["/usr/bin/sips", "-z", str(sz), str(sz), str(base_png), "--out", str(iconset / fname)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        subprocess.run(
            ["/usr/bin/iconutil", "-c", "icns", str(iconset), "-o", str(dest_icns)],
            check=True,
        )


def build() -> None:
    if APP_OUT.exists():
        shutil.rmtree(APP_OUT)

    macos_dir = APP_OUT / "Contents" / "MacOS"
    res_dir = APP_OUT / "Contents" / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compiler le binaire natif Apple Silicon Swift + WebKit
    bin_path = macos_dir / "AppLoRAVivante"
    subprocess.run(
        [
            "/usr/bin/swiftc",
            "-O",
            "-framework",
            "Cocoa",
            "-framework",
            "WebKit",
            str(SWIFT_SRC),
            "-o",
            str(bin_path),
        ],
        check=True,
    )

    # 2. Générer l'icône macOS (.icns)
    _build_icns(res_dir / "AppIcon.icns")

    # 3. Écrire Info.plist
    plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>fr</string>
  <key>CFBundleExecutable</key>
  <string>AppLoRAVivante</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>fr.axelphilippe.apploravivante</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>App LoRA vivante</string>
  <key>CFBundleDisplayName</key>
  <string>App LoRA vivante</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
"""
    (APP_OUT / "Contents" / "Info.plist").write_text(plist, encoding="utf-8")

    # Signature ad-hoc locale pour macOS Apple Silicon
    subprocess.run(["/usr/bin/codesign", "--force", "--deep", "-s", "-", str(APP_OUT)], check=True)

    size_kb = sum(p.stat().st_size for p in APP_OUT.rglob("*") if p.is_file()) / 1024.0
    print(f"[mac-app] Créé : {APP_OUT} ({size_kb:.1f} Ko)")


if __name__ == "__main__":
    build()
