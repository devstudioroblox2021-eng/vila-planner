#!/usr/bin/env python3
"""Polish and refine PlayerCar_Model.gltf into a studio-clean, game-optimized low-poly asset.

Refinements over baseline refine_car.py:
  1. Ruler-Straight Stripes & Reflections: Planar-projected UVs using exact shared pixels-per-meter
     constants eliminate ALL trapezoidal diagonal kinks/chevrons across front nose bevel, hood,
     roof, trunk ducktail, rear bevel, windshield, rear window, and side windows.
  2. Real Recessed Wheel Wells & Sculpted Arches: Polygonal 5-segment wheel-arch cutouts in the
     side body + dark inner wheel-well liners + beveled widebody fender arch flares wrapping smoothly
     around all 4 tires (zero body-tire clipping).
  3. Exact Grounding & 16-Sided True Circular Wheels: Wheel centers at y=0.081, R=0.081 with a
     bottom vertex sitting exactly at y=0.00000 (fixes 2.76mm hover), smooth cylindrical tread,
     dedicated tire rubber swatch (fixes missing UV['TIRE']), and matched sidewall/caliper orientation.
  4. Sculpted Fastback Greenhouse with 3D Pillars: Body-colored angled A-pillars, thick fastback
     C-pillars, crowned roof with subtle center ridge, recessed flush tinted glass panes, and
     gloss-black B-pillar (correct front/rear orientation on both left and right sides!).
  5. Sleeker Aero & Hardware: Tucked front splitter with tight corner winglets, integrated trunk
     ducktail kick, cleaner/slimmer GT airfoil wing with Gurney accent & beveled endplates,
     sculpted tapered side mirrors, low-profile shark-fin antenna, tucked rear diffuser with crisp
     vertical fins, and twin 8-sided rolled chrome exhaust pipes with recessed dark bores.
  6. Continuous Side Rocker Stripe & Clean Atlas: White/carbon rocker stripe flows seamlessly from
     front wheel arch to rear wheel arch, fuel cap only on driver's rear quarter (-X), clean plate
     characters (no barcode look), twin stripes uninterrupted down the hood (flanked by sleek
     louvered extractor vents), matched trunk stripe widths, baked seam/lower AO, and isolated
     color swatches.
"""
import base64
import io
import json
import math
import os
import struct
from PIL import Image, ImageDraw

OUT_GLTF = "/home/antigravity/PlayerCar_Model_refined.gltf"
OUT_ATLAS_SCRATCH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/0ae34273-4f39-48c7-b3e5-778157b41996/scratch/refined_car_atlas.png"
OUT_ATLAS_PUBLIC = "/home/antigravity/PlayerCar_Atlas_refined.png"

# Shared geometric & stripe constants (meters) so atlas drawing and 3D UVs stay 100% locked
STRIPE_GAP_HALF = 0.012    # inner gap half-width (total gap 2.4 cm)
STRIPE_WIDTH = 0.034       # each stripe width (3.4 cm)
STRIPE_BORDER = 0.004      # thin dark outline around stripes

# Reference half-widths (meters) for atlas X-projection
REF_HW_FRONT = 0.244       # maps x in [-0.244, +0.244] -> FRONT tile [0..256]
REF_HW_REAR = 0.244        # maps x in [-0.244, +0.244] -> REAR tile  [0..256]
REF_HW_TOP = 0.232         # maps x in [-0.232, +0.232] -> HOOD/TRUNK/ROOF tile [128 px wide]
REF_HW_WIN = 0.204         # maps x in [-0.204, +0.204] -> WINDSH/REARWIN tile [128 px wide]
REF_Z_SIDEWIN = (-0.208, 0.326)  # z range mapped across SIDEWIN tile [128 px wide]
REF_Z_SIDEBODY = (-0.251, 0.251) # exact span between front & rear wheel arch lips


def _px_x(x_m, x0, x1, ref_hw):
    cx = 0.5 * (x0 + x1)
    half_px = 0.5 * (x1 - x0)
    return cx + (x_m / ref_hw) * half_px


def _u_x(x_m, x0, x1, ref_hw):
    return _px_x(x_m, x0, x1, ref_hw) / 512.0


def _v_t(t, y0, y1):
    return (y0 + t * (y1 - y0)) / 512.0


# ---------- Atlas generator (drawn at 1024x1024, downsampled with LANCZOS to 512x512) ----------
def build_atlas():
    S = 2  # 2x supersampling
    W = 512 * S
    img = Image.new("RGB", (W, W), (196, 26, 33))
    d = ImageDraw.Draw(img)

    def r(x0, y0, x1, y1, **kw):
        d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], **kw)

    def poly(pts, **kw):
        d.polygon([(x * S, y * S) for x, y in pts], **kw)

    def line(pts, width=1, **kw):
        d.line([(x * S, y * S) for x, y in pts], width=max(1, int(round(width * S))), **kw)

    def ell(x0, y0, x1, y1, **kw):
        d.ellipse([x0 * S, y0 * S, x1 * S, y1 * S], **kw)

    def vgrad(x0, y0, x1, y1, c_top, c_bot, steps=16):
        for i in range(steps):
            t = i / max(1, steps - 1)
            yy0 = y0 + (y1 - y0) * (i / steps)
            yy1 = y0 + (y1 - y0) * ((i + 1) / steps) + 0.5
            col = tuple(int(c_top[k] * (1 - t) + c_bot[k] * t) for k in range(3))
            r(x0, yy0, x1, min(y1, yy1), fill=col)

    RED_BASE = (198, 28, 34)
    RED_DARK = (148, 18, 24)
    RED_DEEP = (104, 12, 17)
    RED_HI = (226, 48, 54)
    WHITE = (242, 244, 247)
    CARBON = (32, 35, 42)
    CARBON_HI = (50, 55, 64)
    CARBON_LO = (18, 20, 25)
    TRIM = (21, 23, 28)
    TIRE = (34, 36, 40)
    TIRE_HI = (50, 53, 59)
    SILVER = (198, 206, 216)
    GUNMETAL = (112, 120, 132)
    CHROME = (228, 234, 242)
    GLASS_BASE = (22, 34, 50)
    GLASS_MID = (38, 60, 84)
    GLASS_HI = (94, 130, 166)
    GLASS_HI2 = (154, 190, 220)

    def draw_stripes_m(x0, x1, ref_hw, y0, y1):
        # Twin crisp white racing stripes using EXACT meter coordinates
        for sgn in (-1.0, 1.0):
            inner = sgn * STRIPE_GAP_HALF
            outer = sgn * (STRIPE_GAP_HALF + STRIPE_WIDTH)
            b_in = sgn * (STRIPE_GAP_HALF - STRIPE_BORDER)
            b_out = sgn * (STRIPE_GAP_HALF + STRIPE_WIDTH + STRIPE_BORDER)
            px_bi, px_bo = sorted((_px_x(b_in, x0, x1, ref_hw), _px_x(b_out, x0, x1, ref_hw)))
            px_si, px_so = sorted((_px_x(inner, x0, x1, ref_hw), _px_x(outer, x0, x1, ref_hw)))
            r(px_bi, y0, px_bo, y1, fill=RED_DEEP)
            r(px_si, y0, px_so, y1, fill=WHITE)

    # ==========================================================
    # 1. FRONT FASCIA + NOSE BEVEL: (0..256, 0..128)
    #    Bevel: y in [0..26], Vertical fascia: y in [26..128]
    # ==========================================================
    vgrad(0, 0, 256, 26, RED_BASE, RED_HI, steps=8)
    vgrad(0, 26, 256, 128, RED_BASE, RED_DARK, steps=16)
    # Subtle baked AO along lower fascia lip
    vgrad(0, 108, 256, 128, RED_DARK, (88, 12, 16), steps=8)
    # Exact-width stripes running down nose bevel and stopping cleanly above grille!
    draw_stripes_m(0, 256, REF_HW_FRONT, 0, 42)
    # Metallic diamond sports badge centered between stripes
    poly([(128, 23), (135, 31), (128, 39), (121, 31)], fill=CHROME, outline=CARBON)
    poly([(128, 26), (132, 31), (128, 36), (124, 31)], fill=RED_HI)

    # Aggressive wide trapezoidal center grille
    poly([(64, 52), (192, 52), (182, 108), (74, 108)], fill=CARBON_LO, outline=CARBON_HI)
    for gy in range(60, 106, 9):
        line([(68, gy), (188, gy)], width=2.0, fill=CARBON_HI)
    for gx in range(86, 178, 18):
        line([(gx, 54), (gx, 106)], width=1.2, fill=(38, 42, 50))
    # Lower splitter recess band
    r(74, 104, 182, 110, fill=TRIM)

    # Sculpted side brake-duct intakes
    for sgn, x_in, x_out in [(-1, 56, 14), (1, 200, 242)]:
        pts = [(x_out, 68), (x_in, 76), (x_in - sgn * 8, 108), (x_out + sgn * 6, 108)]
        poly(pts, fill=CARBON_LO, outline=CARBON_HI)
        line([(min(x_in, x_out) + 6, 88), (max(x_in, x_out) - 6, 88)], width=1.8, fill=CARBON_HI)
        line([(min(x_in, x_out) + 8, 99), (max(x_in, x_out) - 8, 99)], width=1.8, fill=CARBON_HI)
        fx0 = min(x_out, x_in) + 8
        fx1 = max(x_out, x_in) - 10
        r(fx0, 76, fx1, 81, fill=(224, 238, 255))

    # Sleek swept angular LED Headlights (symmetric left/right)
    for is_right in (False, True):
        if not is_right:
            hx = [(10, 29), (74, 38), (67, 60), (16, 52)]
            drl = [(16, 50), (65, 57)]
            proj1 = (28, 36, 43, 49)
            proj2 = (47, 39, 60, 51)
            amb = [(11, 31), (23, 33), (21, 47), (16, 48)]
        else:
            hx = [(246, 29), (182, 38), (189, 60), (240, 52)]
            drl = [(240, 50), (191, 57)]
            proj1 = (213, 36, 228, 49)
            proj2 = (196, 39, 209, 51)
            amb = [(245, 31), (233, 33), (235, 47), (240, 48)]
        poly(hx, fill=(14, 18, 26), outline=CARBON_HI)
        poly([(x + (2 if x < 128 else -2), y + (2 if y < 44 else -2)) for x, y in hx], fill=(38, 46, 62))
        poly(amb, fill=(246, 162, 34))
        ell(*proj1, fill=(226, 242, 255), outline=(136, 172, 218))
        ell(proj1[0] + 3.5, proj1[1] + 2.5, proj1[2] - 3.5, proj1[3] - 2.5, fill=(255, 255, 255))
        ell(*proj2, fill=(208, 230, 252), outline=(126, 162, 208))
        line(drl, width=3.2, fill=(238, 250, 255))

    # Bottom carbon strip backing behind splitter
    r(0, 114, 256, 128, fill=CARBON)

    # ==========================================================
    # 2. REAR FASCIA + BEVEL: (0..256, 128..256)
    #    Bevel: y in [128..154], Vertical fascia: y in [154..256]
    # ==========================================================
    vgrad(0, 128, 256, 154, RED_HI, RED_BASE, steps=8)
    vgrad(0, 154, 256, 256, RED_BASE, RED_DARK, steps=16)
    # Exact-width stripes running down rear ducktail bevel to taillight bezel!
    draw_stripes_m(0, 256, REF_HW_REAR, 128, 156)

    # Full-width gloss-dark LED taillight bezel bar
    r(12, 156, 244, 194, fill=CARBON_LO)
    r(12, 156, 244, 159, fill=CARBON_HI)
    for x0, x1 in [(18, 86), (170, 238)]:
        r(x0, 162, x1, 188, fill=(118, 12, 18))
        r(x0 + 4, 165, x1 - 4, 174, fill=(255, 44, 42))
        r(x0 + 8, 167, x1 - 8, 171, fill=(255, 118, 96))
        if x0 < 128:
            r(x0 + 4, 177, x0 + 28, 185, fill=(255, 176, 38))
            r(x0 + 32, 177, x1 - 17, 185, fill=(255, 68, 56))
            r(x1 - 13, 177, x1 - 4, 185, fill=(236, 242, 248))
        else:
            r(x0 + 4, 177, x0 + 13, 185, fill=(236, 242, 248))
            r(x0 + 17, 177, x1 - 32, 185, fill=(255, 68, 56))
            r(x1 - 28, 177, x1 - 4, 185, fill=(255, 176, 38))
    # Subtle full-width LED connecting strip + rear badge
    r(88, 171, 168, 177, fill=(182, 24, 28))
    r(94, 173, 162, 175, fill=(255, 68, 62))
    poly([(128, 162), (134, 168), (128, 174), (122, 168)], fill=CHROME, outline=CARBON)

    # Recessed license plate pocket with crisp Mercosul-style plate (subtle varied glyph strokes)
    r(94, 198, 162, 224, fill=RED_DEEP)
    r(99, 201, 157, 221, fill=WHITE, outline=TRIM)
    r(99, 201, 157, 206, fill=(30, 72, 158))
    # Clean letterforms ("GT 32R" stylized abstract strokes instead of barcode!)
    pl_col = (38, 42, 52)
    r(105, 209, 107, 217, fill=pl_col); r(105, 209, 111, 211, fill=pl_col); r(105, 215, 111, 217, fill=pl_col); r(109, 213, 111, 217, fill=pl_col)
    r(114, 209, 120, 211, fill=pl_col); r(116, 209, 118, 217, fill=pl_col)
    r(124, 212, 127, 214, fill=(120, 128, 140))
    r(131, 209, 136, 211, fill=pl_col); r(134, 209, 136, 217, fill=pl_col); r(131, 213, 136, 214, fill=pl_col); r(131, 215, 136, 217, fill=pl_col)
    r(139, 209, 144, 211, fill=pl_col); r(142, 209, 144, 214, fill=pl_col); r(139, 213, 144, 214, fill=pl_col); r(139, 213, 141, 217, fill=pl_col); r(139, 215, 144, 217, fill=pl_col)
    r(147, 209, 149, 217, fill=pl_col); r(147, 209, 152, 211, fill=pl_col); r(150, 209, 152, 213, fill=pl_col); r(147, 213, 151, 214, fill=pl_col); line([(149, 214), (152, 217)], width=1.6, fill=pl_col)

    # Outer lower red corner reflectors
    r(22, 209, 52, 216, fill=(238, 44, 40), outline=RED_DEEP)
    r(204, 209, 234, 216, fill=(238, 44, 40), outline=RED_DEEP)

    # Lower carbon diffuser valance backing (subtle AO)
    vgrad(0, 228, 256, 256, CARBON, CARBON_LO, steps=6)
    r(16, 233, 240, 256, fill=CARBON_LO)
    for fx in [68, 92, 116, 140, 164, 188]:
        r(fx - 2, 234, fx + 2, 256, fill=CARBON_HI)

    # ==========================================================
    # 3. HOOD: (256..384, 0..256)
    #    Uninterrupted twin stripes + flanking sleek extractor louvers!
    # ==========================================================
    r(256, 0, 384, 256, fill=RED_BASE)
    # Sculpted side shoulder AO + crease highlights
    vgrad(256, 226, 384, 256, RED_BASE, RED_DARK, steps=8)  # subtle cowl AO
    r(256, 0, 266, 256, fill=RED_DARK)
    r(374, 0, 384, 256, fill=RED_DARK)
    r(266, 0, 273, 256, fill=RED_HI)
    r(367, 0, 374, 256, fill=RED_HI)
    # Crisp hood shutlines
    line([(263, 4), (263, 248)], width=1.5, fill=RED_DEEP)
    line([(377, 4), (377, 248)], width=1.5, fill=RED_DEEP)
    line([(263, 248), (377, 248)], width=1.5, fill=RED_DEEP)
    # Subtle dark cowl vent trim strip right before windshield
    r(274, 246, 366, 256, fill=TRIM)
    # Clean continuous twin racing stripes (exact meter projection!)
    draw_stripes_m(256, 384, REF_HW_TOP, 0, 256)
    # Twin flanking carbon heat-extractor louvers (NEVER cut across the stripes!)
    for vx0, vx1 in [(274, 294), (346, 366)]:
        poly([(vx0, 82), (vx1, 82), (vx1 - (2 if vx0 < 320 else 0), 156), (vx0 + (0 if vx0 < 320 else 2), 156)],
             fill=CARBON_LO, outline=RED_DEEP)
        for vy in range(90, 152, 12):
            line([(vx0 + 3, vy), (vx1 - 3, vy)], width=2.2, fill=CARBON_HI)
    # Subtle washer nozzles near cowl
    r(292, 232, 295, 236, fill=TRIM)
    r(345, 232, 348, 236, fill=TRIM)

    # ==========================================================
    # 4. TRUNK + INTEGRATED DUCKTAIL: (384..512, 0..256)
    #    Matched stripe widths all the way down (zero step!)
    # ==========================================================
    r(384, 0, 512, 256, fill=RED_BASE)
    vgrad(384, 0, 512, 28, RED_DARK, RED_BASE, steps=6)  # AO under rear window edge
    r(384, 0, 394, 256, fill=RED_DARK)
    r(502, 0, 512, 256, fill=RED_DARK)
    line([(394, 8), (394, 248)], width=1.5, fill=RED_DEEP)
    line([(502, 8), (502, 248)], width=1.5, fill=RED_DEEP)
    # Ducktail kick highlight band at rear edge (y=218..256)
    vgrad(384, 214, 512, 256, RED_BASE, RED_HI, steps=8)
    # Subtle wing-upright shadow patches on deck
    for sx in (414, 482):
        r(sx - 5, 166, sx + 5, 212, fill=(136, 16, 22))
    # Continuous twin stripes drawn AFTER highlight so widths match 100%!
    draw_stripes_m(384, 512, REF_HW_TOP, 0, 256)

    # ==========================================================
    # 5. ROOF: (0..128, 256..384)
    # ==========================================================
    r(0, 256, 128, 384, fill=RED_BASE)
    # Subtle center crown sheen & outer rail shadow
    r(0, 256, 10, 384, fill=RED_DARK)
    r(118, 256, 128, 384, fill=RED_DARK)
    r(54, 256, 74, 384, fill=RED_HI)
    line([(11, 256), (11, 384)], width=1.6, fill=TRIM)
    line([(117, 256), (117, 384)], width=1.6, fill=TRIM)
    draw_stripes_m(0, 128, REF_HW_TOP, 256, 384)
    r(0, 256, 128, 261, fill=TRIM)
    r(0, 379, 128, 384, fill=TRIM)

    # ==========================================================
    # 6. WINDSHIELD: (128..256, 256..384)  [no thick black border — 3D A-pillars frame it!]
    # ==========================================================
    vgrad(128, 256, 256, 384, GLASS_MID, GLASS_BASE, steps=14)
    # Clean diagonal stylized reflections (mapped via planar world X -> zero chevron!)
    poly([(144, 384), (174, 256), (196, 256), (166, 384)], fill=GLASS_HI)
    poly([(174, 384), (204, 256), (213, 256), (183, 384)], fill=GLASS_HI2)
    # Top sun-visor tint + interior mirror silhouette
    r(128, 256, 256, 268, fill=(14, 22, 34))
    r(183, 272, 201, 280, fill=(12, 16, 24))
    # Subtle rubber top/bottom seal
    r(128, 256, 256, 261, fill=TRIM)
    r(128, 379, 256, 384, fill=TRIM)
    # Crisp resting twin wipers
    line([(146, 376), (186, 366)], width=2.5, fill=(14, 16, 20))
    line([(194, 376), (234, 366)], width=2.5, fill=(14, 16, 20))

    # ==========================================================
    # 7. REAR WINDOW: (256..384, 256..384)
    # ==========================================================
    vgrad(256, 256, 384, 384, GLASS_MID, GLASS_BASE, steps=14)
    poly([(272, 384), (302, 256), (322, 256), (292, 384)], fill=GLASS_HI)
    poly([(300, 384), (330, 256), (338, 256), (308, 384)], fill=GLASS_HI2)
    for dy in range(278, 372, 12):
        line([(258, dy), (382, dy)], width=1.1, fill=(84, 100, 118))
    r(256, 256, 384, 262, fill=TRIM)
    r(256, 379, 384, 384, fill=TRIM)
    # Third brake light center top
    r(302, 263, 338, 268, fill=(228, 36, 40))

    # ==========================================================
    # 8. SIDE WINDOWS: (384..512, 256..384)
    #    u=left maps FRONT (-Z), u=right maps REAR (+Z) on BOTH sides!
    # ==========================================================
    vgrad(384, 256, 512, 384, GLASS_MID, GLASS_BASE, steps=14)
    poly([(404, 384), (428, 256), (448, 256), (424, 384)], fill=GLASS_HI)
    poly([(436, 384), (460, 256), (468, 256), (444, 384)], fill=GLASS_HI2)
    # Sleek gloss-black B-pillar divider placed cleanly between front door & rear quarter
    r(456, 256, 470, 384, fill=TRIM)
    r(384, 256, 512, 262, fill=TRIM)
    # Crisp lower gunmetal beltline trim strip
    r(384, 376, 512, 384, fill=GUNMETAL)
    r(384, 374, 512, 377, fill=TRIM)

    # ==========================================================
    # 9. WHEEL FACE: (0..128, 384..512)
    # ==========================================================
    r(0, 384, 128, 512, fill=TIRE)
    cx, cy = 64, 448
    ell(cx - 62, cy - 62, cx + 62, cy + 62, fill=TIRE)
    ell(cx - 56, cy - 56, cx + 56, cy + 56, fill=(27, 29, 34))
    # Red time-attack pinstripe around metallic alloy lip
    ell(cx - 46, cy - 46, cx + 46, cy + 46, fill=(208, 34, 40))
    ell(cx - 43, cy - 43, cx + 43, cy + 43, fill=SILVER)
    ell(cx - 38, cy - 38, cx + 38, cy + 38, fill=(20, 22, 28))
    # Ventilated brake rotor disc
    ell(cx - 29, cy - 29, cx + 29, cy + 29, fill=(86, 92, 102))
    ell(cx - 24, cy - 24, cx + 24, cy + 24, fill=(68, 74, 82))
    # Sport red brake caliper
    d.pieslice([(cx - 29) * S, (cy - 29) * S, (cx + 29) * S, (cy + 29) * S], start=-38, end=38, fill=(216, 36, 42))
    ell(cx - 18, cy - 18, cx + 18, cy + 18, fill=(24, 26, 32))
    # 5 twin-spokes
    for i in range(5):
        ang = i * (2 * math.pi / 5.0) - math.pi / 2.0
        for off_a in (-0.11, 0.11):
            a = ang + off_a
            nx, ny = -math.sin(a), math.cos(a)
            p_in = (cx + math.cos(a) * 10, cy + math.sin(a) * 10)
            p_out = (cx + math.cos(a) * 41, cy + math.sin(a) * 41)
            w_in, w_out = 2.8, 3.6
            sp = [
                (p_in[0] + nx * w_in, p_in[1] + ny * w_in),
                (p_out[0] + nx * w_out, p_out[1] + ny * w_out),
                (p_out[0] - nx * w_out, p_out[1] - ny * w_out),
                (p_in[0] - nx * w_in, p_in[1] - ny * w_in),
            ]
            poly(sp, fill=SILVER, outline=GUNMETAL)
            line([p_in, p_out], width=1.2, fill=CHROME)
    ell(cx - 13, cy - 13, cx + 13, cy + 13, fill=GUNMETAL, outline=CARBON)
    ell(cx - 7, cy - 7, cx + 7, cy + 7, fill=CARBON)
    ell(cx - 4, cy - 4, cx + 4, cy + 4, fill=RED_HI)
    for i in range(5):
        a = i * (2 * math.pi / 5.0)
        lx, ly = cx + math.cos(a) * 9.5, cy + math.sin(a) * 9.5
        ell(lx - 1.7, ly - 1.7, lx + 1.7, ly + 1.7, fill=CHROME)

    # ==========================================================
    # 10. TIRE TREAD: (128..256, 384..512)
    # ==========================================================
    r(128, 384, 256, 512, fill=TIRE)
    r(166, 384, 173, 512, fill=CARBON_LO)
    r(211, 384, 218, 512, fill=CARBON_LO)
    for ty in range(384, 512, 16):
        line([(132, ty + 2), (164, ty + 10)], width=2.4, fill=TIRE_HI)
        line([(252, ty + 2), (220, ty + 10)], width=2.4, fill=TIRE_HI)
        line([(176, ty + 6), (208, ty + 6)], width=2.4, fill=TIRE_HI)

    # ==========================================================
    # 11. SIDE BODY DETAIL: (256..384, 384..448)
    #     u=left maps FRONT arch (-0.251), u=right maps REAR arch (+0.251)
    #     Clean lower white/carbon rocker stripe + door seam + flush handle!
    # ==========================================================
    r(256, 384, 384, 448, fill=RED_BASE)
    vgrad(256, 384, 384, 392, RED_HI, RED_BASE, steps=4)
    vgrad(256, 412, 384, 424, RED_BASE, RED_DARK, steps=5)
    vgrad(256, 424, 384, 448, RED_DARK, (98, 12, 17), steps=6)
    # Crisp lower white + charcoal racing decal running edge-to-edge between arches
    r(256, 424, 384, 430, fill=WHITE)
    r(256, 430, 384, 434, fill=CARBON)
    # Door shutlines (scaled cleanly along [-0.251, +0.251])
    line([(278, 386), (278, 422)], width=1.4, fill=RED_DEEP)
    line([(356, 386), (356, 422)], width=1.4, fill=RED_DEEP)
    # Sleek flush dark door handle toward rear edge of door
    r(335, 396, 350, 401, fill=CARBON, outline=RED_DEEP)

    # ==========================================================
    # 12. ISOLATED COLOR SWATCHES (bottom-right, generous solid blocks)
    #     256..384 x 448..512 (2x2 -> 4 swatches)
    #     384..512 x 384..512 (3x2 -> 6 swatches, including TIRE!)
    # ==========================================================
    swatches = [
        (256, 448, 320, 480, RED_BASE),    # SW_RED
        (320, 448, 384, 480, RED_DARK),    # SW_RED_DARK
        (256, 480, 320, 512, RED_HI),      # SW_RED_HI
        (320, 480, 384, 512, WHITE),       # SW_WHITE
        (384, 384, 448, 426, CARBON),      # SW_CARBON
        (448, 384, 512, 426, CARBON_LO),   # SW_CARBON_LO
        (384, 426, 448, 468, GUNMETAL),    # SW_GUNMETAL
        (448, 426, 512, 468, CHROME),      # SW_CHROME
        (384, 468, 448, 512, TIRE),        # SW_TIRE (dedicated rubber swatch!)
        (448, 468, 512, 512, TRIM),        # SW_TRIM
    ]
    for x0, y0, x1, y1, col in swatches:
        r(x0, y0, x1, y1, fill=col)

    img_final = img.resize((512, 512), Image.LANCZOS)
    img_final.save(OUT_ATLAS_SCRATCH, "PNG", optimize=True)
    img_final.save(OUT_ATLAS_PUBLIC, "PNG", optimize=True)
    buf = io.BytesIO()
    img_final.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def uv_rect(x0, y0, x1, y1, pad=2.0):
    return (
        (x0 + pad) / 512.0,
        (y0 + pad) / 512.0,
        (x1 - pad) / 512.0,
        (y1 - pad) / 512.0,
    )


def uv_pt(x, y):
    return (x / 512.0, y / 512.0)


UV = {
    "WHEELFACE": (0.0, 384.0 / 512.0, 128.0 / 512.0, 1.0),
    "TREAD":     uv_rect(128, 384, 256, 512, pad=2.0),
    "RED":       uv_pt(288, 464),
    "RED_DARK":  uv_pt(352, 464),
    "RED_HI":    uv_pt(288, 496),
    "WHITE":     uv_pt(352, 496),
    "CARBON":    uv_pt(416, 405),
    "CARBON_LO": uv_pt(480, 405),
    "GUNMETAL":  uv_pt(416, 447),
    "CHROME":    uv_pt(480, 447),
    "TIRE":      uv_pt(416, 490),
    "TRIM":      uv_pt(480, 490),
}


# Planar UV mapping helpers (eliminates diagonal chevron distortion!)
def uv_front(x, y_px):
    return (_u_x(x, 0, 256, REF_HW_FRONT), y_px / 512.0)


def uv_rear(x, y_px):
    return (_u_x(x, 0, 256, REF_HW_REAR), y_px / 512.0)


def uv_hood(x, t):
    # t=0 front edge, t=1 cowl edge
    return (_u_x(x, 256, 384, REF_HW_TOP), _v_t(t, 2, 254))


def uv_trunk(x, t):
    # t=0 rear window base, t=1 ducktail lip
    return (_u_x(x, 384, 512, REF_HW_TOP), _v_t(t, 2, 254))


def uv_roof(x, t):
    # t=0 front header, t=1 rear header
    return (_u_x(x, 0, 128, REF_HW_TOP), _v_t(t, 258, 382))


def uv_windsh(x, t):
    # Viewing from -Z looking at windshield: (+X) is LEFT -> low u, (-X) is RIGHT -> high u
    return (_u_x(-x, 128, 256, REF_HW_WIN), _v_t(t, 258, 382))


def uv_rearwin(x, t):
    # Viewing from +Z looking at rear window: (-X) is LEFT -> low u, (+X) is RIGHT -> high u
    return (_u_x(x, 256, 384, REF_HW_WIN), _v_t(t, 258, 382))


def uv_sidewin(z, t):
    # Mapped strictly by world Z so BOTH sides keep front door & B-pillar aligned!
    u_frac = max(0.0, min(1.0, (z - REF_Z_SIDEWIN[0]) / (REF_Z_SIDEWIN[1] - REF_Z_SIDEWIN[0])))
    return ((386 + u_frac * 124) / 512.0, _v_t(t, 258, 382))


def uv_sidebody(z, y_bot, y_top, y):
    u_frac = max(0.0, min(1.0, (z - REF_Z_SIDEBODY[0]) / (REF_Z_SIDEBODY[1] - REF_Z_SIDEBODY[0])))
    t = max(0.0, min(1.0, (y_top - y) / max(1e-6, y_top - y_bot)))
    return ((258 + u_frac * 124) / 512.0, _v_t(t, 386, 446))


# ---------- Geometry builder with guaranteed outward CCW & indexed deduplication ----------
def vsub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def vadd(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def vscale(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def vlerp(a, b, t): return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def vnorm(a):
    l = math.sqrt(dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-8 else (0.0, 1.0, 0.0)


class MeshBuilder:
    def __init__(self, name):
        self.name = name
        self.verts = []
        self.vmap = {}
        self.indices = []

    def _add_v(self, p, n, uv):
        key = (
            round(p[0], 5), round(p[1], 5), round(p[2], 5),
            round(n[0], 4), round(n[1], 4), round(n[2], 4),
            round(uv[0], 5), round(uv[1], 5),
        )
        if key in self.vmap:
            return self.vmap[key]
        idx = len(self.verts)
        self.vmap[key] = idx
        self.verts.append((p, n, uv))
        return idx

    def tri(self, p0, p1, p2, uv0, uv1, uv2, desired_n=None, smooth_n=None):
        gn = cross(vsub(p1, p0), vsub(p2, p0))
        if math.sqrt(dot(gn, gn)) < 1e-9:
            return
        gn = vnorm(gn)
        if desired_n is not None and dot(gn, desired_n) < 0:
            p1, p2 = p2, p1
            uv1, uv2 = uv2, uv1
            gn = (-gn[0], -gn[1], -gn[2])
        if smooth_n is not None:
            n0, n1, n2 = smooth_n
        else:
            n0 = n1 = n2 = gn
        self.indices.extend([self._add_v(p0, n0, uv0), self._add_v(p1, n1, uv1), self._add_v(p2, n2, uv2)])

    def quad(self, p0, p1, p2, p3, uvs, desired_n=None):
        self.tri(p0, p3, p2, uvs[0], uvs[3], uvs[2], desired_n=desired_n)
        self.tri(p0, p2, p1, uvs[0], uvs[2], uvs[1], desired_n=desired_n)

    def box(self, x0, y0, z0, x1, y1, z1, uv_pt_default, face_uvs=None, skip=()):
        face_uvs = face_uvs or {}

        def fuv(k):
            v = face_uvs.get(k, uv_pt_default)
            if len(v) == 2:
                return (v, v, v, v)
            u0, v0, u1, v1 = v
            return ((u0, v0), (u1, v0), (u1, v1), (u0, v1))

        if "+y" not in skip:
            self.quad((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), fuv("+y"), (0, 1, 0))
        if "-y" not in skip:
            self.quad((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0), fuv("-y"), (0, -1, 0))
        if "-z" not in skip:
            self.quad((x1, y1, z0), (x0, y1, z0), (x0, y0, z0), (x1, y0, z0), fuv("-z"), (0, 0, -1))
        if "+z" not in skip:
            self.quad((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1), fuv("+z"), (0, 0, 1))
        if "+x" not in skip:
            self.quad((x1, y1, z1), (x1, y1, z0), (x1, y0, z0), (x1, y0, z1), fuv("+x"), (1, 0, 0))
        if "-x" not in skip:
            self.quad((x0, y1, z0), (x0, y1, z1), (x0, y0, z1), (x0, y0, z0), fuv("-x"), (-1, 0, 0))

    def prism(self, front_q, back_q, uv_default, face_uvs=None, skip=()):
        """Convex quad-section prism connecting front_q[4] to back_q[4].
        Corner order: [TL(-x,top), TR(+x,top), BR(+x,bot), BL(-x,bot)]."""
        f, b = front_q, back_q
        face_uvs = face_uvs or {}

        def u4(k):
            v = face_uvs.get(k, uv_default)
            return (v, v, v, v) if len(v) == 2 else v

        ctr = tuple(sum(p[k] for p in f + b) / 8.0 for k in range(3))

        def out_n(q):
            qc = tuple(sum(p[k] for p in q) / 4.0 for k in range(3))
            return vsub(qc, ctr)

        if "-z" not in skip:
            self.quad(f[1], f[0], f[3], f[2], u4("-z"), out_n(f))
        if "+z" not in skip:
            self.quad(b[0], b[1], b[2], b[3], u4("+z"), out_n(b))
        if "+y" not in skip:
            q = (f[0], f[1], b[1], b[0]); self.quad(*q, u4("+y"), out_n(q))
        if "-y" not in skip:
            q = (b[3], b[2], f[2], f[3]); self.quad(*q, u4("-y"), out_n(q))
        if "+x" not in skip:
            q = (b[1], f[1], f[2], b[2]); self.quad(*q, u4("+x"), out_n(q))
        if "-x" not in skip:
            q = (f[0], b[0], b[3], f[3]); self.quad(*q, u4("-x"), out_n(q))

    def cyl_pipe_z(self, cx, cy, z0, z1, r_out, r_in, segs=8, uv_outer=None, uv_inner=None):
        """Open-ended hollow octagonal exhaust tip running along +Z."""
        for i in range(segs):
            a0 = i * (2 * math.pi / segs) + math.pi / segs
            a1 = (i + 1) * (2 * math.pi / segs) + math.pi / segs
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            rn0 = (c0, s0, 0.0)
            rn1 = (c1, s1, 0.0)
            rmid = vnorm((c0 + c1, s0 + s1, 0.0))
            # Outer sleeve
            p0 = (cx + r_out * c0, cy + r_out * s0, z0)
            p1 = (cx + r_out * c0, cy + r_out * s0, z1)
            p2 = (cx + r_out * c1, cy + r_out * s1, z1)
            p3 = (cx + r_out * c1, cy + r_out * s1, z0)
            self.tri(p0, p3, p2, uv_outer, uv_outer, uv_outer, desired_n=rmid, smooth_n=(rn0, rn1, rn1))
            self.tri(p0, p2, p1, uv_outer, uv_outer, uv_outer, desired_n=rmid, smooth_n=(rn0, rn1, rn0))
            # Rolled front lip rim at z1
            i0 = (cx + r_in * c0, cy + r_in * s0, z1)
            i1 = (cx + r_in * c1, cy + r_in * s1, z1)
            self.quad(p1, i0, i1, p2, (uv_outer,) * 4, (0, 0, 1))
            # Inner dark bore
            b0 = (cx + r_in * c0, cy + r_in * s0, z0 + 0.008)
            b1 = (cx + r_in * c1, cy + r_in * s1, z0 + 0.008)
            self.quad(i0, b0, b1, i1, (uv_inner,) * 4, vscale(rmid, -1.0))
            # Closed dark end cap inside bore
            self.tri((cx, cy, z0 + 0.008), b0, b1, uv_inner, uv_inner, uv_inner, desired_n=(0, 0, 1))


def build_body_mesh():
    mb = MeshBuilder("PlayerCar_Body")

    # ------------------------------------------------------------
    # Core key stations (forward = -Z, rear = +Z, exact symmetric X)
    # ------------------------------------------------------------
    Y_SILL = 0.056
    Y_MID_F = 0.132
    Y_MID_R = 0.138
    Y_TOP_F = 0.194
    Y_COWL = 0.204
    Y_DECK = 0.208
    Y_LIP = 0.214  # sporty integrated ducktail kick!

    Z_NOSE_TOP = -0.518
    Z_NOSE_MID = -0.558
    Z_NOSE_BOT = -0.542
    Z_COWL = -0.228
    Z_DECK = 0.348
    Z_REAR_MID = 0.526
    Z_TAIL_TOP = 0.530
    Z_TAIL_MID = 0.556
    Z_TAIL_BOT = 0.538

    # Side contour helper for body outer width along Z (gentle coke-bottle flare over arches)
    def body_hw_top(z):
        if z <= Z_NOSE_TOP: return 0.214
        if z <= Z_COWL: return 0.214 + (z - Z_NOSE_TOP) / (Z_COWL - Z_NOSE_TOP) * 0.010
        if z <= Z_DECK: return 0.224 + (z - Z_COWL) / (Z_DECK - Z_COWL) * 0.004
        return 0.228 + (z - Z_DECK) / (Z_TAIL_TOP - Z_DECK) * (-0.012)

    def body_hw_mid(z):
        return body_hw_top(z) + 0.018

    def body_hw_bot(z):
        return body_hw_top(z) + 0.006

    def y_belt(z):
        if z <= Z_COWL:
            return Y_TOP_F + (z - Z_NOSE_TOP) / (Z_COWL - Z_NOSE_TOP) * (Y_COWL - Y_TOP_F)
        if z <= Z_DECK:
            return Y_COWL + (z - Z_COWL) / (Z_DECK - Z_COWL) * (Y_DECK - Y_COWL)
        if z <= Z_REAR_MID:
            return Y_DECK + (z - Z_DECK) / (Z_REAR_MID - Z_DECK) * (-0.005)
        return 0.203 + (z - Z_REAR_MID) / (Z_TAIL_TOP - Z_REAR_MID) * (Y_LIP - 0.203)

    def y_mid_line(z):
        t = (z - Z_NOSE_TOP) / (Z_TAIL_TOP - Z_NOSE_TOP)
        return Y_MID_F + t * (Y_MID_R - Y_MID_F)

    # ------------------------------------------------------------
    # 1. Top Decks (Hood, Under-cabin floor, Trunk + Ducktail Kick)
    # ------------------------------------------------------------
    # Hood with planar UV projection (ZERO chevron kink!)
    f_tl = (-body_hw_top(Z_NOSE_TOP), Y_TOP_F, Z_NOSE_TOP)
    f_tr = ( body_hw_top(Z_NOSE_TOP), Y_TOP_F, Z_NOSE_TOP)
    c_tl = (-body_hw_top(Z_COWL), Y_COWL, Z_COWL)
    c_tr = ( body_hw_top(Z_COWL), Y_COWL, Z_COWL)
    mb.quad(f_tl, f_tr, c_tr, c_tl,
            (uv_hood(f_tl[0], 0.0), uv_hood(f_tr[0], 0.0), uv_hood(c_tr[0], 1.0), uv_hood(c_tl[0], 1.0)),
            (0, 1, 0))

    # Front nose bevel & front fascia (exact meter-matched stripes!)
    f_ml = (-body_hw_mid(Z_NOSE_TOP) - 0.004, Y_MID_F, Z_NOSE_MID)
    f_mr = ( body_hw_mid(Z_NOSE_TOP) + 0.004, Y_MID_F, Z_NOSE_MID)
    f_bl = (-body_hw_bot(Z_NOSE_TOP) - 0.006, 0.058, Z_NOSE_BOT)
    f_br = ( body_hw_bot(Z_NOSE_TOP) + 0.006, 0.058, Z_NOSE_BOT)
    # Viewing from -Z looking at nose: (+X) is LEFT, (-X) is RIGHT
    mb.quad(f_tr, f_tl, f_ml, f_mr,
            (uv_front(-f_tr[0], 1), uv_front(-f_tl[0], 1), uv_front(-f_ml[0], 26), uv_front(-f_mr[0], 26)),
            (0, 0.65, -0.76))
    mb.quad(f_mr, f_ml, f_bl, f_br,
            (uv_front(-f_mr[0], 26), uv_front(-f_ml[0], 26), uv_front(-f_bl[0], 126), uv_front(-f_br[0], 126)),
            (0, 0, -1))
    # Lower front bumper chin return
    mb.quad(f_br, f_bl, (-0.172, 0.052, -0.450), (0.172, 0.052, -0.450), (UV["CARBON_LO"],) * 4, (0, -0.8, -0.6))

    # Under-cabin floor top (strictly below cabin glass, slight inset so zero Z-fight)
    d_tl = (-body_hw_top(Z_DECK), Y_DECK, Z_DECK)
    d_tr = ( body_hw_top(Z_DECK), Y_DECK, Z_DECK)
    mb.quad((-0.222, Y_COWL - 0.001, Z_COWL), (0.222, Y_COWL - 0.001, Z_COWL),
            (0.226, Y_DECK - 0.001, Z_DECK), (-0.226, Y_DECK - 0.001, Z_DECK),
            (UV["RED"],) * 4, (0, 1, 0))

    # Trunk main deck + upward ducktail lip (two seamless planar quads!)
    dm_tl = (-body_hw_top(Z_REAR_MID), 0.203, Z_REAR_MID)
    dm_tr = ( body_hw_top(Z_REAR_MID), 0.203, Z_REAR_MID)
    r_tl = (-body_hw_top(Z_TAIL_TOP), Y_LIP, Z_TAIL_TOP)
    r_tr = ( body_hw_top(Z_TAIL_TOP), Y_LIP, Z_TAIL_TOP)
    t_mid = (Z_REAR_MID - Z_DECK) / (Z_TAIL_TOP - Z_DECK)
    mb.quad(d_tl, d_tr, dm_tr, dm_tl,
            (uv_trunk(d_tl[0], 0.0), uv_trunk(d_tr[0], 0.0), uv_trunk(dm_tr[0], t_mid), uv_trunk(dm_tl[0], t_mid)),
            (0, 1, 0))
    mb.quad(dm_tl, dm_tr, r_tr, r_tl,
            (uv_trunk(dm_tl[0], t_mid), uv_trunk(dm_tr[0], t_mid), uv_trunk(r_tr[0], 1.0), uv_trunk(r_tl[0], 1.0)),
            (0, 0.94, -0.34))

    # Rear ducktail bevel & rear fascia (exact meter-matched stripes!)
    r_ml = (-body_hw_mid(Z_TAIL_TOP) - 0.002, Y_MID_R, Z_TAIL_MID)
    r_mr = ( body_hw_mid(Z_TAIL_TOP) + 0.002, Y_MID_R, Z_TAIL_MID)
    r_bl = (-body_hw_bot(Z_TAIL_TOP) - 0.004, 0.060, Z_TAIL_BOT)
    r_br = ( body_hw_bot(Z_TAIL_TOP) + 0.004, 0.060, Z_TAIL_BOT)
    mb.quad(r_tl, r_tr, r_mr, r_ml,
            (uv_rear(r_tl[0], 129), uv_rear(r_tr[0], 129), uv_rear(r_mr[0], 154), uv_rear(r_ml[0], 154)),
            (0, 0.45, 0.89))
    mb.quad(r_ml, r_mr, r_br, r_bl,
            (uv_rear(r_ml[0], 154), uv_rear(r_mr[0], 154), uv_rear(r_br[0], 254), uv_rear(r_bl[0], 254)),
            (0, 0, 1))
    # Rear bumper lower return under diffuser
    mb.quad(r_bl, r_br, (0.172, 0.052, 0.450), (-0.172, 0.052, 0.450), (UV["CARBON_LO"],) * 4, (0, -0.8, 0.6))

    # Narrow central flat carbon underbody tray (between wheel wells, ZERO protrusion into arches!)
    mb.box(-0.172, 0.048, -0.460, 0.172, 0.055, 0.460, UV["CARBON_LO"], skip=("+y",))
    # Lower outer sill underbody pan between arches ONLY (z in [-0.251, +0.251])
    for sgn in (-1.0, 1.0):
        x0, x1 = sorted((sgn * 0.172, sgn * body_hw_bot(0.0)))
        mb.quad((x0, 0.048, 0.251), (x1, 0.048, 0.251), (x1, 0.048, -0.251), (x0, 0.048, -0.251),
                (UV["CARBON_LO"],) * 4, (0, -1, 0))

    # ------------------------------------------------------------
    # 2. Sculpted Sides with REAL Recessed Wheel Wells & Widebody Arch Flares
    # ------------------------------------------------------------
    # Polygonal arch profile relative to wheel center (z_c, y_c=0.081), clearance ~18mm over R=0.081
    ARCH_PTS = [
        (-0.098, 0.056),  # p0 front sill
        (-0.086, 0.129),  # p1 front shoulder
        (-0.046, 0.169),  # p2 front top
        ( 0.046, 0.169),  # p3 rear top
        ( 0.086, 0.129),  # p4 rear shoulder
        ( 0.098, 0.056),  # p5 rear sill
    ]
    X_WELL_IN = 0.172

    for sgn in (-1.0, 1.0):
        def S(x, y, z):
            return (sgn * x, y, z)

        def side_quad(p0, p1, p2, p3, uvs, n_hint):
            mb.quad(p0, p1, p2, p3, uvs, (sgn * n_hint[0], n_hint[1], n_hint[2]))

        def side_tri(p0, p1, p2, uvs, n_hint):
            mb.tri(p0, p1, p2, uvs[0], uvs[1], uvs[2], (sgn * n_hint[0], n_hint[1], n_hint[2]))

        # Helper to build a vertical side strip between z_a and z_b (non-arch regions)
        # Front cheek: z from Z_NOSE_TOP (-0.518) -> front arch p0 (-0.447)
        zf0, zf1 = Z_NOSE_TOP, -0.349 - 0.098
        # Front nose side wedge closing bumper corner to zf0!
        side_tri(S(body_hw_top(Z_NOSE_TOP), Y_TOP_F, Z_NOSE_TOP),
                 S(body_hw_mid(Z_NOSE_TOP) + 0.004, Y_MID_F, Z_NOSE_MID),
                 S(body_hw_mid(zf0), y_mid_line(zf0), zf0),
                 (UV["RED"], UV["RED"], UV["RED"]), (1.0, 0.15, -0.25))
        side_tri(S(body_hw_mid(Z_NOSE_TOP) + 0.004, Y_MID_F, Z_NOSE_MID),
                 S(body_hw_bot(Z_NOSE_TOP) + 0.006, 0.058, Z_NOSE_BOT),
                 S(body_hw_mid(zf0), y_mid_line(zf0), zf0),
                 (UV["RED_DARK"], UV["RED_DARK"], UV["RED_DARK"]), (1.0, -0.1, -0.25))
        side_tri(S(body_hw_bot(Z_NOSE_TOP) + 0.006, 0.058, Z_NOSE_BOT),
                 S(body_hw_bot(zf0), Y_SILL, zf0),
                 S(body_hw_mid(zf0), y_mid_line(zf0), zf0),
                 (UV["RED_DARK"], UV["RED_DARK"], UV["RED_DARK"]), (1.0, -0.1, -0.2))

        # Solid front cheek between zf0 and zf1
        side_quad(S(body_hw_top(zf0), y_belt(zf0), zf0), S(body_hw_top(zf1), y_belt(zf1), zf1),
                  S(body_hw_mid(zf1), y_mid_line(zf1), zf1), S(body_hw_mid(zf0), y_mid_line(zf0), zf0),
                  (UV["RED"],) * 4, (1.0, 0.25, 0.0))
        side_quad(S(body_hw_mid(zf0), y_mid_line(zf0), zf0), S(body_hw_mid(zf1), y_mid_line(zf1), zf1),
                  S(body_hw_bot(zf1), Y_SILL, zf1), S(body_hw_bot(zf0), Y_SILL, zf0),
                  (UV["RED_DARK"],) * 4, (1.0, -0.1, 0.0))

        # Close inner bottom return behind front bumper cheek to inner wheel well edge
        mb.quad(S(body_hw_bot(zf0), Y_SILL, zf0), S(body_hw_bot(zf1), Y_SILL, zf1),
                S(X_WELL_IN, Y_SILL, zf1), S(X_WELL_IN, Y_SILL, zf0),
                (UV["CARBON_LO"],) * 4, (0, -1, 0))

        # Solid mid door section: zm0 (-0.251) -> zm1 (+0.251) with seamless UV_SIDEBODY!
        # Split cleanly at z=Z_COWL? Better: 3 columns (zm0..Z_COWL, Z_COWL..+0.251) isn't even needed
        # since y_belt is smooth; split at Z_COWL (-0.228) so deck edge matches cowl vertex watertightly!
        door_zs = [-0.349 + 0.098, Z_COWL, 0.349 - 0.098]
        for i in range(len(door_zs) - 1):
            za, zb = door_zs[i], door_zs[i + 1]
            yt_a, yt_b = y_belt(za), y_belt(zb)
            ym_a, ym_b = y_mid_line(za), y_mid_line(zb)
            # Upper shoulder
            side_quad(
                S(body_hw_top(za), yt_a, za), S(body_hw_top(zb), yt_b, zb),
                S(body_hw_mid(zb), ym_b, zb), S(body_hw_mid(za), ym_a, za),
                (uv_sidebody(za, Y_SILL, yt_a, yt_a), uv_sidebody(zb, Y_SILL, yt_b, yt_b),
                 uv_sidebody(zb, Y_SILL, yt_b, ym_b), uv_sidebody(za, Y_SILL, yt_a, ym_a)),
                (1.0, 0.25, 0.0)
            )
            # Lower door with crisp white/carbon rocker stripe running exact arch-to-arch!
            side_quad(
                S(body_hw_mid(za), ym_a, za), S(body_hw_mid(zb), ym_b, zb),
                S(body_hw_bot(zb), Y_SILL, zb), S(body_hw_bot(za), Y_SILL, za),
                (uv_sidebody(za, Y_SILL, yt_a, ym_a), uv_sidebody(zb, Y_SILL, yt_b, ym_b),
                 uv_sidebody(zb, Y_SILL, yt_b, Y_SILL), uv_sidebody(za, Y_SILL, yt_a, Y_SILL)),
                (1.0, -0.1, 0.0)
            )

        # Solid rear quarter cheek: zr0 (+0.447) -> zr1 (Z_REAR_MID=0.526) -> tail
        zr0, zr1 = 0.349 + 0.098, Z_REAR_MID
        side_quad(S(body_hw_top(zr0), y_belt(zr0), zr0), S(body_hw_top(zr1), y_belt(zr1), zr1),
                  S(body_hw_mid(zr1), y_mid_line(zr1), zr1), S(body_hw_mid(zr0), y_mid_line(zr0), zr0),
                  (UV["RED"],) * 4, (1.0, 0.25, 0.0))
        side_quad(S(body_hw_mid(zr0), y_mid_line(zr0), zr0), S(body_hw_mid(zr1), y_mid_line(zr1), zr1),
                  S(body_hw_bot(zr1), Y_SILL, zr1), S(body_hw_bot(zr0), Y_SILL, zr0),
                  (UV["RED_DARK"],) * 4, (1.0, -0.1, 0.0))
        # Rear ducktail side triangle closing zr1 -> Z_TAIL_TOP
        side_tri(S(body_hw_top(zr1), y_belt(zr1), zr1),
                 S(body_hw_top(Z_TAIL_TOP), Y_LIP, Z_TAIL_TOP),
                 S(body_hw_mid(zr1), y_mid_line(zr1), zr1),
                 (UV["RED_HI"], UV["RED_HI"], UV["RED"]), (1.0, 0.35, 0.1))
        # Rear bumper corner wrap
        side_tri(S(body_hw_top(Z_TAIL_TOP), Y_LIP, Z_TAIL_TOP),
                 S(body_hw_mid(Z_TAIL_TOP) + 0.002, Y_MID_R, Z_TAIL_MID),
                 S(body_hw_mid(zr1), y_mid_line(zr1), zr1),
                 (UV["RED"], UV["RED"], UV["RED"]), (1.0, 0.1, 0.25))
        side_tri(S(body_hw_mid(Z_TAIL_TOP) + 0.002, Y_MID_R, Z_TAIL_MID),
                 S(body_hw_bot(Z_TAIL_TOP) + 0.004, 0.060, Z_TAIL_BOT),
                 S(body_hw_mid(zr1), y_mid_line(zr1), zr1),
                 (UV["RED_DARK"], UV["RED_DARK"], UV["RED_DARK"]), (1.0, -0.1, 0.25))
        side_tri(S(body_hw_bot(Z_TAIL_TOP) + 0.004, 0.060, Z_TAIL_BOT),
                 S(body_hw_bot(zr1), Y_SILL, zr1),
                 S(body_hw_mid(zr1), y_mid_line(zr1), zr1),
                 (UV["RED_DARK"], UV["RED_DARK"], UV["RED_DARK"]), (1.0, -0.1, 0.2))
        mb.quad(S(body_hw_bot(zr0), Y_SILL, zr0), S(body_hw_bot(zr1), Y_SILL, zr1),
                S(X_WELL_IN, Y_SILL, zr1), S(X_WELL_IN, Y_SILL, zr0),
                (UV["CARBON_LO"],) * 4, (0, -1, 0))

        # --- Build each wheel arch cutout + recessed dark wheel well + watertight widebody flare ---
        def body_hw_at_y(z, y):
            ym = y_mid_line(z)
            yt = y_belt(z)
            if y <= ym:
                t = max(0.0, min(1.0, (y - Y_SILL) / max(1e-6, ym - Y_SILL)))
                return body_hw_bot(z) + t * (body_hw_mid(z) - body_hw_bot(z))
            t = max(0.0, min(1.0, (y - ym) / max(1e-6, yt - ym)))
            return body_hw_mid(z) + t * (body_hw_top(z) - body_hw_mid(z))

        for wz in (-0.349, 0.349):
            ap = [(wz + dz, y) for dz, y in ARCH_PTS]  # 6 arch points (p0..p5)
            # Subtle constant 20mm widebody lip around the arch opening (tucks 254mm tire cleanly!)
            FLARE_OUT = 0.020

            def flare_lip_x(z, y):
                return body_hw_at_y(z, y) + FLARE_OUT

            def flare_top_pt(z, y):
                yf = min(y_belt(z), y + 0.026)
                return (body_hw_at_y(z, yf), yf, z)

            # 1) Sculpted flare bevel + watertight upper shoulder + dark inner wheel-well wall
            for i in range(len(ap) - 1):
                za, ya = ap[i]
                zb, yb = ap[i + 1]
                xa_out = flare_lip_x(za, ya)
                xb_out = flare_lip_x(zb, yb)
                fa = flare_top_pt(za, ya)
                fb = flare_top_pt(zb, yb)

                # Outer bevel face of sculpted widebody fender flare
                side_quad((sgn * fa[0], fa[1], fa[2]),
                          (sgn * fb[0], fb[1], fb[2]),
                          S(xb_out, yb, zb), S(xa_out, ya, za),
                          (UV["RED_HI"], UV["RED_HI"], UV["RED"], UV["RED"]),
                          (0.85, 0.45, 0.0))

                # Connect flare shoulder up to exact main body beltline edge (split cleanly at y_mid_line!)
                ta = S(body_hw_top(za), y_belt(za), za)
                tb = S(body_hw_top(zb), y_belt(zb), zb)
                fa_s = (sgn * fa[0], fa[1], fa[2])
                fb_s = (sgn * fb[0], fb[1], fb[2])
                if i == 0:
                    # fa sits below y_mid_line, fb sits above y_mid_line -> share exact mid vertex with cheek!
                    ma = S(body_hw_mid(za), y_mid_line(za), za)
                    side_tri(ta, tb, fb_s, (UV["RED"], UV["RED"], UV["RED"]), (1.0, 0.25, 0.0))
                    side_tri(ta, fb_s, ma, (UV["RED"], UV["RED"], UV["RED"]), (1.0, 0.25, 0.0))
                    side_tri(ma, fb_s, fa_s, (UV["RED_DARK"], UV["RED"], UV["RED_DARK"]), (1.0, -0.05, 0.0))
                elif i == len(ap) - 2:
                    # fa sits above y_mid_line, fb sits below y_mid_line -> share exact mid vertex with door/cheek!
                    mb_v = S(body_hw_mid(zb), y_mid_line(zb), zb)
                    side_tri(ta, tb, mb_v, (UV["RED"], UV["RED"], UV["RED"]), (1.0, 0.25, 0.0))
                    side_tri(ta, mb_v, fa_s, (UV["RED"], UV["RED"], UV["RED"]), (1.0, 0.25, 0.0))
                    side_tri(fa_s, mb_v, fb_s, (UV["RED"], UV["RED_DARK"], UV["RED_DARK"]), (1.0, -0.05, 0.0))
                else:
                    if y_belt(za) - fa[1] > 0.001 or y_belt(zb) - fb[1] > 0.001:
                        side_quad(ta, tb, fb_s, fa_s, (UV["RED"],) * 4, (1.0, 0.25, 0.0))

                # Dark recessed arch inner ceiling / wall connecting flare lip to X_WELL_IN!
                mid_z = 0.5 * (za + zb)
                mid_y = 0.5 * (ya + yb)
                n_well = vnorm((0.0, 0.081 - mid_y, wz - mid_z))
                mb.quad(S(xa_out, ya, za), S(xb_out, yb, zb),
                        S(X_WELL_IN, yb, zb), S(X_WELL_IN, ya, za),
                        (UV["CARBON_LO"],) * 4, n_well)

            # 2) Close front and rear flare bottom end caps 100% flush against cheek/door edge!
            za, ya = ap[0]
            fa = flare_top_pt(za, ya)
            mb.tri(S(body_hw_bot(za), Y_SILL, za), S(flare_lip_x(za, ya), ya, za),
                   (sgn * fa[0], fa[1], fa[2]),
                   UV["RED_DARK"], UV["RED_DARK"], UV["RED_DARK"], (0.0, 0.0, -1.0))
            # Underside tiny return sealing flare lip bottom edge
            mb.quad(S(body_hw_bot(za), Y_SILL, za), S(flare_lip_x(za, ya), ya, za),
                    S(X_WELL_IN, ya, za), S(X_WELL_IN, Y_SILL, za),
                    (UV["CARBON_LO"],) * 4, (0.0, -1.0, 0.0))

            zb, yb = ap[5]
            fb = flare_top_pt(zb, yb)
            mb.tri(S(body_hw_bot(zb), Y_SILL, zb), (sgn * fb[0], fb[1], fb[2]),
                   S(flare_lip_x(zb, yb), yb, zb),
                   UV["RED_DARK"], UV["RED_DARK"], UV["RED_DARK"], (0.0, 0.0, 1.0))
            mb.quad(S(body_hw_bot(zb), Y_SILL, zb), S(X_WELL_IN, Y_SILL, zb),
                    S(X_WELL_IN, yb, zb), S(flare_lip_x(zb, yb), yb, zb),
                    (UV["CARBON_LO"],) * 4, (0.0, -1.0, 0.0))

            # 3) Dark wheel-well flat vertical back wall at X_WELL_IN facing tire (+X/-X)!
            wc = (sgn * X_WELL_IN, 0.081, wz)
            for i in range(len(ap) - 1):
                za, ya = ap[i]
                zb, yb = ap[i + 1]
                mb.tri(wc, S(X_WELL_IN, ya, za), S(X_WELL_IN, yb, zb),
                       UV["CARBON_LO"], UV["CARBON_LO"], UV["CARBON_LO"],
                       desired_n=(sgn, 0.0, 0.0))

        # Sleek contoured side skirt between front and rear arches (z in [-0.251, +0.251])
        x_in = sgn * (body_hw_bot(0.0) - 0.008)
        x_out = sgn * (body_hw_bot(0.0) + 0.020)
        mb.box(min(x_in, x_out), 0.050, -0.251, max(x_in, x_out), 0.072, 0.251, UV["CARBON"],
               face_uvs={"+y": UV["CARBON_LO"]}, skip=("-x" if sgn > 0 else "+x",))
        # Subtle aero side-skirt kick fin at rear door edge
        fx0, fx1 = sorted((sgn * (body_hw_bot(0.0) + 0.011), sgn * (body_hw_bot(0.0) + 0.022)))
        mb.box(fx0, 0.050, 0.198, fx1, 0.094, 0.251, UV["CARBON_LO"])

    # Small recessed fuel cap ONLY on driver's flat rear quarter cheek (-X side, behind rear arch!)
    mb.quad((-body_hw_top(0.472) - 0.004, 0.184, 0.464),
            (-body_hw_top(0.472) - 0.004, 0.184, 0.488),
            (-body_hw_top(0.472) - 0.008, 0.166, 0.488),
            (-body_hw_top(0.472) - 0.008, 0.166, 0.464),
            (UV["RED_DARK"],) * 4, (-1, 0.25, 0))

    # ------------------------------------------------------------
    # 3. Sculpted Fastback Cabin / Greenhouse with 3D A/C Pillars & Crowned Roof
    # ------------------------------------------------------------
    Z_RF_F = -0.024
    Z_RF_R = 0.208
    Y_RF_EDGE = 0.324
    Y_RF_CROWN = 0.332
    HW_RF_F = 0.146
    HW_RF_R = 0.144
    HW_CB_F = 0.202
    HW_CB_R = 0.202
    Y_CB_F = 0.203
    Y_CB_R = 0.207

    # Subtle crowned roof split left/right for sleek directional catchlight (ruler-straight stripes!)
    rf_fl = (-HW_RF_F, Y_RF_EDGE, Z_RF_F)
    rf_fc = (0.0, Y_RF_CROWN, Z_RF_F)
    rf_fr = (HW_RF_F, Y_RF_EDGE, Z_RF_F)
    rf_rl = (-HW_RF_R, Y_RF_EDGE, Z_RF_R)
    rf_rc = (0.0, Y_RF_CROWN, Z_RF_R)
    rf_rr = (HW_RF_R, Y_RF_EDGE, Z_RF_R)
    mb.quad(rf_fl, rf_fc, rf_rc, rf_rl,
            (uv_roof(rf_fl[0], 0), uv_roof(0, 0), uv_roof(0, 1), uv_roof(rf_rl[0], 1)), (-0.06, 1, 0))
    mb.quad(rf_fc, rf_fr, rf_rr, rf_rc,
            (uv_roof(0, 0), uv_roof(rf_fr[0], 0), uv_roof(rf_rr[0], 1), uv_roof(0, 1)), (0.06, 1, 0))

    # Front & rear header strips sealing crowned roof edge down to flat glass top edge (ZERO sky gap!)
    hdr_y = Y_RF_EDGE - 0.003
    mb.tri(rf_fc, rf_fl, (-HW_RF_F, hdr_y, Z_RF_F + 0.001),
           uv_roof(0, 0), uv_roof(rf_fl[0], 0), uv_roof(rf_fl[0], 0.02), (0, 0.25, -0.97))
    mb.tri(rf_fc, (-HW_RF_F, hdr_y, Z_RF_F + 0.001), (HW_RF_F, hdr_y, Z_RF_F + 0.001),
           uv_roof(0, 0), uv_roof(rf_fl[0], 0.02), uv_roof(rf_fr[0], 0.02), (0, 0.25, -0.97))
    mb.tri(rf_fc, (HW_RF_F, hdr_y, Z_RF_F + 0.001), rf_fr,
           uv_roof(0, 0), uv_roof(rf_fr[0], 0.02), uv_roof(rf_fr[0], 0), (0, 0.25, -0.97))

    mb.tri(rf_rc, (-HW_RF_R, hdr_y, Z_RF_R - 0.001), rf_rl,
           uv_roof(0, 1), uv_roof(rf_rl[0], 0.98), uv_roof(rf_rl[0], 1), (0, 0.25, 0.97))
    mb.tri(rf_rc, (HW_RF_R, hdr_y, Z_RF_R - 0.001), (-HW_RF_R, hdr_y, Z_RF_R - 0.001),
           uv_roof(0, 1), uv_roof(rf_rr[0], 0.98), uv_roof(rf_rl[0], 0.98), (0, 0.25, 0.97))
    mb.tri(rf_rc, rf_rr, (HW_RF_R, hdr_y, Z_RF_R - 0.001),
           uv_roof(0, 1), uv_roof(rf_rr[0], 1), uv_roof(rf_rr[0], 0.98), (0, 0.25, 0.97))

    # Glass corners (inset cleanly inside body-colored A/C pillars!)
    PW_A_TOP, PW_A_BOT = 0.020, 0.024   # A-pillar X width
    PW_C_TOP, PW_C_BOT = 0.026, 0.036   # Fastback C-pillar X width

    # Windshield glass (planar projection -> 0% chevron kink!)
    ws_tl = (-(HW_RF_F - PW_A_TOP), Y_RF_EDGE - 0.002, Z_RF_F + 0.001)
    ws_tr = ( (HW_RF_F - PW_A_TOP), Y_RF_EDGE - 0.002, Z_RF_F + 0.001)
    ws_bl = (-(HW_CB_F - PW_A_BOT), Y_CB_F, Z_COWL + 0.004)
    ws_br = ( (HW_CB_F - PW_A_BOT), Y_CB_F, Z_COWL + 0.004)
    mb.quad(ws_tr, ws_tl, ws_bl, ws_br,
            (uv_windsh(ws_tr[0], 0), uv_windsh(ws_tl[0], 0), uv_windsh(ws_bl[0], 1), uv_windsh(ws_br[0], 1)),
            (0, 0.85, -0.52))

    # Rear fastback glass (planar projection -> 0% chevron kink!)
    rw_tl = (-(HW_RF_R - PW_C_TOP), Y_RF_EDGE - 0.002, Z_RF_R - 0.001)
    rw_tr = ( (HW_RF_R - PW_C_TOP), Y_RF_EDGE - 0.002, Z_RF_R - 0.001)
    rw_bl = (-(HW_CB_R - PW_C_BOT), Y_CB_R, Z_DECK - 0.004)
    rw_br = ( (HW_CB_R - PW_C_BOT), Y_CB_R, Z_DECK - 0.004)
    mb.quad(rw_tl, rw_tr, rw_br, rw_bl,
            (uv_rearwin(rw_tl[0], 0), uv_rearwin(rw_tr[0], 0), uv_rearwin(rw_br[0], 1), uv_rearwin(rw_bl[0], 1)),
            (0, 0.78, 0.62))

    # Side windows (recessed slightly inside pillars, world-Z aligned on BOTH sides!)
    for sgn in (-1.0, 1.0):
        # Watertight slim painted roof drip rail sealing roof edge to top of side glass!
        mb.quad((sgn * HW_RF_F, Y_RF_EDGE, Z_RF_F), (sgn * HW_RF_R, Y_RF_EDGE, Z_RF_R),
                (sgn * (HW_RF_R - 0.004), Y_RF_EDGE - 0.005, Z_RF_R),
                (sgn * (HW_RF_F - 0.004), Y_RF_EDGE - 0.005, Z_RF_F),
                (UV["RED_DARK"],) * 4, (sgn, -0.2, 0))
        sw_ft = (sgn * (HW_RF_F - 0.004), Y_RF_EDGE - 0.004, Z_RF_F + 0.016)
        sw_rt = (sgn * (HW_RF_R - 0.004), Y_RF_EDGE - 0.004, Z_RF_R - 0.022)
        sw_fb = (sgn * (HW_CB_F - 0.004), Y_CB_F + 0.001, Z_COWL + 0.022)
        sw_rb = (sgn * (HW_CB_R - 0.004), Y_CB_R + 0.001, Z_DECK - 0.044)
        uv_ft, uv_rt = uv_sidewin(sw_ft[2], 0), uv_sidewin(sw_rt[2], 0)
        uv_fb, uv_rb = uv_sidewin(sw_fb[2], 1), uv_sidewin(sw_rb[2], 1)
        if sgn > 0:
            mb.quad(sw_rt, sw_ft, sw_fb, sw_rb, (uv_rt, uv_ft, uv_fb, uv_rb), (0.92, 0.38, 0))
        else:
            mb.quad(sw_ft, sw_rt, sw_rb, sw_fb, (uv_ft, uv_rt, uv_rb, uv_fb), (-0.92, 0.38, 0))

        # Sculpted 3D body-colored A-pillar framing windshield + side window!
        a_dz = 0.020
        if sgn < 0:
            top_a = [(-HW_RF_F, Y_RF_EDGE, Z_RF_F), (-(HW_RF_F - PW_A_TOP), Y_RF_EDGE, Z_RF_F),
                     (-(HW_RF_F - PW_A_TOP), Y_RF_EDGE - 0.004, Z_RF_F + a_dz), (-HW_RF_F, Y_RF_EDGE - 0.004, Z_RF_F + a_dz)]
            bot_a = [(-HW_CB_F, Y_CB_F, Z_COWL), (-(HW_CB_F - PW_A_BOT), Y_CB_F, Z_COWL),
                     (-(HW_CB_F - PW_A_BOT), Y_CB_F, Z_COWL + a_dz + 0.008), (-HW_CB_F, Y_CB_F, Z_COWL + a_dz + 0.008)]
        else:
            top_a = [(HW_RF_F - PW_A_TOP, Y_RF_EDGE, Z_RF_F), (HW_RF_F, Y_RF_EDGE, Z_RF_F),
                     (HW_RF_F, Y_RF_EDGE - 0.004, Z_RF_F + a_dz), (HW_RF_F - PW_A_TOP, Y_RF_EDGE - 0.004, Z_RF_F + a_dz)]
            bot_a = [(HW_CB_F - PW_A_BOT, Y_CB_F, Z_COWL), (HW_CB_F, Y_CB_F, Z_COWL),
                     (HW_CB_F, Y_CB_F, Z_COWL + a_dz + 0.008), (HW_CB_F - PW_A_BOT, Y_CB_F, Z_COWL + a_dz + 0.008)]
        mb.prism(bot_a, top_a, UV["RED"], face_uvs={"+y": UV["RED_HI"], "-x": UV["RED_DARK"] if sgn > 0 else UV["RED"],
                                                     "+x": UV["RED_DARK"] if sgn < 0 else UV["RED"]})

        # Sculpted 3D fastback C-pillar / sail panel framing rear window + rear quarter glass!
        c_dz = 0.026
        if sgn < 0:
            top_c = [(-HW_RF_R, Y_RF_EDGE, Z_RF_R - c_dz), (-(HW_RF_R - PW_C_TOP), Y_RF_EDGE, Z_RF_R - c_dz),
                     (-(HW_RF_R - PW_C_TOP), Y_RF_EDGE, Z_RF_R), (-HW_RF_R, Y_RF_EDGE, Z_RF_R)]
            bot_c = [(-HW_CB_R, Y_CB_R, Z_DECK - 0.048), (-(HW_CB_R - PW_C_BOT), Y_CB_R, Z_DECK - 0.048),
                     (-(HW_CB_R - PW_C_BOT), Y_CB_R, Z_DECK), (-HW_CB_R, Y_CB_R, Z_DECK)]
        else:
            top_c = [(HW_RF_R - PW_C_TOP, Y_RF_EDGE, Z_RF_R - c_dz), (HW_RF_R, Y_RF_EDGE, Z_RF_R - c_dz),
                     (HW_RF_R, Y_RF_EDGE, Z_RF_R), (HW_RF_R - PW_C_TOP, Y_RF_EDGE, Z_RF_R)]
            bot_c = [(HW_CB_R - PW_C_BOT, Y_CB_R, Z_DECK - 0.048), (HW_CB_R, Y_CB_R, Z_DECK - 0.048),
                     (HW_CB_R, Y_CB_R, Z_DECK), (HW_CB_R - PW_C_BOT, Y_CB_R, Z_DECK)]
        mb.prism(top_c, bot_c, UV["RED"], face_uvs={"+y": UV["RED_HI"], "+z": UV["RED"]})

    # Low-profile sleek shark-fin antenna (proportionate ~2cm height!)
    mb.prism(
        [(-0.0025, 0.344, 0.168), (0.0025, 0.344, 0.168), (0.006, 0.326, 0.132), (-0.006, 0.326, 0.132)],
        [(-0.002, 0.348, 0.194), (0.002, 0.348, 0.194), (0.006, 0.326, 0.200), (-0.006, 0.326, 0.200)],
        UV["CARBON"]
    )

    # ------------------------------------------------------------
    # 4. Sleek Tucked Front Splitter + Small Aero Corner Fins
    # ------------------------------------------------------------
    mb.prism(
        [(-0.228, 0.056, -0.578), (0.228, 0.056, -0.578), (0.228, 0.046, -0.574), (-0.228, 0.046, -0.574)],
        [(-0.236, 0.058, -0.514), (0.236, 0.058, -0.514), (0.234, 0.046, -0.514), (-0.234, 0.046, -0.514)],
        UV["CARBON"], face_uvs={"+y": UV["CARBON_LO"], "-y": UV["CARBON_LO"]}
    )
    # Compact swept side winglets hugging bumper corner (no big blocky plank!)
    for sgn in (-1.0, 1.0):
        x0, x1 = sorted((sgn * 0.228, sgn * 0.240))
        mb.prism(
            [(x0, 0.068, -0.566), (x1, 0.068, -0.566), (x1, 0.046, -0.568), (x0, 0.046, -0.568)],
            [(x0, 0.075, -0.522), (x1, 0.075, -0.522), (x1, 0.046, -0.518), (x0, 0.046, -0.518)],
            UV["CARBON"], face_uvs={"+y": UV["RED_HI"]}
        )

    # ------------------------------------------------------------
    # 5. Tucked Rear Diffuser + Vertical Aero Fins + Twin Round Chrome Exhausts
    # ------------------------------------------------------------
    mb.prism(
        [(-0.226, 0.068, 0.518), (0.226, 0.068, 0.518), (0.224, 0.046, 0.518), (-0.224, 0.046, 0.518)],
        [(-0.214, 0.064, 0.562), (0.214, 0.064, 0.562), (0.212, 0.046, 0.560), (-0.212, 0.046, 0.560)],
        UV["CARBON"], face_uvs={"+y": UV["CARBON_LO"], "-y": UV["CARBON_LO"]}
    )
    for fx in (-0.088, -0.029, 0.029, 0.088):
        mb.box(fx - 0.004, 0.046, 0.526, fx + 0.004, 0.066, 0.568, UV["CARBON_LO"])
    # Twin rolled octagonal chrome exhaust pipes (no blocky white bricks!)
    for ex in (-0.132, 0.132):
        mb.cyl_pipe_z(ex, 0.064, 0.528, 0.568, r_out=0.016, r_in=0.0118, segs=8,
                      uv_outer=UV["CHROME"], uv_inner=UV["CARBON_LO"])

    # ------------------------------------------------------------
    # 6. Sleek Aerodynamic Teardrop Side Mirrors
    # ------------------------------------------------------------
    for sgn in (-1.0, 1.0):
        # Swept angled stalk meeting door shoulder just behind A-pillar
        mb.prism(
            [(min(sgn * 0.200, sgn * 0.226), 0.214, -0.172), (max(sgn * 0.200, sgn * 0.226), 0.214, -0.172),
             (max(sgn * 0.194, sgn * 0.216), 0.202, -0.170), (min(sgn * 0.194, sgn * 0.216), 0.202, -0.170)],
            [(min(sgn * 0.202, sgn * 0.228), 0.216, -0.156), (max(sgn * 0.202, sgn * 0.228), 0.216, -0.156),
             (max(sgn * 0.196, sgn * 0.218), 0.204, -0.154), (min(sgn * 0.196, sgn * 0.218), 0.204, -0.154)],
            UV["CARBON"]
        )
        # Tapered sculpted mirror cap (narrower front, clean glass rear)
        mx0, mx1 = sorted((sgn * 0.218, sgn * 0.260))
        ix0, ix1 = sorted((sgn * 0.224, sgn * 0.256))
        mb.prism(
            [(ix0, 0.226, -0.186), (ix1, 0.226, -0.186), (ix1, 0.212, -0.184), (ix0, 0.212, -0.184)],
            [(mx0, 0.230, -0.150), (mx1, 0.230, -0.150), (mx1, 0.210, -0.150), (mx0, 0.210, -0.150)],
            UV["RED_HI"], face_uvs={"+z": UV["CHROME"], "-y": UV["CARBON"]}
        )

    # ------------------------------------------------------------
    # 7. Sleek GT Street-Track Wing (thinner blade, proportionate span & height)
    # ------------------------------------------------------------
    for sgn in (-1.0, 1.0):
        x0, x1 = sorted((sgn * 0.112, sgn * 0.126))
        mb.prism(
            [(x0, 0.270, 0.482), (x1, 0.270, 0.482), (x1, 0.201, 0.456), (x0, 0.201, 0.456)],
            [(x0, 0.274, 0.514), (x1, 0.274, 0.514), (x1, 0.204, 0.494), (x0, 0.204, 0.494)],
            UV["CARBON"]
        )
    # Thin pitched airfoil main plane spanning ±0.214 (tucked harmoniously to body width!)
    mb.prism(
        [(-0.214, 0.268, 0.460), (0.214, 0.268, 0.460), (0.214, 0.260, 0.462), (-0.214, 0.260, 0.462)],
        [(-0.214, 0.282, 0.542), (0.214, 0.282, 0.542), (0.214, 0.274, 0.544), (-0.214, 0.274, 0.544)],
        UV["CARBON"]
    )
    # Crisp thin red Gurney trailing-edge accent
    mb.prism(
        [(-0.212, 0.282, 0.528), (0.212, 0.282, 0.528), (0.212, 0.278, 0.529), (-0.212, 0.278, 0.529)],
        [(-0.212, 0.286, 0.544), (0.212, 0.286, 0.544), (0.212, 0.281, 0.545), (-0.212, 0.281, 0.545)],
        UV["RED_HI"]
    )
    # Sleek beveled angled endplates with red accent top cap
    for sgn in (-1.0, 1.0):
        x0, x1 = sorted((sgn * 0.212, sgn * 0.222))
        mb.prism(
            [(x0, 0.286, 0.448), (x1, 0.286, 0.448), (x1, 0.246, 0.456), (x0, 0.246, 0.456)],
            [(x0, 0.298, 0.550), (x1, 0.298, 0.550), (x1, 0.256, 0.556), (x0, 0.256, 0.556)],
            UV["CARBON"], face_uvs={"+y": UV["RED_HI"]}
        )

    return mb


# ---------- Build true circular 16-sided low-poly wheel (exact minY = -R = -0.081!) ----------
def build_wheel_mesh(name, outer_sign=+1.0, segments=16):
    mb = MeshBuilder(name)
    R = 0.081
    hw = 0.035      # 7.0cm tire width (clean tuck inside ±0.260 widebody flares!)
    r_sh = 0.075    # rounded shoulder bevel
    r_rim = 0.056   # recessed alloy rim lip

    x_out = outer_sign * hw
    x_sh_out = outer_sign * (hw - 0.005)
    x_rim_in = outer_sign * (hw - 0.009)
    x_in = -outer_sign * hw

    u0, v0, u1, v1 = UV["WHEELFACE"]
    uc, vc = (u0 + u1) * 0.5, (v0 + v1) * 0.5
    ur = (u1 - u0) * 0.48
    tu0, tv0, tu1, tv1 = UV["TREAD"]

    # Starting at a0=0 places exact vertices at (0, +R, 0) and (0, -R, 0) -> minY = 0.000000!
    for i in range(segments):
        a0 = i * (2.0 * math.pi / segments)
        a1 = (i + 1) * (2.0 * math.pi / segments)
        cy0, cz0 = math.cos(a0), math.sin(a0)
        cy1, cz1 = math.cos(a1), math.sin(a1)

        p0 = (x_in, R * cy0, R * cz0)
        p1 = (x_sh_out, R * cy0, R * cz0)
        p2 = (x_sh_out, R * cy1, R * cz1)
        p3 = (x_in, R * cy1, R * cz1)
        rn0 = (0.0, cy0, cz0)
        rn1 = (0.0, cy1, cz1)
        mid_n = vnorm((0.0, cy0 + cy1, cz0 + cz1))
        vt0 = tv0 + (tv1 - tv0) * (i / segments)
        vt1 = tv0 + (tv1 - tv0) * ((i + 1) / segments)
        uvs = ((tu0, vt0), (tu1, vt0), (tu1, vt1), (tu0, vt1))
        mb.tri(p0, p3, p2, uvs[0], uvs[3], uvs[2], desired_n=mid_n, smooth_n=(rn0, rn1, rn1))
        mb.tri(p0, p2, p1, uvs[0], uvs[2], uvs[1], desired_n=mid_n, smooth_n=(rn0, rn1, rn0))

        # Smooth chamfered outer shoulder using dedicated TIRE swatch
        s0 = (x_sh_out, R * cy0, R * cz0)
        s1 = (x_out, r_sh * cy0, r_sh * cz0)
        s2 = (x_out, r_sh * cy1, r_sh * cz1)
        s3 = (x_sh_out, R * cy1, R * cz1)
        sn_mid = vnorm((outer_sign * 0.72, (cy0 + cy1) * 0.5, (cz0 + cz1) * 0.5))
        mb.quad(s0, s1, s2, s3, (UV["TIRE"],) * 4, desired_n=sn_mid)

        def wuv(rad_frac, ca, sa):
            return (uc + outer_sign * sa * ur * rad_frac, vc - ca * ur * rad_frac)

        c_pt = (x_rim_in, 0.0, 0.0)
        q0 = (x_out, r_sh * cy0, r_sh * cz0)
        q1 = (x_out, r_sh * cy1, r_sh * cz1)
        r0 = (x_rim_in, r_rim * cy0, r_rim * cz0)
        r1 = (x_rim_in, r_rim * cy1, r_rim * cz1)
        mb.quad(q0, r0, r1, q1,
                (wuv(0.95, cy0, cz0), wuv(0.73, cy0, cz0), wuv(0.73, cy1, cz1), wuv(0.95, cy1, cz1)),
                desired_n=(outer_sign, 0.0, 0.0))
        mb.tri(c_pt, r0, r1, (uc, vc), wuv(0.73, cy0, cz0), wuv(0.73, cy1, cz1),
               desired_n=(outer_sign, 0.0, 0.0))

        # Sealed inner wheel cap
        mb.tri((x_in, 0.0, 0.0), (x_in, R * cy1, R * cz1), (x_in, R * cy0, R * cz0),
               UV["CARBON_LO"], UV["CARBON_LO"], UV["CARBON_LO"],
               desired_n=(-outer_sign, 0.0, 0.0))

    return mb


# ---------- Geometry validation checks ----------
def validate_mesh(mb, node_t=(0, 0, 0)):
    degen = 0
    bad_n = 0
    bad_uv = 0
    min_y = 1e9
    max_y = -1e9
    for p, n, uv in mb.verts:
        for val in p + n + uv:
            if not math.isfinite(val):
                raise ValueError(f"{mb.name}: non-finite vertex attribute!")
        nl = math.sqrt(dot(n, n))
        if nl < 0.99 or nl > 1.01:
            bad_n += 1
        if uv[0] < -1e-5 or uv[0] > 1.0 + 1e-5 or uv[1] < -1e-5 or uv[1] > 1.0 + 1e-5:
            bad_uv += 1
        wy = p[1] + node_t[1]
        min_y = min(min_y, wy)
        max_y = max(max_y, wy)
    for i in range(0, len(mb.indices), 3):
        p0 = mb.verts[mb.indices[i]][0]
        p1 = mb.verts[mb.indices[i + 1]][0]
        p2 = mb.verts[mb.indices[i + 2]][0]
        area2 = math.sqrt(dot(cross(vsub(p1, p0), vsub(p2, p0)), cross(vsub(p1, p0), vsub(p2, p0))))
        if area2 < 1e-8:
            degen += 1
    return degen, bad_n, bad_uv, min_y, max_y


# ---------- Export indexed glTF 2.0 ----------
class BinBuilder:
    def __init__(self):
        self.buf = bytearray()
        self.bvs = []
        self.accs = []

    def _pad4(self):
        rem = len(self.buf) % 4
        if rem:
            self.buf.extend(b"\x00" * (4 - rem))

    def add(self, data, ct, atype, target=None, minmax=False):
        self._pad4()
        fmt_c = {5126: "f", 5123: "H", 5125: "I"}[ct]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[atype]
        off = len(self.buf)
        if nc == 1:
            self.buf.extend(struct.pack(f"<{fmt_c * len(data)}", *data))
        else:
            fmt = f"<{fmt_c * nc}"
            for row in data:
                self.buf.extend(struct.pack(fmt, *row))
        blen = len(self.buf) - off
        bv = {"buffer": 0, "byteOffset": off, "byteLength": blen}
        if target:
            bv["target"] = target
        bvi = len(self.bvs)
        self.bvs.append(bv)
        acc = {"bufferView": bvi, "componentType": ct, "count": len(data), "type": atype}
        if minmax:
            if nc == 1:
                acc["min"] = [min(data)]
                acc["max"] = [max(data)]
            else:
                acc["min"] = [min(r[k] for r in data) for k in range(nc)]
                acc["max"] = [max(r[k] for r in data) for k in range(nc)]
        ai = len(self.accs)
        self.accs.append(acc)
        return ai

    def to_uri(self):
        return "data:application/octet-stream;base64," + base64.b64encode(bytes(self.buf)).decode("ascii")


def main():
    atlas_png = build_atlas()
    print(f"Built 512x512 packed atlas PNG: {len(atlas_png)} bytes -> {OUT_ATLAS_SCRATCH}")

    body = build_body_mesh()
    wheel_r = build_wheel_mesh("Wheel_Right_Mesh", outer_sign=+1.0, segments=16)
    wheel_l = build_wheel_mesh("Wheel_Left_Mesh", outer_sign=-1.0, segments=16)

    nodes = [
        {"name": "PlayerCar", "children": [1, 2, 3, 4, 5]},
        {"name": "PlayerCar_Body", "mesh": 0},
        {"name": "Wheel_FL", "mesh": 2, "translation": [-0.219, 0.081, -0.349]},
        {"name": "Wheel_FR", "mesh": 1, "translation": [ 0.219, 0.081, -0.349]},
        {"name": "Wheel_RL", "mesh": 2, "translation": [-0.219, 0.081,  0.349]},
        {"name": "Wheel_RR", "mesh": 1, "translation": [ 0.219, 0.081,  0.349]},
    ]

    # Run strict sanity checks
    scene_min_y = 1e9
    scene_max_y = -1e9
    mesh_list = [body, wheel_r, wheel_l]
    for nd in nodes[1:]:
        m = mesh_list[nd["mesh"]]
        t = nd.get("translation", (0, 0, 0))
        degen, bad_n, bad_uv, my, My = validate_mesh(m, t)
        scene_min_y = min(scene_min_y, my)
        scene_max_y = max(scene_max_y, My)
        print(f"  Check {nd['name']}: degen={degen}, badN={bad_n}, badUV={bad_uv}, y=[{my:.5f}, {My:.5f}]")

    # Overall X/Z bounds
    xs = [v[0][0] for v in body.verts]
    zs = [v[0][2] for v in body.verts]
    print(f"  Body X=[{min(xs):.4f}, {max(xs):.4f}], Z=[{min(zs):.4f}, {max(zs):.4f}], Scene Y=[{scene_min_y:.5f}, {scene_max_y:.5f}]")

    bb = BinBuilder()

    def pack_mesh(mb):
        pos = [v[0] for v in mb.verts]
        nrm = [v[1] for v in mb.verts]
        uv = [v[2] for v in mb.verts]
        pa = bb.add(pos, 5126, "VEC3", target=34962, minmax=True)
        na = bb.add(nrm, 5126, "VEC3", target=34962)
        ua = bb.add(uv, 5126, "VEC2", target=34962)
        ia = bb.add(mb.indices, 5123, "SCALAR", target=34963, minmax=True)
        return {
            "name": mb.name,
            "primitives": [
                {
                    "attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua},
                    "indices": ia,
                    "material": 0,
                }
            ],
        }

    meshes = [pack_mesh(body), pack_mesh(wheel_r), pack_mesh(wheel_l)]
    atlas_uri = "data:image/png;base64," + base64.b64encode(atlas_png).decode("ascii")
    gltf = {
        "asset": {"version": "2.0", "generator": "Antigravity Low-Poly Car Refiner v2"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [
            {
                "name": "PlayerCar_Atlas",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.18,
                    "roughnessFactor": 0.36,
                },
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"name": "PlayerCar_Atlas", "mimeType": "image/png", "uri": atlas_uri}],
        "accessors": bb.accs,
        "bufferViews": bb.bvs,
        "buffers": [{"byteLength": len(bb.buf), "uri": bb.to_uri()}],
    }

    with open(OUT_GLTF, "w") as f:
        json.dump(gltf, f, separators=(",", ":"))

    total_tris = len(body.indices) // 3 + 2 * (len(wheel_r.indices) // 3) + 2 * (len(wheel_l.indices) // 3)
    unique_mesh_verts = len(body.verts) + len(wheel_r.verts) + len(wheel_l.verts)
    inst_verts = len(body.verts) + 2 * len(wheel_r.verts) + 2 * len(wheel_l.verts)
    print(f"Body: {len(body.verts)} verts, {len(body.indices)//3} tris")
    print(f"Wheel mesh (R/L): {len(wheel_r.verts)} verts, {len(wheel_r.indices)//3} tris each (shared by 4 nodes)")
    print(f"TOTAL scene: {total_tris} tris | {unique_mesh_verts} stored verts ({inst_verts} instanced)")
    print(f"Saved {OUT_GLTF} ({os.path.getsize(OUT_GLTF)} bytes)")


if __name__ == "__main__":
    main()
