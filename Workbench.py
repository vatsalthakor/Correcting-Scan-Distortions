#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flag / skip correction workbench  -  SINGLE-FILE VERSION
========================================================
Table-based GUI around the flag / skip correction of STEM images
(N. Braidy et al., Ultramicroscopy 118 (2012) 67-76).

  * one table ROW = one experiment (own image, own parameters)
  * one table CELL (button) = one step of the workflow
        double-click          open the step in a full-screen window
        click + Delete        remove the work of that button (and what depends on it)
        white / green / orange / red = not started / done / incomplete / error
  * everything is saved automatically in a project folder and is there again
    the next time the program starts.

Run:   py flag_workbench.py        (needs: numpy matplotlib pillow tifffile ncempy)

This one file contains the five modules that used to be separate. Their code is
unchanged (only the "import fc_core / fc_project / wb_widgets / wb_steps" lines
were removed, because everything now lives in the same file):

    SECTION 1  numerics ................ was fc_core.py
    SECTION 2  data model + saving ..... was fc_project.py
    SECTION 3  reusable GUI widgets .... was wb_widgets.py
    SECTION 4  the eight step windows .. was wb_steps.py
    SECTION 5  main window (the table) . was flag_workbench.py
"""

import copy
import gc
import json
import math
import os
import shutil
import sys
import time
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:                                    # pragma: no cover
    pass
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import RectangleSelector


# --------------------------------------------------------------------------
# The code below was written as five modules that referred to each other as
# "core.xxx" (fc_core) and "fp.xxx" (fc_project). So that not a single one of
# those lines has to change, both names simply point at this file's own
# top-level names.
# --------------------------------------------------------------------------
class _ThisFile(object):
    def __getattr__(self, name):
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(name)


core = fp = _ThisFile()


##############################################################################
# SECTION 1 - NUMERICS   (was fc_core.py)
##############################################################################
#
# fc_core.py  -  numerical core of the flag / skip correction workbench
# =====================================================================
# Python port of the Digital Micrograph script "Correct flagging"
# (N. Braidy et al., Ultramicroscopy 118 (2012) 67-76).
#
# NO GUI CODE HERE.
#
#   * Everything between the markers "ORIGINAL NUMERICS" is copied verbatim from
#     flag_correction_guided.py (hanning_fft_array, relative_position, unshifted,
#     sample_profile, extract_patch, the whole 5b assistant, ...).
#   * The functions after "STEP WRAPPERS" are the bodies of the original button
#     callbacks (MeasureSpot, GeneratePhaseMap, SubtractPlane, CorrectPhase,
#     CorrectFlagY, Correct_From_Phase, Stats, CorrectSkips) with the Tk widgets
#     and global variables removed. The arithmetic is the same line by line.
#     The only additions are a few guards that raise DMError instead of silently
#     producing NaN / empty arrays (they are marked "GUARD").
#
##############################################################################

# --------------------------------------------------------------------------
# Switches for two apparent bugs in the original DM script (unchanged).
# --------------------------------------------------------------------------
FIX_PLANE_C_BUG = False
USE_PHASE_SPECIFIC_G = True
# NEW, default False = original behaviour. The skip vector is measured in the
# FFT's y-UP convention (dist_y = Size_Y/2 - row) but is added to the row index
# (y-DOWN) in correct_skips. In a synthetic test with known skips the recovered
# vector had the opposite sign to the one used to create the test image. Set to
# True to flip it if you confirm the same on your data.
FLIP_SKIP_SIGN = False

TWO_PI = 2.0 * math.pi


class Cancelled(Exception):
    """Equivalent of DM exit(0) after the user cancels a prompt."""


class DMError(Exception):
    """Equivalent of DM throw(...)."""


def dm_round(x):
    """DM round(): nearest integer, halves away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


def fmt(v):
    return "{:.6g}".format(float(v))


def is_pow2(n):
    n = int(n)
    return n >= 1 and (n & (n - 1)) == 0


# ==========================================================================
# ORIGINAL NUMERICS (verbatim)                                         START
# ==========================================================================
def hanning_fft_array(img, selection):
    """
    Core of FUNCTION Hanning_FFT.
    Subtract image average, multiply selection (or whole image) by a 2-D
    Hanning window and return the origin-centred complex FFT.
    """
    size_y, size_x = img.shape
    top, left, bottom, right = 0, 0, size_y, size_x
    if selection is not None:
        t, l, b, r = selection
        if (b - t > 0) and (r - l > 0):
            top, left, bottom, right = t, l, b, r

    for n in (bottom - top, right - left):          # power-of-two test
        test = float(n)
        while test / 2 >= 1:
            test = test / 2
        if test != 1:
            raise DMError("Only for images (selections) of the power of two!")

    h, w = bottom - top, right - left
    hann_x = 1 - np.cos(2 * np.pi * np.arange(w) / w)
    hann_y = 1 - np.cos(2 * np.pi * np.arange(h) / h)
    hann = hann_y[:, None] * hann_x[None, :]

    avg = img - img.mean()
    hann_out = avg[top:bottom, left:right] * hann
    return np.fft.fftshift(np.fft.fft2(hann_out, norm="ortho"))


def relative_position(line_profile, max_int):
    """
    FUNCTION Relative_Position  (Bill Bertram, ANSTO)
    Weighted least-squares gaussian fit; returns position of the maximum
    relative to the first sample of the profile.
    """
    p = np.asarray(line_profile, dtype=np.float64).ravel() / max_int
    weighting = 10
    i = np.arange(p.size, dtype=np.float64)
    with np.errstate(all="ignore"):
        w = p ** weighting
        lg = np.log(p)
        c1 = np.sum(w * i ** 4)
        c2 = np.sum(w * i ** 3)
        c3 = np.sum(w * i ** 2)
        c4 = np.sum(w * i)
        c5 = np.sum(w)
        yx2 = np.sum(w * lg * i ** 2)
        yx1 = np.sum(w * lg * i)
        yx0 = np.sum(w * lg)

        delta = (-c3 ** 3 + 2 * c2 * c3 * c4 - c1 * c4 ** 2
                 - c2 ** 2 * c5 + c1 * c3 * c5)
        a = (((-c3 ** 2 + c2 * c4) * yx0) + ((c3 * c4 - c2 * c5) * yx1)
             + ((-c4 ** 2 + c3 * c5) * yx2)) / delta
        b = (((c2 * c3 - c1 * c4) * yx0) + ((-c3 ** 2 + c1 * c5) * yx1)
             + ((c3 * c4 - c2 * c5) * yx2)) / delta
        sigma = np.sqrt(-1 / (2 * a))
        m = b * sigma * sigma
    return float(m)


def unshifted(source, delta):
    """FUNCTION Unshifted - Fourier-shift theorem applied row by row."""
    size_y, size_x = source.shape
    spec = np.fft.fftshift(np.fft.fft(source, axis=1), axes=1)
    icol = np.arange(size_x, dtype=np.float64)
    phase = np.exp(2 * np.pi * delta[:, None] * (icol[None, :] - size_x / 2)
                   * 1j / size_x)
    return np.fft.ifft(np.fft.ifftshift(spec * phase, axes=1), axis=1).real


def _bilinear(img, xs, ys):
    h, w = img.shape
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = xs - x0, ys - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def sample_profile(img, x1, y1, x2, y2, width):
    """Line profile averaged over `width` pixels (DM coordinates = pixel edges)."""
    length = math.hypot(x2 - x1, y2 - y1)
    n = max(int(round(length)) + 1, 2)
    t = np.linspace(0, 1, n)
    xs = x1 + (x2 - x1) * t
    ys = y1 + (y2 - y1) * t
    if length == 0:
        px, py = 0.0, 1.0
    else:
        px, py = -(y2 - y1) / length, (x2 - x1) / length
    offs = np.arange(max(1, int(width))) - (max(1, int(width)) - 1) / 2.0
    acc = np.zeros(n)
    for o in offs:
        acc += _bilinear(img, xs + o * px - 0.5, ys + o * py - 0.5)
    return acc / len(offs)


def extract_patch(img, row, col, diameter):
    """(diameter x diameter) float patch centred on (row, col); outside = NaN."""
    h, w = img.shape
    r = diameter // 2
    patch = np.full((diameter, diameter), np.nan)
    r0, r1 = max(row - r, 0), min(row + r + 1, h)
    c0, c1 = max(col - r, 0), min(col + r + 1, w)
    patch[r0 - (row - r): r1 - (row - r),
          c0 - (col - r): c1 - (col - r)] = img[r0:r1, c0:c1]
    return patch


# --------------------------------------------------------------------------
# Step 5b assistant: automatic inspection of a phase map for 2*Pi jumps
# --------------------------------------------------------------------------
INSP_MIN_R = 0.70             # row has a "clear" phase if its columns agree (resultant length >= this)
INSP_MIN_ROWS = 8             # minimum number of clear rows needed to judge a map
INSP_JUMP = math.pi           # split row / row-to-row difference above this = 2*Pi problem
INSP_TOL_FRAC = 0.02          # fraction of rows whose unfixable problems are tolerated
INSP_MAX_CAND = 500           # maximum number of thresholds that are simulated


def phase_threshold_op(a, threshold):
    """Element-wise operation of button 5b (CorrectPhase). The mean subtraction
    that follows it there adds a constant only and cannot change any jump."""
    if threshold < 0:
        return np.where(a < threshold, TWO_PI + a, a)
    return np.where(a > threshold, a - TWO_PI, a)


def _strip_masks(strip, rel):
    """Boolean masks: rows split by a 2*Pi jump, neighbour pairs that jump."""
    mean = strip.mean(axis=1)
    spread = strip.max(axis=1) - strip.min(axis=1)
    split = rel & (spread > INSP_JUMP)
    jump = rel[:-1] & rel[1:] & (np.abs(np.diff(mean)) > INSP_JUMP)
    return split, jump


def _strip_problems(strip, rel):
    """(number of split rows, number of jumping pairs, number of judged pairs)."""
    split, jump = _strip_masks(strip, rel)
    n_pair = int(np.count_nonzero(rel[:-1] & rel[1:]))
    return int(np.count_nonzero(split)), int(np.count_nonzero(jump)), n_pair


def _problem_rows(strip, rel, top):
    """Image row numbers that are split or belong to a jumping pair."""
    split, jump = _strip_masks(strip, rel)
    flag = split.copy()
    flag[:-1] |= jump
    flag[1:] |= jump
    return [int(top + k) for k in np.flatnonzero(flag)]


def fmt_rows(rows, max_groups=8):
    """[133, 134, 135, 200] -> '133-135, 200'  (for messages)."""
    groups, start, prev = [], None, None
    for r in rows:
        if start is None:
            start = prev = r
        elif r == prev + 1:
            prev = r
        else:
            groups.append((start, prev))
            start = prev = r
    if start is not None:
        groups.append((start, prev))
    txt = ", ".join(str(a) if a == b else "%d-%d" % (a, b)
                    for a, b in groups[:max_groups])
    return txt + (", ..." if len(groups) > max_groups else "")


def inspect_phase_map(data, top, bot, c0, c1):
    """
    Judge rows top:bot, columns c0:c1 of a phase map.

    status  "ok"  : no 5b needed (reason "clean" or "isolated")
            "fix" : 5b needed; 'threshold' is the exact value to type
            "bad" : cannot judge ("few_rows") or 5b cannot fix it ("unfixable")
    """
    strip = np.asarray(data, dtype=np.float64)[top:bot, c0:c1]
    n_rows = strip.shape[0]
    res = dict(status="bad", reason="", n_rows=n_rows, n_rel=0, n_split=0,
               n_jump=0, n_pair=0, cur_bad=0, best_bad=0, tol=0, span=None,
               arc=None, threshold=None, t_lo=None, t_hi=None,
               rows_now=[], rows_after=[])

    # rows with a clear phase: all columns of the row agree (circular statistics,
    # so a row that straddles the +-pi seam is still recognised as one value)
    z = np.exp(1j * strip).mean(axis=1)
    rel = np.abs(z) >= INSP_MIN_R
    n_rel = int(np.count_nonzero(rel))
    res["n_rel"] = n_rel
    if n_rel < INSP_MIN_ROWS:
        res["reason"] = "few_rows"
        return res
    res["tol"] = tol = max(2, int(math.ceil(INSP_TOL_FRAC * n_rel)))

    th = np.sort(np.angle(z[rel]))
    gaps = np.diff(np.concatenate([th, [th[0] + TWO_PI]]))
    res["arc"] = float(TWO_PI - gaps.max())            # arc of the circle used by the rows
    row_mean = strip.mean(axis=1)[rel]
    res["span"] = float(row_mean.max() - row_mean.min())

    n_split, n_jump, n_pair = _strip_problems(strip, rel)
    cur_bad = n_split + n_jump
    res.update(n_split=n_split, n_jump=n_jump, n_pair=n_pair, cur_bad=cur_bad)
    res["rows_now"] = res["rows_after"] = _problem_rows(strip, rel, top)
    if cur_bad == 0:
        res.update(status="ok", reason="clean", best_bad=0)
        return res

    # simulate 5b for every threshold that changes something
    lo, hi = float(strip.min()), float(strip.max())
    step = max(0.02, round((hi - lo) / INSP_MAX_CAND, 2))
    ts = np.round(np.arange(math.floor(lo * 100) / 100, hi + 0.005, step), 2)
    score = np.empty(ts.size, dtype=int)
    for i, t in enumerate(ts):
        s, j, _ = _strip_problems(phase_threshold_op(strip, float(t)), rel)
        score[i] = s + j
    best = int(score.min())
    res["best_bad"] = best

    if best >= cur_bad:                                 # moving the cut does not help
        if cur_bad <= tol:
            res.update(status="ok", reason="isolated")
        else:
            res.update(status="bad", reason="unfixable")
        return res

    idx = np.flatnonzero(score == best)                 # widest range of equally good thresholds
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    run = max(runs, key=len)
    t_best = float(ts[run[len(run) // 2]]) + 0.0        # centre of that range (+0.0: no "-0.0")
    res.update(status="fix", reason="fix", threshold=t_best,
               t_lo=float(ts[run[0]]), t_hi=float(ts[run[-1]]))
    res["rows_after"] = _problem_rows(phase_threshold_op(strip, t_best), rel, top)
    return res
# ==========================================================================
# ORIGINAL NUMERICS (verbatim)                                           END
# ==========================================================================


# ==========================================================================
# Image input (copied from FlagCorrectionApp._load_array / make_synthetic)
# ==========================================================================
def load_array(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext in (".tif", ".tiff"):
        try:
            import tifffile
            arr = tifffile.imread(path)
        except ImportError:
            from PIL import Image
            arr = np.array(Image.open(path))
    elif ext in (".dm3", ".dm4"):
        try:
            import ncempy.io.dm as dm
        except ImportError:
            dm = None
        if dm is not None:
            with dm.fileDM(path) as f:
                arr = f.getDataset(0)["data"]
        else:
            try:
                import hyperspy.api as hs
            except ImportError:
                raise DMError("Reading .dm3 / .dm4 files needs the 'ncempy' package "
                              "(pip install ncempy). It is included in the exe built "
                              "with build_exe.bat.")
            arr = hs.load(path).data
    else:
        from PIL import Image
        arr = np.array(Image.open(path).convert("F"))
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    if arr.ndim != 2:
        raise ValueError("Need a 2-D image, got shape %s" % (arr.shape,))
    return arr


def synthetic_image(n=512, period=16.0):
    """Test image: 2-D lattice with a smooth row-wise flag (shift)."""
    y = np.arange(n)
    flags = 2.5 * np.sin(2 * np.pi * y / 200.0) + 1.5 * np.sin(2 * np.pi * y / 53.0)
    x = np.arange(n)[None, :] - flags[:, None]
    img = (np.cos(2 * np.pi * x / period) +
           0.8 * np.cos(2 * np.pi * y[:, None] / period) + 2.0)
    img += np.random.default_rng(0).normal(0, 0.05, img.shape)
    return img


def check_source(data):
    """Same test as GetSourceImage."""
    sy, sx = data.shape
    if sx != sy or sx % 2 == 1:
        raise DMError("Image must be square with even number of pixels in both dimensions"
                      " (this image is %d x %d)." % (sx, sy))


# ==========================================================================
# STEP WRAPPERS  (bodies of the original button callbacks, GUI removed)
# ==========================================================================
def default_fft_roi(sy, sx):
    """Starting ROI that HanningFT() placed on the FFT (set_selection(...) -> int())."""
    return (int(11 * sy / 20), int(11 * sx / 20), int(13 * sy / 20), int(13 * sx / 20))


def default_phase_roi(sy, sx):
    """Starting ROI that GeneratePhaseMap() placed on each phase map."""
    return (int(sy / 3), int(sx / 3), int(2 * sy / 3), int(2 * sx / 3))


# ---- step 3: MeasureSpot -------------------------------------------------
def measure_spot(F, sel, size_x, size_y):
    """
    Body of MeasureSpot. F = complex Hanning FT, sel = (top, left, bottom, right)
    ROI on the FFT or None.  Returns a dict with radius / angle / periodicity and
    the spot vector (alpha, beta) = (distance*cos(angle), distance*sin(angle)) in
    FFT pixels (y positive upwards, as in the original).
    """
    fy, fx = F.shape
    top, lef, bot, rig = sel if sel is not None else (0, 0, fy, fx)
    mod = np.abs(F)
    sub = mod[top:bot, lef:rig]
    max_y, max_x = np.unravel_index(int(np.argmax(sub)), sub.shape)
    max_int = float(sub[max_y, max_x])

    r0, c0 = top + max_y, lef + max_x
    if c0 - 2 < 0 or c0 + 3 > fx or r0 - 2 < 0 or r0 + 3 > fy:
        raise DMError("Spot too close to the edge of the FFT for a 5-point profile")

    profile_x = mod[r0, c0 - 2:c0 + 3]
    delta_x = relative_position(profile_x, max_int)
    profile_y = mod[r0 - 2:r0 + 3, c0]
    delta_y = relative_position(profile_y, max_int)
    if not (math.isfinite(delta_x) and math.isfinite(delta_y)):          # GUARD
        raise DMError("The Gaussian fit around the brightest pixel failed (flat or empty "
                      "ROI). Draw the box around ONE clear spot.")

    dist_x = lef - size_x / 2 + max_x - 2 + delta_x
    dist_y = size_y / 2 - (top + max_y - 2 + delta_y)

    radius = math.sqrt(dist_x ** 2 + dist_y ** 2)
    angle = math.atan2(dist_y, dist_x)
    if radius == 0:                                                       # GUARD
        raise DMError("The spot is exactly at the FFT centre: pick an off-centre spot.")
    periodicity = size_x / radius
    return dict(radius=radius, angle=angle, periodicity=periodicity,
                alpha=radius * math.cos(angle), beta=radius * math.sin(angle),
                dist_x=dist_x, dist_y=dist_y, roi=(top, lef, bot, rig),
                roi_given=sel is not None)


def spot_log(phase_no, radius, angle, periodicity):
    """The log lines MeasureSpot wrote for one phase."""
    return ("\n*********************************\n"
            "Period no %d"
            "   Distance from center %d= %s Pix   (%s Pix periodicity)\n"
            "Angle %d = %s Rad   (%s Deg)"
            "\n*********************************\n"
            % (phase_no, phase_no, fmt(radius), fmt(periodicity),
               phase_no, fmt(angle), fmt(angle / math.pi * 180)))


# ---- step 4: GeneratePhaseMap -------------------------------------------------
def generate_phase_map(F, radius, angle, box, sx, sy):
    """
    Body of GeneratePhaseMap for ONE phase (USE_PHASE_SPECIFIC_G = True: radius /
    angle are those of the spot that belongs to this phase).
    Returns (isolated streak image [complex], phase map [float, -pi..pi]).
    """
    if F.shape != (sy, sx):
        raise DMError("FFT size does not match the source image size.")
    if box < 1:                                                           # GUARD
        raise DMError("Half-size of box width h must be at least 1.")
    cropped = np.zeros_like(F)

    px = dm_round(radius * math.cos(angle))
    py = dm_round(radius * math.sin(angle))
    l_cro = dm_round(sx / 2 - box)
    r_cro = dm_round(sx / 2 + box)
    l_src = dm_round(sx / 2 + px - box)
    r_src = dm_round(sx / 2 + px + box)
    if l_cro < 0 or r_cro > sx or l_src < 0 or r_src > sx:
        raise DMError("Box falls outside the FFT; reduce the box width.")

    if py >= 0:
        cropped[py:sy, l_cro:r_cro] += F[0:sy - py, l_src:r_src]
        if py != 0:
            cropped[0:py, l_cro:r_cro] += F[sy - py:sy, l_src:r_src]
    else:
        cropped[0:sy + py, l_cro:r_cro] += F[-py:sy, l_src:r_src]
        cropped[sy + py:sy, l_cro:r_cro] += F[0:-py, l_src:r_src]

    phase = np.angle(np.fft.ifft2(np.fft.ifftshift(cropped)))
    return cropped, phase


# ---- step 5a / 5b: SubtractPlane, CorrectPhase ----------------------------
def subtract_plane(data, sel):
    """Body of SubtractPlane. Returns a NEW array (the original modified in place)."""
    top, lef, bot, rig = sel
    size_x, size_y = rig - lef, bot - top
    if size_x < 2 or size_y < 2:                                          # GUARD
        raise DMError("The ROI is too small for a plane fit.")
    d = np.array(data, dtype=np.float64, copy=True)
    region = d[top:bot, lef:rig]

    mx = (1 + size_x) / 2
    my = (1 + size_y) / 2
    mz = region.mean()
    ssx = size_x * size_y / 12 * (size_x ** 2 - 1)
    ssy = size_x * size_y / 12 * (size_y ** 2 - 1)

    icol_r = np.arange(size_x)[None, :]
    irow_r = np.arange(size_y)[:, None]
    scp_xz = np.sum((icol_r - mx) * (region - mz))
    scp_yz = np.sum((irow_r - my) * (region - mz))

    a_plane = ssy * scp_xz / (ssx * ssy)
    b_plane = ssx * scp_yz / (ssx * ssy)
    if FIX_PLANE_C_BUG:
        c_plane = mz - a_plane * mx - b_plane * my + b_plane + a_plane
    else:
        c_plane = 0.0
        c_plane = mz - b_plane * mx - c_plane * my + b_plane + a_plane   # as in original

    sy, sx = d.shape
    icol = np.arange(sx)[None, :]
    irow = np.arange(sy)[:, None]
    d -= a_plane * icol + b_plane * irow + c_plane
    d[:] = np.where(d < 0, TWO_PI + d, d)
    d[:] = np.where(d < 0, TWO_PI + d, d)
    d -= d.mean()
    return d


def correct_phase(data, threshold):
    """Body of CorrectPhase (button 5b-3). Returns a NEW array."""
    d = np.array(data, dtype=np.float64, copy=True)
    if threshold < 0:
        d[:] = np.where(d < threshold, TWO_PI + d, d)
    else:
        d[:] = np.where(d > threshold, d - TWO_PI, d)
    d -= d.mean()
    return d


# ---- step 6 / 7: CorrectFlagY, Correct_From_Phase, Stats ------------------
def flag_skip_plates(pm1, pm2, g1, g2, sx, sy):
    """
    Body of CorrectFlagY (2-phase method).  g1 / g2 = (radius, angle) of spot 1 / 2.
    Returns (flags plate, skips plate).
    """
    radius1, angle1 = g1
    radius2, angle2 = g2
    g1x = radius1 * math.cos(angle1) / sx
    g1y = radius1 * math.sin(angle1) / sy
    g2x = radius2 * math.cos(angle2) / sx
    g2y = radius2 * math.sin(angle2) / sy
    det = 2 * math.pi * (g1x * g2y - g1y * g2x)
    if det == 0:
        raise DMError("Determinant is zero: measure two different (non-collinear) spots "
                      "as Phase 1 and Phase 2.")
    flags = 1 / det * (-pm1 * g2y + pm2 * g1y)
    skips = 1 / det * (-pm1 * g2x + pm2 * g1x)
    return flags, skips


def stats_text(in_image, in_top, in_bot, in_f_s):
    """Body of Stats(): returns the text that was written to the log."""
    img_size = in_bot - in_top
    stat = np.asarray(in_image[in_top:in_bot, 0], dtype=np.float32)
    if stat.size == 0:
        raise DMError("Empty region for statistics")
    min_pos, max_pos = int(np.argmin(stat)), int(np.argmax(stat))
    min_value, max_value = float(stat[min_pos]), float(stat[max_pos])
    mean_value = float(stat.mean(dtype=np.float64))
    mean_abs = float(np.abs(stat).mean(dtype=np.float64))
    std_dev = float(np.sqrt(stat.astype(np.float64).var()))
    rms = float(np.sqrt(np.mean(stat.astype(np.float64) ** 2)))

    out = ("\n \n***************** Statistics on " + in_f_s + " in ROI *****************")
    out += ("\n Number of rows : " + str(img_size) +
            "\n ***Values are in pixels " +
            "\n Min " + in_f_s + " = \t\t" + fmt(min_value) + " at row # " + str(min_pos + in_top) +
            "\n Max " + in_f_s + " = \t\t" + fmt(max_value) + " at row # " + str(max_pos + in_top) +
            "\n Average " + in_f_s + " = \t" + fmt(mean_value) +
            "\n Mean abs(" + in_f_s + ") = \t" + fmt(mean_abs) +
            "\n Std Dev of " + in_f_s + " = " + fmt(std_dev) +
            "\n\tRMS of " + in_f_s + " = \t" + fmt(rms))
    out += "\n *************************************************************"
    return out


def displacement_per_row(plate, choice, selection, size_x, size_y, flags_or_skips):
    """
    Body of Correct_From_Phase, up to (not including) the image creation.
    plate: 2-D flag / skip plate.  choice: 1 = central column, 2 = average of the
    ROI columns.  selection: ROI on the STEM image (top, left, bottom, right) or None.

    Returns (vec, text): vec = one displacement value per image row (what the
    original stored in abs_flags[:,0] / avg_flags[:,0] / epsilon[:,0]);
    text = the log that the original wrote.
    """
    sy, sx = size_y, size_x
    abs_flags = np.zeros((sy, 1))
    avg_flags = np.zeros((sy, 1))
    top, lef, bot, rig = 0, 0, sy, sx
    text = ""

    if selection is not None:
        top, lef, bot, rig = selection
        sel_w = rig - lef
        central = lef + sel_w / 2
        cc = int(central)
        abs_flags[top:bot, 0] = plate[top:bot, cc]

        avg = plate[:, lef:rig].sum(axis=1) / sel_w
        rows = np.arange(sy)
        avg_flags[:, 0] = np.where((rows > top) & (rows < bot), avg, 0.0)
        text += "\n ****Corrected image calculated from selection (col %d to col %d)" % (lef, rig)
    else:
        central = sx / 2
        cc = int(central)
        abs_flags[:, 0] = plate[:, cc]
        avg_flags[:, 0] = plate.sum(axis=1) / sx
        text += "\n ****Unflagged image calculated from whole image."

    if choice == 1:
        vec = abs_flags
        text += ("\n Correction applied from central column (no %s) of the phase plate"
                 % fmt(central))
    else:
        vec = avg_flags
        text += "\n Correction applied from the average rows of the phase plate"
    text += stats_text(vec, top, bot, flags_or_skips)
    return vec[:, 0].copy(), text


# ---- step 7: CorrectSkips (resampling loop, verbatim) -----------------------
def correct_skips(unflagged, skip_vec):
    """
    Body of CorrectSkips after Correct_From_Phase: re-sample the 'Unflagged'
    image onto the regular grid (paper Eq. 14).
    skip_vec = scan_img[:, 0] of the original (displacement per row).
    """
    sy, sx = unflagged.shape
    scan = (-skip_vec if FLIP_SKIP_SIGN else skip_vec) + np.arange(sy)
    eps = 1e-5
    U = unflagged
    unskipped = np.zeros((sy, sx))

    for ii in range(sy):
        pix_pos = int(np.argmin(np.abs(ii - scan)))
        pix_val = scan[pix_pos]

        max_pos = int(np.argmin(np.where(pix_val < scan,
                                         np.abs(pix_val - scan),
                                         np.abs(pix_val + scan))))
        min_pos = int(np.argmin(np.where(pix_val > scan,
                                         np.abs(pix_val - scan),
                                         np.abs(pix_val + scan))))
        up_val = scan[max_pos]
        lo_val = scan[min_pos]

        if pix_val - ii < 0:
            if abs(pix_val - up_val) > eps:
                unskipped[ii, :] = -1 / (pix_val - up_val) * (
                    (up_val - ii) * U[pix_pos, :] + (ii - pix_val) * U[max_pos, :])
            else:
                unskipped[ii, :] = 1 / 2 * U[pix_pos, :] + 1 / 2 * U[max_pos, :]
        else:
            if abs(pix_val - lo_val) > eps:
                unskipped[ii, :] = -1 / (pix_val - lo_val) * (
                    (lo_val - ii) * U[pix_pos, :] + (ii - pix_val) * U[min_pos, :])
            else:
                unskipped[ii, :] = 1 / 2 * U[pix_pos, :] + 1 / 2 * U[min_pos, :]
    return unskipped


##############################################################################
# SECTION 2 - DATA MODEL + SAVING   (was fc_project.py)
##############################################################################
#
# fc_project.py - data model + persistence of the workbench (NO GUI code).
#
# A PROJECT is a folder:
#
#     <project folder>/
#         project.json                 table layout, cell status / labels / parameters / logs
#         rows/row_0001/<array>.npy    the images / FFTs / phase maps of table row 1
#         rows/row_0002/...
#
# Every table row ("experiment") owns up to 12 CELLS (the buttons of the table).
# A cell has a status:  empty (white) | done (green) | error (red) | incomplete (orange).
#
# Arrays are written lazily: only arrays that changed since the last save are
# rewritten, and after a save the in-memory copies are released, so a project with
# many rows does not need much RAM.
#
##############################################################################

# --------------------------------------------------------------------------
# Table definition.  (slot key, step number 1-8, default button text, prerequisites)
#
# "Step n cannot be implemented before step n-1" is enforced per button chain:
# a button unlocks when the button(s) it really needs are GREEN.  Change the
# lists below if you want a stricter / looser rule, e.g. to make step 4 wait for
# BOTH spots use  ("phase1", 4, ..., ["spot1", "spot2"]).
# --------------------------------------------------------------------------
SLOTS = [
    ("load",     1, "Load File",         []),
    ("fft",      2, "Hanning FT",        ["load"]),
    ("spot1",    3, "(α₀, β₀)",          ["fft"]),
    ("spot2",    3, "(α₁, β₁)",          ["fft"]),
    ("phase1",   4, "Phase 1 map",       ["spot1"]),
    ("phase2",   4, "Phase 2 map",       ["spot2"]),
    ("clean1",   5, "Clean Phase 1 map", ["phase1"]),
    ("clean2",   5, "Clean Phase 2 map", ["phase2"]),
    ("flag",     6, "Unflagged Image",   ["clean1", "clean2"]),
    ("skip",     7, "Unskipped Image",   ["flag"]),
    ("hft_flag", 8, "Unflagged HFT",     ["flag"]),
    ("hft_skip", 8, "Unskipped HFT",     ["skip"]),
]
SLOT_KEYS = [s[0] for s in SLOTS]
STEP_OF = {s[0]: s[1] for s in SLOTS}
DEFAULT_TEXT = {s[0]: s[2] for s in SLOTS}
DEPS = {s[0]: list(s[3]) for s in SLOTS}

STEP_HEADERS = ["STEP 1\n(Select Image)", "STEP 2\n(Compute hFT)", "STEP 3\n(Spots selection)",
                "STEP 4\n(Phase map generation)", "STEP 5\n(Phase map clearing)",
                "STEP 6\n(Flag)", "STEP 7\n(Skips)", "STEP 8\n(Compare HFT)"]

SLOT_NAME = {
    "load": "Step 1 - Load File", "fft": "Step 2 - Hanning FT",
    "spot1": "Step 3 - (α₀, β₀)", "spot2": "Step 3 - (α₁, β₁)",
    "phase1": "Step 4 - Phase 1 map", "phase2": "Step 4 - Phase 2 map",
    "clean1": "Step 5 - Clean Phase 1 map", "clean2": "Step 5 - Clean Phase 2 map",
    "flag": "Step 6 - Unflagged Image", "skip": "Step 7 - Unskipped Image",
    "hft_flag": "Step 8 - Unflagged HFT", "hft_skip": "Step 8 - Unskipped HFT",
}

# arrays (files) that belong to each cell; they are deleted when the cell is cleared
OWNS = {
    "load": ["source"], "fft": ["fft"], "spot1": [], "spot2": [],
    "phase1": ["streak_1", "phase_1"], "phase2": ["streak_2", "phase_2"],
    "clean1": ["clean_1"], "clean2": ["clean_2"],
    "flag": ["unflagged", "flag_vec"], "skip": ["unskipped", "skip_vec"],
    "hft_flag": ["hft_flag"], "hft_skip": ["hft_skip"],
}

EMPTY, DONE, ERROR, INCOMPLETE = "empty", "done", "error", "incomplete"


def downstream_of(slot):
    """All slots that (transitively) depend on `slot`."""
    out, todo = [], [slot]
    while todo:
        cur = todo.pop()
        for k in SLOT_KEYS:
            if cur in DEPS[k] and k not in out:
                out.append(k)
                todo.append(k)
    return [k for k in SLOT_KEYS if k in out]


def new_cell():
    return {"status": EMPTY, "label": "", "data": {}, "log": "", "error": ""}


# ==========================================================================
class RowState:
    """One table row = one experiment (own source image + own parameters)."""

    def __init__(self, project, rid, note=""):
        self.project = project
        self.id = rid
        self.note = note
        self.cells = {k: new_cell() for k in SLOT_KEYS}
        self._cache = {}
        self._dirty = set()
        self._gone = set()

    # ---- array storage ----------------------------------------------------
    @property
    def dir(self):
        return os.path.join(self.project.path, "rows", "row_%04d" % self.id)

    def _file(self, name):
        return os.path.join(self.dir, name + ".npy")

    def has(self, name):
        if name in self._cache:
            return True
        return name not in self._gone and os.path.exists(self._file(name))

    def get(self, name):
        if name in self._cache:
            return self._cache[name]
        if name in self._gone:
            return None
        f = self._file(name)
        if os.path.exists(f):
            arr = np.load(f)
            self._cache[name] = arr
            return arr
        return None

    def put(self, name, arr):
        self._cache[name] = np.asarray(arr)
        self._dirty.add(name)
        self._gone.discard(name)

    def drop(self, name):
        self._cache.pop(name, None)
        self._dirty.discard(name)
        self._gone.add(name)

    def flush(self):
        os.makedirs(self.dir, exist_ok=True)
        for name in list(self._gone):
            try:
                os.remove(self._file(name))
            except FileNotFoundError:
                pass
        self._gone.clear()
        for name in list(self._dirty):
            if name in self._cache:
                tmp = self._file(name) + ".tmp"
                with open(tmp, "wb") as fh:
                    np.save(fh, self._cache[name])
                os.replace(tmp, self._file(name))
        self._dirty.clear()

    def release(self):
        """Free the RAM copies (only call after flush())."""
        if not self._dirty:
            self._cache.clear()

    # ---- convenience --------------------------------------------------------
    def status(self, slot):
        return self.cells[slot]["status"]

    def source_name(self):
        return self.cells["load"]["data"].get("name", "")

    def to_json(self):
        return {"id": self.id, "note": self.note, "cells": self.cells}

    @classmethod
    def from_json(cls, project, obj):
        row = cls(project, int(obj["id"]), obj.get("note", ""))
        for k in SLOT_KEYS:
            c = obj.get("cells", {}).get(k)
            if c:
                cell = new_cell()
                cell.update(c)
                row.cells[k] = cell
        return row


# ==========================================================================
def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


class Project:
    FILE = "project.json"
    VERSION = 1

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.rows = []
        self.next_id = 1

    # ---- open / create -----------------------------------------------------
    @classmethod
    def open_or_create(cls, path):
        os.makedirs(path, exist_ok=True)
        prj = cls(path)
        f = os.path.join(prj.path, cls.FILE)
        if os.path.exists(f):
            prj._load()
        else:
            prj.add_row()
            prj.save()
        return prj

    @classmethod
    def exists(cls, path):
        return os.path.exists(os.path.join(path, cls.FILE))

    def _load(self):
        with open(os.path.join(self.path, self.FILE), "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        self.next_id = int(obj.get("next_id", 1))
        self.rows = [RowState.from_json(self, r) for r in obj.get("rows", [])]
        if not self.rows:
            self.add_row()
        self.next_id = max([self.next_id] + [r.id + 1 for r in self.rows])
        # a cell can only be green if its files really exist (e.g. a copied folder)
        for row in self.rows:
            for k in SLOT_KEYS:
                if row.cells[k]["status"] == DONE and any(not row.has(a) for a in OWNS[k]):
                    row.cells[k]["status"] = ERROR
                    row.cells[k]["error"] = "Result files are missing in the project folder."

    # ---- save -----------------------------------------------------------------
    def save(self, release=False):
        os.makedirs(self.path, exist_ok=True)
        for row in self.rows:
            row.flush()
        obj = {"version": self.VERSION, "next_id": self.next_id,
               "rows": [r.to_json() for r in self.rows]}
        f = os.path.join(self.path, self.FILE)
        tmp = f + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, default=_json_default)
        os.replace(tmp, f)
        if release:
            for row in self.rows:
                row.release()

    # ---- rows ------------------------------------------------------------------
    def add_row(self):
        row = RowState(self, self.next_id)
        self.next_id += 1
        self.rows.append(row)
        return row

    def duplicate_row(self, row):
        """Copy a whole row (all results). Then delete the cells you want to redo."""
        self.save()                                   # disk is now identical to memory
        new = RowState(self, self.next_id)
        self.next_id += 1
        new.note = (row.note + " (copy)").strip()
        new.cells = copy.deepcopy(row.cells)
        if os.path.isdir(row.dir):
            shutil.copytree(row.dir, new.dir)
        idx = self.rows.index(row)
        self.rows.insert(idx + 1, new)
        return new

    def delete_row(self, row):
        self.rows.remove(row)
        if not self.rows:
            self.add_row()
        self.save()
        shutil.rmtree(row.dir, ignore_errors=True)

    # ---- dependency logic --------------------------------------------------------
    def unmet(self, row, slot):
        """Prerequisite slots that are not green yet."""
        return [d for d in DEPS[slot] if row.status(d) != DONE]

    def is_unlocked(self, row, slot):
        return not self.unmet(row, slot)

    def nonempty_downstream(self, row, slot):
        return [k for k in downstream_of(slot) if row.status(k) != EMPTY]

    def clear_cell(self, row, slot):
        for a in OWNS[slot]:
            row.drop(a)
        row.cells[slot] = new_cell()

    def clear_downstream(self, row, slot):
        for k in downstream_of(slot):
            self.clear_cell(row, k)

    def delete_work(self, row, slot):
        """Delete key: clear this cell and everything that was built on it."""
        self.clear_downstream(row, slot)
        self.clear_cell(row, slot)


##############################################################################
# SECTION 3 - REUSABLE GUI WIDGETS   (was wb_widgets.py)
##############################################################################
#
# wb_widgets.py - reusable GUI pieces of the workbench.
#
# Ported from flag_correction_guided.py: ScrollFrame, ImageDoc -> ViewDoc,
# LiveProfile, Viewer -> ImageViewer (pixel inspector + ROI selector).
#
##############################################################################

COL = {"ok": "#0a7d2c", "warn": "#b36b00", "bad": "#c0201c", "info": "#444444"}


# --------------------------------------------------------------------------
def app_data_dir():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "FlagCorrectionWorkbench")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def log_exception():
    """Append the current traceback to error.log (the exe has no console)."""
    try:
        with open(os.path.join(app_data_dir(), "error.log"), "a", encoding="utf-8") as fh:
            fh.write("\n--- %s ---\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
            fh.write(traceback.format_exc())
    except Exception:
        pass


# ==========================================================================
class ScrollFrame(ttk.Frame):
    """Vertically scrollable container; put children into `.inner`."""

    def __init__(self, parent, width=480):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, width=width)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _e):
        self.canvas.bind_all("<MouseWheel>", self._wheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))

    def _unbind_wheel(self, _e):
        for s in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(s)

    def _wheel(self, e):
        step = -1 if e.delta > 0 else 1
        self.canvas.yview_scroll(step * 2, "units")


# ==========================================================================
# Image data (what the DM script called an ImageDoc) + live profile
# ==========================================================================
class ViewDoc:
    """Pixel data + (optional) rectangle selection (ROI), shown in an ImageViewer."""

    def __init__(self, data, name="", is_fft=False):
        self.data = np.asarray(data)
        self.name = name
        self.selection = None       # (top, left, bottom, right) or None
        self.profile = None
        self.is_fft = is_fft
        self.viewer = None

    def display_array(self):
        if np.iscomplexobj(self.data):
            return np.log1p(np.abs(self.data))     # FFT shown on log scale
        return self.data

    def set_selection(self, top, left, bottom, right):
        """DM SetSelection(top, left, bottom, right)."""
        h, w = self.data.shape
        top, bottom = int(max(0, min(h, top))), int(max(0, min(h, bottom)))
        left, right = int(max(0, min(w, left))), int(max(0, min(w, right)))
        self.selection = (top, left, bottom, right)
        if self.viewer is not None:
            self.viewer.on_selection_set(self)

    def new_live_profile(self, viewer, x1, y1, x2, y2, width, parent):
        viewer.show_doc(self)
        if self.profile is not None:
            self.profile.close()
        self.profile = LiveProfile(self, x1, y1, x2, y2, width, parent)
        self.profile.attach(viewer)


class LiveProfile:
    """Counterpart of ImageDisplay.NewLiveProfile()."""

    def __init__(self, doc, x1, y1, x2, y2, width, parent):
        self.doc = doc
        self.pts = [[float(x1), float(y1)], [float(x2), float(y2)]]
        self.width = max(1, int(width))
        self.drag = None
        self.line = None
        self.viewer = None
        self.cids = []

        self.win = tk.Toplevel(parent)
        self.win.title("Live profile of " + doc.name)
        self.fig = Figure(figsize=(5, 3))
        self.pax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.win)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self.win)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.update()

    def attach(self, viewer):
        self.viewer = viewer
        (self.line,) = viewer.ax.plot([self.pts[0][0], self.pts[1][0]],
                                      [self.pts[0][1], self.pts[1][1]],
                                      "-o", color="yellow", lw=1.2, ms=4,
                                      scalex=False, scaley=False)
        c = viewer.canvas
        self.cids = [c.mpl_connect("button_press_event", self._press),
                     c.mpl_connect("motion_notify_event", self._motion),
                     c.mpl_connect("button_release_event", self._release)]
        self.update()

    def detach(self):
        if self.viewer is None:
            return
        for cid in self.cids:
            try:
                self.viewer.canvas.mpl_disconnect(cid)
            except Exception:
                pass
        try:
            if self.line is not None:
                self.line.remove()
        except Exception:
            pass
        self.line = None
        self.viewer = None
        self.cids = []

    def _press(self, ev):
        if self.viewer is None or ev.inaxes is not self.viewer.ax or ev.button not in (2, 3):
            return
        disp = self.viewer.ax.transData.transform(self.pts)
        p = np.array([ev.x, ev.y])
        d = [np.hypot(*(disp[i] - p)) for i in (0, 1)]
        if min(d) < 12:
            self.drag = ("pt", int(np.argmin(d)))
            return
        a, b = disp[0], disp[1]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        s = 0.0 if L2 == 0 else max(0.0, min(1.0, float(np.dot(p - a, ab)) / L2))
        if np.hypot(*(a + s * ab - p)) < 12:
            self.drag = ("all", (ev.xdata, ev.ydata), [list(q) for q in self.pts])

    def _motion(self, ev):
        if self.drag is None or ev.xdata is None:
            return
        if self.drag[0] == "pt":
            self.pts[self.drag[1]] = [ev.xdata, ev.ydata]
        else:
            dx, dy = ev.xdata - self.drag[1][0], ev.ydata - self.drag[1][1]
            self.pts = [[q[0] + dx, q[1] + dy] for q in self.drag[2]]
        self.update()

    def _release(self, ev):
        self.drag = None

    def update(self):
        img = self.doc.data
        img = np.abs(img) if np.iscomplexobj(img) else img
        (x1, y1), (x2, y2) = self.pts
        prof = core.sample_profile(img, x1, y1, x2, y2, self.width)
        self.pax.clear()
        self.pax.plot(prof)
        self.pax.set_xlabel("Position along line (pixel)")
        self.pax.set_title("width = %d px, length = %.1f px"
                           % (self.width, math.hypot(x2 - x1, y2 - y1)))
        self.canvas.draw_idle()
        if self.line is not None and self.viewer is not None:
            self.line.set_data([x1, x2], [y1, y2])
            self.viewer.canvas.draw_idle()

    def close(self):
        self.detach()
        if self.win is not None:
            try:
                self.win.destroy()
            except Exception:
                pass
            self.win = None
        if self.doc.profile is self:
            self.doc.profile = None


# ==========================================================================
# Viewer = image display + pixel inspector + (optional) ROI selector
# ==========================================================================
class ImageViewer(ttk.Frame):
    D = 21                                         # inspector patch size (odd)

    def __init__(self, parent, roi_enabled=False, roi_checker=None):
        super().__init__(parent)
        self.doc = None
        self.selector = None
        self.im = None
        self._disp = None
        self._last = 0.0
        self.roi_enabled = roi_enabled
        self.roi_checker = roi_checker      # callable(doc, sel) -> (level, message)

        # step-specific widgets (image toggles ...) go into this frame
        self.header = ttk.Frame(self)
        self.header.pack(fill="x", padx=4, pady=2, side="top")

        # ---- figure: main axes + inspector lens -------------------------
        self.fig = Figure(figsize=(7.5, 6.5))
        self.ax = self.fig.add_axes([0.06, 0.06, 0.68, 0.88])
        self.lens_ax = self.fig.add_axes([0.77, 0.58, 0.21, 0.34])
        D = self.D
        try:
            cmap = copy.copy(plt.get_cmap("gray"))
        except Exception:
            cmap = "gray"
        try:
            cmap.set_bad("0.2")
        except Exception:
            pass
        self.lens_im = self.lens_ax.imshow(np.zeros((D, D)), cmap=cmap,
                                           extent=(-D / 2, D / 2, D / 2, -D / 2),
                                           interpolation="nearest")
        self.lens_ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="red", lw=1.5))
        self.lens_ax.set_xticks([])
        self.lens_ax.set_yticks([])
        self.lens_ax.set_title("Pixel inspector (%dx%d px)" % (D, D), fontsize=8)
        self.info = self.fig.text(0.77, 0.54, "Move the mouse over\nthe image to inspect\npixels.",
                                  va="top", family="monospace", fontsize=8)

        # PACK ORDER MATTERS: Tk gives space to widgets in the order they are packed.
        # The toolbar and the ROI bar are packed (at the bottom) BEFORE the image, so
        # they can never be squeezed out of a window that is shorter than the figure.
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)   # packs itself at the bottom
        self.canvas.mpl_connect("motion_notify_event", self._on_move)

        # ---- ROI bar ----------------------------------------------------
        self.e_vars = [tk.StringVar() for _ in range(4)]
        self.roi_lbl = None
        if roi_enabled:
            bar = ttk.Frame(self)
            bar.pack(side="bottom", fill="x", padx=4, pady=2)
            self.roi_lbl = tk.Label(bar, text="", justify="left", anchor="w",
                                    wraplength=800, font=("TkDefaultFont", 9, "bold"))
            self.roi_lbl.pack(fill="x")
            row = ttk.Frame(bar)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text="Set ROI by numbers:").pack(side="left")
            for name, var in zip(("Top", "Left", "Bottom", "Right"), self.e_vars):
                ttk.Label(row, text=" " + name).pack(side="left")
                ttk.Entry(row, textvariable=var, width=6).pack(side="left")
            ttk.Button(row, text="Apply", command=self.apply_numeric).pack(side="left", padx=4)
            ttk.Button(row, text="Clear ROI", command=self.clear_roi).pack(side="left", padx=2)
            ttk.Button(row, text="Snap ROI to 2^n square",
                       command=self.snap_pow2).pack(side="left", padx=2)
            ttk.Label(bar, foreground="gray",
                      text="Left-drag = draw/resize/move ROI  |  click = remove ROI  |  "
                           "right-drag = move profile line  |  toolbar = zoom/pan").pack(anchor="w")
        else:
            ttk.Label(self, foreground="gray",
                      text="Right-drag = move profile line (step 8)  |  toolbar = zoom/pan").pack(
                side="bottom", anchor="w", padx=4)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, side="top")   # image: last
        self.show_doc(None)

    # ---- showing an image -------------------------------------------------
    def _kill_selector(self):
        if self.selector is not None:
            try:
                self.selector.set_active(False)
                self.selector.disconnect_events()
            except Exception:
                pass
            self.selector = None

    def _make_selector(self):
        """RectangleSelector; newer matplotlib versions (>= 3.5) dropped onmove_callback."""
        kwargs = dict(useblit=False, button=[1], minspanx=1, minspany=1,
                      spancoords="data", interactive=True)
        try:
            return RectangleSelector(self.ax, self._on_select,
                                     onmove_callback=self._on_drag, **kwargs)
        except TypeError:
            return RectangleSelector(self.ax, self._on_select, **kwargs)

    def show_doc(self, doc, placeholder="No image yet"):
        if self.doc is not None and self.doc.profile is not None:
            self.doc.profile.detach()
        self._kill_selector()
        self.doc = doc
        self.ax.clear()
        self.im = None
        if doc is None:
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.ax.text(0.5, 0.5, placeholder, ha="center", va="center",
                         transform=self.ax.transAxes, fontsize=11)
        else:
            doc.viewer = self
            h, w = doc.data.shape
            self._disp = doc.display_array()
            self.im = self.ax.imshow(self._disp, cmap="gray", extent=(0, w, h, 0),
                                     interpolation="nearest")
            self.ax.set_title(doc.name, fontsize=10)
            self.ax.set_xlabel("x = column (pixel)")
            self.ax.set_ylabel("y = row (pixel)")
            if self.roi_enabled:
                self.selector = self._make_selector()
                if doc.selection is not None:
                    self._apply_sel(doc.selection)
            if doc.profile is not None:
                doc.profile.attach(self)
        self.canvas.draw_idle()
        self.update_roi_ui()

    def refresh(self, doc):
        if doc is not self.doc or self.im is None:
            return
        self._disp = doc.display_array()
        self.im.set_data(self._disp)
        self.im.set_clim(float(np.nanmin(self._disp)), float(np.nanmax(self._disp)))
        if doc.profile is not None:
            doc.profile.update()
        self.canvas.draw_idle()

    # ---- pixel inspector --------------------------------------------------
    def _on_move(self, ev):
        if self.doc is None or ev.inaxes is not self.ax or ev.xdata is None:
            return
        try:                                          # pause ROI while zoom/pan active
            if self.selector is not None:
                self.selector.set_active(not bool(self.toolbar.mode))
        except Exception:
            pass

        # live ROI size feedback while the left button is held down
        if (self.selector is not None and ev.button == 1
                and not bool(self.toolbar.mode)):
            try:
                if self.selector.get_visible():
                    x0, x1, y0, y1 = self.selector.extents
                    self._set_label(self._rect_from(x0, x1, y0, y1))
            except Exception:
                pass

        now = time.monotonic()
        if now - self._last < 0.05:
            return
        self._last = now
        h, w = self.doc.data.shape
        col, row = int(math.floor(ev.xdata)), int(math.floor(ev.ydata))
        if not (0 <= col < w and 0 <= row < h):
            return
        patch = core.extract_patch(self._disp, row, col, self.D)
        self.lens_im.set_data(patch)
        fin = patch[np.isfinite(patch)]
        if fin.size:
            lo, hi = float(fin.min()), float(fin.max())
            self.lens_im.set_clim(lo, hi if hi > lo else lo + 1)
        val = self.doc.data[row, col]
        val = abs(val) if np.iscomplexobj(self.doc.data) else val
        lines = ["x (column) = %d" % col, "y (row)    = %d" % row,
                 "value      = %s" % fmt(val)]
        if np.iscomplexobj(self.doc.data) or self.doc.is_fft:
            dx, dy = col - w / 2, h / 2 - row
            r = math.hypot(dx, dy)
            lines += ["", "From FFT centre:", "dx = %g   dy = %g" % (dx, dy),
                      "radius = %.1f px" % r]
            if r > 0:
                lines.append("period ~ %.2f px" % (w / r))
        self.info.set_text("\n".join(lines))
        self.canvas.draw_idle()

    # ---- ROI --------------------------------------------------------------
    def _rect_from(self, x0, x1, y0, y1):
        h, w = self.doc.data.shape
        left, right = dm_round(min(x0, x1)), dm_round(max(x0, x1))
        top, bottom = dm_round(min(y0, y1)), dm_round(max(y0, y1))
        left, right = max(0, left), min(w, right)
        top, bottom = max(0, top), min(h, bottom)
        if right - left < 1 or bottom - top < 1:
            return None
        return (top, left, bottom, right)

    def _on_select(self, eclick, erelease):
        if self.doc is None:
            return
        x0, x1, y0, y1 = self.selector.extents
        self.doc.selection = self._rect_from(x0, x1, y0, y1)
        self.update_roi_ui()

    def _on_drag(self, ec, er):
        if self.doc is None or ec.xdata is None or er.xdata is None:
            return
        self._set_label(self._rect_from(ec.xdata, er.xdata, ec.ydata, er.ydata))

    def _apply_sel(self, sel):
        t, l, b, r = sel
        try:
            self.selector.extents = (l, r, t, b)
            self.selector.set_visible(True)
        except Exception:
            pass

    def on_selection_set(self, doc):
        if doc is self.doc and self.selector is not None and doc.selection is not None:
            self._apply_sel(doc.selection)
            self.canvas.draw_idle()
        if doc is self.doc:
            self.update_roi_ui()

    def clear_roi(self):
        if self.doc is None:
            return
        self.doc.selection = None
        self.show_doc(self.doc)

    def apply_numeric(self):
        if self.doc is None:
            return
        try:
            t, l, b, r = [int(float(v.get())) for v in self.e_vars]
        except ValueError:
            messagebox.showerror("ROI", "Top, Left, Bottom and Right must be numbers.",
                                 parent=self.winfo_toplevel())
            return
        h, w = self.doc.data.shape
        t, b = max(0, min(h, t)), max(0, min(h, b))
        l, r = max(0, min(w, l)), max(0, min(w, r))
        if b - t < 1 or r - l < 1:
            messagebox.showerror("ROI", "Bottom must be > Top and Right must be > Left.",
                                 parent=self.winfo_toplevel())
            return
        self.doc.set_selection(t, l, b, r)

    def snap_pow2(self):
        if self.doc is None or self.doc.selection is None:
            messagebox.showinfo("ROI", "Draw a ROI first, then snap it.",
                                parent=self.winfo_toplevel())
            return
        t, l, b, r = self.doc.selection
        h, w = self.doc.data.shape
        side = min(b - t, r - l)
        p = 1
        while p * 2 <= side:
            p *= 2
        nt = max(0, min(h - p, int(round((t + b) / 2 - p / 2))))
        nl = max(0, min(w - p, int(round((l + r) / 2 - p / 2))))
        self.doc.set_selection(nt, nl, nt + p, nl + p)

    def _set_label(self, sel):
        if self.roi_lbl is None:
            return
        if self.doc is None:
            self.roi_lbl.config(text="", fg=COL["info"])
            return
        if sel is None:
            base = "ROI: none  (whole image)"
        else:
            t, l, b, r = sel
            base = "ROI: %d px wide x %d px high   (columns %d-%d, rows %d-%d)" % (
                r - l, b - t, l, r, t, b)
        level, msg = ("info", "")
        if self.roi_checker is not None:
            level, msg = self.roi_checker(self.doc, sel)
        self.roi_lbl.config(text=base + ("\n" + msg if msg else ""), fg=COL[level])

    def update_roi_ui(self):
        if not self.roi_enabled:
            return
        sel = self.doc.selection if self.doc is not None else None
        self._set_label(sel)
        for k, v in enumerate(self.e_vars):
            v.set("" if sel is None else str(sel[k]))


# ==========================================================================
# Downloads
# ==========================================================================
_FT = {"tif": ("TIFF image (32-bit float)", "*.tif"),
       "npy": ("NumPy array (exact values)", "*.npy"),
       "png": ("PNG preview (8-bit, as displayed)", "*.png"),
       "csv": ("CSV table", "*.csv")}


def _real(arr):
    return np.abs(arr) if np.iscomplexobj(arr) else arr


def write_array(path, arr):
    """Write `arr` in the format given by the file extension.

    .npy  exact values (complex FFTs stay complex)
    .tif  float32; complex arrays are written as their amplitude |F|
    .png  8-bit preview scaled like the viewer (complex: log(1+|F|))
    .csv  text table; complex arrays are written as their amplitude |F|
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, arr)
    elif ext in (".tif", ".tiff"):
        a = _real(arr).astype(np.float32)
        try:
            import tifffile
            tifffile.imwrite(path, a)
        except ImportError:
            from PIL import Image
            Image.fromarray(a).save(path)       # float32 -> 32-bit float TIFF
    elif ext == ".png":
        from PIL import Image
        a = np.log1p(np.abs(arr)) if np.iscomplexobj(arr) else np.asarray(arr, dtype=np.float64)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        u8 = np.zeros(a.shape, np.uint8) if hi <= lo else \
            np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(u8).save(path)
    elif ext == ".csv":
        np.savetxt(path, _real(arr), delimiter=",", fmt="%.10g")
    else:
        raise ValueError("Unknown file type: " + ext)


def download_array(parent, arr, stem, formats=("tif", "npy", "png", "csv")):
    if arr is None:
        messagebox.showinfo("Download", "Nothing to download yet.", parent=parent)
        return
    path = filedialog.asksaveasfilename(
        parent=parent, title="Save as", initialfile=stem,
        defaultextension="." + formats[0], filetypes=[_FT[f] for f in formats])
    if not path:
        return
    if os.path.splitext(path)[1].lower() not in tuple("." + f for f in formats) + (".tiff",):
        path += "." + formats[0]
    try:
        write_array(path, arr)
        messagebox.showinfo("Download", "Saved:\n" + path, parent=parent)
    except Exception as e:                           # noqa
        log_exception()
        messagebox.showerror("Download", "Could not save the file:\n%s" % e, parent=parent)


def download_table(parent, header, columns, stem):
    """Save per-row values (distortion map) as CSV. columns = list of 1-D arrays."""
    path = filedialog.asksaveasfilename(
        parent=parent, title="Save distortion map", initialfile=stem,
        defaultextension=".csv", filetypes=[_FT["csv"]])
    if not path:
        return
    try:
        data = np.column_stack(columns)
        np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.10g")
        messagebox.showinfo("Download", "Saved:\n" + path, parent=parent)
    except Exception as e:                           # noqa
        log_exception()
        messagebox.showerror("Download", "Could not save the file:\n%s" % e, parent=parent)


##############################################################################
# SECTION 4 - THE EIGHT STEP WINDOWS   (was wb_steps.py)
##############################################################################
#
# wb_steps.py - the eight full-screen popup windows (one class per step).
#
# Every popup:  left  = instructions / controls / results (+ download buttons)
#               right = image viewer (pixel inspector, ROI where a selection is needed)
#               bottom right = "Complete task"
#
# All numerics are in fc_core.py (unchanged); the popups only call them and store
# the results in the project (fc_project.py).
#
##############################################################################

WRAP = 660
RES_BG = "#f0f0f0"


def _short(txt, n=22):
    return txt if len(txt) <= n else txt[:n - 1] + "…"


# ==========================================================================
class StepWindow:
    """Common frame of all popups."""
    TITLE = ""
    WHAT = ""
    USE_ROI = False

    def __init__(self, app, row, slot):
        self.app, self.row, self.slot = app, row, slot
        app.current_popup = self
        self.st = row
        self.cell = row.cells[slot]
        self.dirty = False
        self._cleared = False
        self.docs = {}

        self.win = tk.Toplevel(app.root)
        idx = app.project.rows.index(row) + 1
        self.win.title("Row %d  -  %s" % (idx, fp.SLOT_NAME[slot]))
        self._maximize()
        self.win.protocol("WM_DELETE_WINDOW", self.on_x)

        self.prepare()                                     # subclass: variables / state

        # ---------------- left | right ----------------
        left = ttk.Frame(self.win, width=760)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right = ttk.Frame(self.win)
        right.pack(side="left", fill="both", expand=True)

        # results (bottom of the left part, fixed)
        res = tk.Frame(left, bg=RES_BG)
        res.pack(side="bottom", fill="x")
        tk.Label(res, text="Results", font=("Segoe UI", 16), fg="#555555",
                 bg=RES_BG).pack(anchor="w", padx=20, pady=(8, 2))
        self.lbl_res = tk.Label(res, text="", justify="left", anchor="w", bg=RES_BG,
                                font=("Segoe UI", 11), fg="#333333", wraplength=700)
        self.lbl_res.pack(fill="x", padx=20)
        self.btn_box = tk.Frame(res, bg=RES_BG)
        self.btn_box.pack(fill="x", padx=14, pady=2)
        tf = tk.Frame(res, bg=RES_BG)
        tf.pack(fill="x", padx=14, pady=(0, 8))
        self.txt = tk.Text(tf, height=8, wrap="word", font=("Consolas", 9), state="disabled")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # instructions + controls (scrollable)
        sf = ScrollFrame(left, width=720)
        sf.pack(side="top", fill="both", expand=True)
        host = sf.inner
        ttk.Label(host, text="Step %d of 8:  %s" % (fp.STEP_OF[slot], self.TITLE),
                  font=("TkDefaultFont", 12, "bold"), wraplength=WRAP).pack(anchor="w", pady=(2, 4), padx=4)
        box = ttk.LabelFrame(host, text="What this step does")
        box.pack(fill="x", pady=3, padx=4)
        ttk.Label(box, text=self.WHAT, wraplength=WRAP - 20, justify="left").pack(
            anchor="w", padx=6, pady=4)
        ctrl = ttk.LabelFrame(host, text="Controls")
        ctrl.pack(fill="x", pady=6, padx=4)
        inner = ttk.Frame(ctrl)
        inner.pack(fill="x", padx=6, pady=6)

        # viewer + complete button (right)
        bottom = tk.Frame(right, bg=RES_BG)
        bottom.pack(side="bottom", fill="x")
        self.lbl_status = tk.Label(bottom, text="", bg=RES_BG, anchor="w", justify="left",
                                   wraplength=700, fg=COL["info"])
        self.lbl_status.pack(side="left", padx=10, fill="x", expand=True)
        ttk.Button(bottom, text="Complete task", style="Big.TButton",
                   command=self.complete).pack(side="right", padx=14, pady=10)
        self.viewer = ImageViewer(right, roi_enabled=self.USE_ROI, roi_checker=self.roi_check)
        self.viewer.pack(fill="both", expand=True)

        self.build_controls(inner)
        self.on_open()
        self.refresh_results()
        if self.cell["error"] and self.cell["status"] == ERROR:
            self.set_status("Last attempt failed: " + self.cell["error"], "bad")

        self.win.update_idletasks()
        try:                                               # modal
            self.win.wait_visibility()
            self.win.grab_set()
        except tk.TclError:
            pass
        self.win.lift()
        self.win.focus_set()

    # ---------------------------------------------------------------- hooks
    def prepare(self): pass
    def build_controls(self, f): pass
    def on_open(self): pass
    def roi_check(self, doc, sel): return "info", ""
    def result_lines(self): return []
    def downloads(self): return []
    def validate(self): return None
    def finalize(self): pass
    def save_view_state(self): pass
    def cleanup(self): pass

    # ---------------------------------------------------------------- helpers
    @property
    def name(self):
        return self.row.source_name() or "image"

    @property
    def sizes(self):
        src = self.st.get("source")
        return src.shape if src is not None else (512, 512)

    def _maximize(self):
        try:
            self.win.state("zoomed")                       # Windows: full-screen window
        except tk.TclError:
            try:
                self.win.attributes("-zoomed", True)
            except tk.TclError:
                self.win.geometry("%dx%d+0+0" % (self.win.winfo_screenwidth(),
                                                 self.win.winfo_screenheight()))

    @staticmethod
    def _int(var, label):
        try:
            return int(float(var.get()))
        except ValueError:
            raise DMError("'%s' must be an integer" % label)

    @staticmethod
    def _float(var, label):
        try:
            return float(var.get())
        except ValueError:
            raise DMError("'%s' must be a number" % label)

    def set_status(self, text, level="info"):
        self.lbl_status.config(text=text, fg=COL[level])

    def log(self, text):
        self.cell["log"] = (self.cell["log"] + text)[-30000:]
        self.refresh_log()

    def refresh_log(self):
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("end", self.cell["log"].strip("\n"))
        self.txt.see("end")
        self.txt.config(state="disabled")

    def refresh_results(self):
        self.lbl_res.config(text="\n".join(self.result_lines()))
        for w in self.btn_box.winfo_children():
            w.destroy()
        for text, cb in self.downloads():
            ttk.Button(self.btn_box, text=text, command=cb).pack(side="left", padx=6, pady=4)
        self.refresh_log()

    def changed(self):
        """The step produced new results: it is not 'completed' any more."""
        self.dirty = True
        self.cell["error"] = ""
        self.cell["status"] = INCOMPLETE
        self.set_status("Result updated. Press 'Complete task' when you are happy with it.", "info")

    def confirm_overwrite(self):
        """Ask once before results that depend on this step are deleted."""
        if self._cleared:
            return True
        ds = self.app.project.nonempty_downstream(self.row, self.slot)
        if ds:
            names = "\n   ".join(fp.SLOT_NAME[k] for k in ds)
            if not messagebox.askyesno(
                    "Re-run this step?",
                    "Changing this step deletes the results that were built on it:\n\n   %s\n\n"
                    "Continue?" % names, parent=self.win):
                return False
            self.app.project.clear_downstream(self.row, self.slot)
        self._cleared = True
        return True

    def run(self, fn, *a):
        """Run a button action: busy cursor, error -> red cell + message box, autosave."""
        try:
            self.win.config(cursor="watch")
            self.win.update_idletasks()
        except tk.TclError:
            pass
        try:
            return fn(*a)
        except Cancelled:
            return None
        except Exception as e:                              # noqa
            log_exception()
            self.fail(str(e))
            return None
        finally:
            try:
                self.win.config(cursor="")
            except tk.TclError:
                pass
            self.autosave()

    def fail(self, msg):
        c = self.cell
        c["error"] = msg
        if c["status"] != DONE:
            c["status"] = ERROR
        self.log("\n!!! ERROR: %s" % msg)
        self.set_status("ERROR: " + msg, "bad")
        messagebox.showerror("Error", msg, parent=self.win)

    def autosave(self):
        try:
            self.app.project.save()
        except Exception:                                   # noqa
            log_exception()

    # ---------------------------------------------------------------- closing
    def complete(self):
        try:
            msg = self.validate()
        except Exception as e:                              # noqa
            log_exception()
            msg = str(e)
        if msg:
            messagebox.showwarning("Task not complete yet", msg, parent=self.win)
            return
        self.safe_view_state()
        self.finalize()
        self.cell["status"] = DONE
        self.cell["error"] = ""
        self.close_window()

    def on_x(self):
        """Window close button: keep the work, but the task is not 'completed'."""
        self.safe_view_state()
        c = self.cell
        if c["status"] == DONE and not self.dirty:
            pass
        elif c["status"] == ERROR:
            pass
        else:
            c["status"] = INCOMPLETE
        self.close_window()

    def safe_view_state(self):
        try:
            self.save_view_state()
        except Exception:                                   # noqa
            log_exception()

    def close_window(self):
        try:
            self.cleanup()
        except Exception:                                   # noqa
            log_exception()
        for d in self.docs.values():
            if d is not None and d.profile is not None:
                d.profile.close()
        try:
            self.win.grab_release()
        except tk.TclError:
            pass
        self.win.destroy()
        self.docs = {}
        self.app.current_popup = None
        self.app.popup_closed(self.row)


# ==========================================================================
# STEP 1  -  load image
# ==========================================================================
class LoadWin(StepWindow):
    TITLE = "Load and choose the STEM image"
    WHAT = ("Choose the scanning (STEM) image that contains a lattice / periodic structure and "
            "shows the row-displacement artefact: vertical streaks through every spot of its "
            "Fourier transform. Scan lines are the image ROWS.\n\n"
            "Image requirements: square (width = height), even number of pixels and, for the "
            "Hanning FT in step 2, a side length that is a power of 2 (256, 512, 1024, 2048). "
            "Crop the image first if it is not.")

    def build_controls(self, f):
        r = ttk.Frame(f)
        r.pack(fill="x")
        ttk.Button(r, text="Open image file...",
                   command=lambda: self.run(self.open_file)).pack(side="left", padx=2)
        ttk.Button(r, text="Synthetic test image",
                   command=lambda: self.run(self.synth)).pack(side="left", padx=2)
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="Only one image can be loaded per table row. Loading another one replaces it "
                       "(and deletes everything that was built on it). Supported: .dm3 .dm4 .tif "
                       ".png .jpg .bmp .npy").pack(anchor="w", pady=6)

    def on_open(self):
        src = self.st.get("source")
        if src is not None:
            self._show(src)
        else:
            self.viewer.show_doc(None, "No image yet\n\nStep 1: open an image file\n"
                                       "(or generate the synthetic test image)")

    def _show(self, arr):
        d = ViewDoc(arr, self.cell["data"].get("file", "image"))
        self.docs["src"] = d
        self.viewer.show_doc(d)

    def _install(self, data, name, fname, path, text):
        data = np.asarray(data, dtype=np.float64)
        core.check_source(data)                              # raises before anything is touched
        if not self.confirm_overwrite():
            return
        self.st.put("source", data)
        d = self.cell["data"]
        d.clear()
        d.update(name=name, file=fname, path=path, size=int(data.shape[1]),
                 pow2=bool(is_pow2(data.shape[1])))
        self.changed()
        msg = "\n" + text + "\nSource image: %s (%d x %d)" % (name, data.shape[1], data.shape[0])
        if not is_pow2(data.shape[1]):
            msg += ("\n!!! Warning: side length %d is not a power of 2; the Hanning FT in step 2 "
                    "will refuse it. Crop the image to 256/512/1024/2048 first." % data.shape[1])
        self.log(msg)
        self._show(data)
        self.refresh_results()

    def open_file(self):
        path = filedialog.askopenfilename(
            parent=self.win, title="Open image",
            filetypes=[("Images", "*.dm3 *.dm4 *.tif *.tiff *.png *.jpg *.jpeg *.bmp *.npy"),
                       ("All files", "*.*")])
        if not path:
            raise Cancelled()
        data = core.load_array(path)
        base = os.path.basename(path)
        self._install(data, os.path.splitext(base)[0], base, path, "Opened %s" % path)

    def synth(self):
        img = core.synthetic_image()
        self._install(img, "Synthetic scan (flags)", "Synthetic scan (flags)", "",
                      "Synthetic image created: lattice period 16 px, true flags in +-4 px range.")

    def result_lines(self):
        d = self.cell["data"]
        if "file" not in d:
            return ["No image loaded yet."]
        return ["Loaded image: %s   (%d x %d px)" % (d["file"], d["size"], d["size"])]

    def downloads(self):
        if not self.st.has("source"):
            return []
        return [("Download Loaded Image",
                 lambda: download_array(self.win, self.st.get("source"), self.name))]

    def validate(self):
        return None if self.st.has("source") else "Open an image first (or use the synthetic test image)."

    def finalize(self):
        self.cell["label"] = "Image loaded\n" + _short(self.name)


# ==========================================================================
# STEP 2  -  Hanning FT
# ==========================================================================
class FFTWin(StepWindow):
    TITLE = "Hanning Fourier transform (hFT)"
    WHAT = ("Multiplies the image by a smooth 2-D Hanning window and computes its Fourier "
            "transform. The window removes the cross-shaped artefact caused by the image "
            "edges. Scanning instabilities appear as vertical streaks through every spot "
            "except the central one.")

    def build_controls(self, f):
        ttk.Button(f, text="Compute Hanning FT",
                   command=lambda: self.run(self.compute)).pack(anchor="w", padx=2)
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="The image loaded in step 1 is transformed as a whole. Look at the result: "
                       "you should see bright lattice spots, each with a vertical streak.").pack(
            anchor="w", pady=6)

    def on_open(self):
        fft = self.st.get("fft")
        if fft is not None:
            self._show_fft(fft)
        else:
            self.docs["src"] = ViewDoc(self.st.get("source"), self.name + "  (STEM image)")
            self.viewer.show_doc(self.docs["src"])

    def _show_fft(self, fft):
        self.docs["fft"] = ViewDoc(fft, self.name + "_HFT", is_fft=True)
        self.viewer.show_doc(self.docs["fft"])

    def compute(self):
        src = self.st.get("source")
        fft = core.hanning_fft_array(src, None)
        if fft.shape != src.shape:
            raise DMError("FFT size differs from the source image.")
        if not self.confirm_overwrite():
            return
        self.st.put("fft", fft)
        self.cell["data"].update(shape=[int(fft.shape[0]), int(fft.shape[1])])
        self.changed()
        self.log("\nHanning FT computed (%d x %d)." % (fft.shape[1], fft.shape[0]))
        self._show_fft(fft)
        self.refresh_results()

    def result_lines(self):
        if not self.st.has("fft"):
            return ["No hFT computed yet."]
        n = self.cell["data"].get("shape", [0, 0])
        return ["HFT image: %s_HFT   (%d x %d, complex)" % (self.name, n[1], n[0])]

    def downloads(self):
        if not self.st.has("fft"):
            return []
        return [("Download HFT Image", lambda: download_array(
            self.win, self.st.get("fft"), self.name + "_HFT", ("npy", "tif", "png", "csv")))]

    def validate(self):
        return None if self.st.has("fft") else "Click 'Compute Hanning FT' first."

    def finalize(self):
        self.cell["label"] = "hFT computed"


# ==========================================================================
# STEP 3  -  measure a diffraction spot  (one popup per spot)
# ==========================================================================
class SpotWin(StepWindow):
    TITLE = "Measure two diffraction spots"
    WHAT = ("Measures the exact position (distance from the centre and angle) of a spot by "
            "fitting a Gaussian to the 5 pixels around its brightest pixel. These vectors "
            "(alpha, beta) link the phase of each streak to the row shifts (paper Eqs. 10-11).")

    USE_ROI = True            # the box around the spot is drawn in the viewer

    def prepare(self):
        self.k = 1 if self.slot == "spot1" else 2
        self.sub = "₀" if self.k == 1 else "₁"
        self.v_radio = tk.IntVar(value=1)

    def build_controls(self, f):
        ttk.Radiobutton(f, text="Phase %d (%s spot)" % (self.k, "first" if self.k == 1 else "second"),
                        value=1, variable=self.v_radio).pack(anchor="w", padx=20)
        ttk.Button(f, text="Measure spot from ROI",
                   command=lambda: self.run(self.measure)).pack(anchor="w", pady=4)
        self.lbl_m = ttk.Label(f, text="", foreground="gray")
        self.lbl_m.pack(anchor="w")
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="Drag a box (~N/10 px) around ONE bright spot (not the central one). "
                       "Choose spots that are not collinear with the centre and whose vertical streaks "
                       "do not overlap other streaks: spot 1 and spot 2 must differ.").pack(anchor="w", pady=4)
        self._update_lbl()

    def _update_lbl(self):
        d = self.cell["data"]
        if "radius" in d:
            self.lbl_m.config(text="Phase %d: measured." % self.k, foreground=COL["ok"])
        else:
            self.lbl_m.config(text="Phase %d: not measured yet" % self.k, foreground="gray")

    def on_open(self):
        F = self.st.get("fft")
        sy, sx = F.shape
        d = self.cell["data"]
        doc = ViewDoc(F, "%s_HFT  -  box around spot %d" % (self.name, self.k), is_fft=True)
        roi = d.get("view_roi") or d.get("roi")
        doc.selection = tuple(int(v) for v in roi) if roi else core.default_fft_roi(sy, sx)
        self.docs["fft"] = doc
        self.viewer.show_doc(doc)

    def roi_check(self, doc, sel):                           # original _chk_spot
        fy, fx = doc.data.shape
        n10 = max(8, fx // 10)
        if sel is None:
            return "bad", ("No ROI: draw a box (~%dx%d px) around ONE bright spot, "
                           "not the central one." % (n10, n10))
        t, l, b, r = sel
        h, w = b - t, r - l
        if l <= fx / 2 <= r and t <= fy / 2 <= b:
            return "bad", "The box contains the central (0,0) peak. Move it onto an off-centre spot."
        if w < 5 or h < 5:
            return "bad", "Box too small (%dx%d). Make it at least 8x8 px around the spot." % (w, h)
        if w > fx // 4 or h > fy // 4:
            return "warn", ("Box %dx%d is large (> N/4): it may contain more than one spot. "
                            "Keep exactly ONE spot inside." % (w, h))
        return "ok", "OK: %dx%d px. Make sure exactly ONE spot (not the centre) is inside." % (w, h)

    def measure(self):
        doc = self.docs["fft"]
        F, sel = doc.data, doc.selection
        fy, fx = F.shape
        res = core.measure_spot(F, sel, fx, fy)
        if not self.confirm_overwrite():
            return
        d = self.cell["data"]
        d.update(radius=res["radius"], angle=res["angle"], periodicity=res["periodicity"],
                 alpha=res["alpha"], beta=res["beta"], roi=list(res["roi"]))
        text = ""
        if sel is None:
            text += ("\n!!! No ROI on the FFT: the whole FFT is searched and the brightest "
                     "pixel will be the central peak. Draw a box around ONE spot instead.")
        t, l, b, r = res["roi"]
        text += "\nROI used on the FFT: columns %d-%d, rows %d-%d (%d x %d px)" % (l, r, t, b, r - l, b - t)
        text += core.spot_log(self.k, res["radius"], res["angle"], res["periodicity"])
        self.changed()
        self.log(text)
        self._update_lbl()
        self.refresh_results()

    def result_lines(self):
        d = self.cell["data"]
        if "radius" not in d:
            return ["(α%s, β%s) = not measured yet" % (self.sub, self.sub)]
        return ["(α%s, β%s) = (%.2f, %.2f)" % (self.sub, self.sub, d["alpha"], d["beta"]),
                "Phase %d: distance %s px, angle %s deg, period %s px" % (
                    self.k, fmt(d["radius"]), fmt(d["angle"] / math.pi * 180), fmt(d["periodicity"]))]

    def save_view_state(self):
        sel = self.docs["fft"].selection
        self.cell["data"]["view_roi"] = list(sel) if sel else None

    def validate(self):
        return None if "radius" in self.cell["data"] else \
            "Draw a box around a spot and click 'Measure spot from ROI' first."

    def finalize(self):
        d = self.cell["data"]
        self.cell["label"] = "(α%s, β%s) =\n(%.2f, %.2f)" % (self.sub, self.sub, d["alpha"], d["beta"])


# ==========================================================================
# STEP 4  -  phase map from the streak of a spot
# ==========================================================================
class PhaseWin(StepWindow):
    TITLE = "Generate phase maps from the streaks"
    WHAT = ("Isolates the vertical streak of a spot with a narrow vertical strip, moves the spot "
            "to the origin (periodic wrap-around), inverse-transforms and takes the phase "
            "(paper Eqs. 8-10). The phase of each row is proportional to that row's "
            "displacement, so the map should have horizontal stripes: constant along each row.")

    def prepare(self):
        self.k = 1 if self.slot == "phase1" else 2
        self.v_h = tk.StringVar(value=str(self.cell["data"].get("h", 3)))
        self.v_show = tk.StringVar(value="phase")
        self.v_radio = tk.IntVar(value=1)

    def build_controls(self, f):
        ttk.Radiobutton(f, text="Phase %d (%s spot)" % (self.k, "first" if self.k == 1 else "second"),
                        value=1, variable=self.v_radio).pack(anchor="w", padx=20)
        r = ttk.Frame(f)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Half-size of box width h (strip = 2h px):").pack(side="left")
        ttk.Entry(r, textvariable=self.v_h, width=5).pack(side="left", padx=4)
        ttk.Button(f, text="Generate phase map",
                   command=lambda: self.run(self.generate)).pack(anchor="w", pady=6)
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="Paper: 6 px strip -> h = 3 (CoPt example: 8 px -> h = 4). Wider strips describe "
                       "the streak better but may touch neighbouring streaks. Uses the spot measured "
                       "for phase %d in step 3." % self.k).pack(anchor="w")
        # image toggle above the viewer
        h = self.viewer.header
        ttk.Label(h, text="Show:").pack(side="left")
        ttk.Radiobutton(h, text="Phase %d map" % self.k, value="phase", variable=self.v_show,
                        command=self._update_view).pack(side="left", padx=8)
        ttk.Radiobutton(h, text="Isolated streak image", value="streak", variable=self.v_show,
                        command=self._update_view).pack(side="left", padx=8)

    def on_open(self):
        self._make_docs()
        self._update_view()

    def _make_docs(self):
        ph, sk = self.st.get("phase_%d" % self.k), self.st.get("streak_%d" % self.k)
        self.docs = {}
        if ph is not None and sk is not None:
            self.docs["phase"] = ViewDoc(ph, "Phase map using phase %d" % self.k)
            self.docs["streak"] = ViewDoc(sk, "Streak %d (isolated, moved to the origin)" % self.k,
                                          is_fft=True)

    def _update_view(self):
        d = self.docs.get(self.v_show.get())
        if d is None:
            self.viewer.show_doc(None, "No phase map yet\n\nSet h and click 'Generate phase map'")
        else:
            self.viewer.show_doc(d)

    def generate(self):
        F = self.st.get("fft")
        spot = self.st.cells["spot%d" % self.k]["data"]
        sy, sx = F.shape
        box = self._int(self.v_h, "Half-size of box width")
        cropped, phase = core.generate_phase_map(F, spot["radius"], spot["angle"], box, sx, sy)
        if not self.confirm_overwrite():
            return
        self.st.put("streak_%d" % self.k, cropped)
        self.st.put("phase_%d" % self.k, phase)
        self.cell["data"].update(h=box)
        self.changed()
        self.log("\nPhase map generated (phase %d, strip width %d px)." % (self.k, 2 * box))
        self._make_docs()
        self.v_show.set("phase")
        self._update_view()
        self.refresh_results()

    def result_lines(self):
        if not self.st.has("phase_%d" % self.k):
            return ["No phase map generated yet."]
        n = self.st.get("phase_%d" % self.k).shape
        return ["Isolated streak Image: isolated_streak_%d   (%d x %d, complex)" % (self.k, n[1], n[0]),
                "Phase %d Image: phase_%d   (%d x %d)" % (self.k, self.k, n[1], n[0])]

    def downloads(self):
        if not self.st.has("phase_%d" % self.k):
            return []
        k = self.k
        return [("Download Isolated Streak Image", lambda: download_array(
                    self.win, self.st.get("streak_%d" % k), "%s_isolated_streak_%d" % (self.name, k),
                    ("npy", "tif", "png", "csv"))),
                ("Download Phase %d Image" % k, lambda: download_array(
                    self.win, self.st.get("phase_%d" % k), "%s_phase_%d" % (self.name, k)))]

    def validate(self):
        return None if self.st.has("phase_%d" % self.k) else "Click 'Generate phase map' first."

    def finalize(self):
        self.cell["label"] = "h = %s" % self.cell["data"].get("h", "?")


# ==========================================================================
# STEP 5  -  clean the phase map (5a plane, 5b 2*Pi jumps)
# ==========================================================================
class CleanWin(StepWindow):
    TITLE = "Clean the phase maps"
    WHAT = ("Two clean-ups are needed (paper step 3). (a) A sub-pixel error in the spot position "
            "adds a linear gradient (tilted plane) to the phase: it is fitted in a ROI and "
            "subtracted. (b) Afterwards the phase is no longer limited to +-pi; remaining "
            "wrap-around jumps are removed by adding/subtracting 2*pi.")
    USE_ROI = True

    def prepare(self):
        self.k = 1 if self.slot == "clean1" else 2
        d = self.cell["data"]
        self.v_threshold = tk.StringVar(value=str(d.get("threshold", "-3.14")))
        self.v_top = tk.StringVar(value=str(d.get("insp_top", "")))
        self.v_bot = tk.StringVar(value=str(d.get("insp_bot", "")))
        self.v_cols = tk.StringVar(value=str(d.get("insp_cols", "20")))
        cur = self.st.get("clean_%d" % self.k)
        self.work = cur if cur is not None else self.st.get("phase_%d" % self.k).copy()
        self.pm_name = "Phase map using phase %d" % self.k
        self._insp_patch = None

    # ------------------------------------------------------------ controls
    def build_controls(self, f):
        ttk.Label(f, text="Phase map %d (from step 4)" % self.k,
                  foreground="gray").pack(anchor="w", pady=(0, 4))
        r = ttk.Frame(f)
        r.pack(fill="x", pady=4)
        ttk.Button(r, text="5a  Subtract plane from ROI",
                   command=lambda: self.run(self.plane)).pack(side="left")
        ttk.Button(r, text="Reset to raw phase map",
                   command=lambda: self.run(self.reset_map)).pack(side="left", padx=12)

        a = ttk.LabelFrame(f, text="5b  Remove remaining 2*Pi jumps  (inspect -> suggest -> apply)")
        a.pack(fill="x", pady=6)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=4, pady=(4, 0))
        ttk.Label(r, text="Rows to inspect:   Top").pack(side="left")
        ttk.Entry(r, textvariable=self.v_top, width=6).pack(side="left", padx=(2, 8))
        ttk.Label(r, text="Bottom").pack(side="left")
        ttk.Entry(r, textvariable=self.v_bot, width=6).pack(side="left", padx=2)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="Columns: the").pack(side="left")
        ttk.Entry(r, textvariable=self.v_cols, width=5).pack(side="left", padx=4)
        ttk.Label(r, text="central columns").pack(side="left")
        ttk.Label(a, foreground="gray", wraplength=WRAP - 60, justify="left",
                  text="Top / Bottom blank = rows of the ROI on this phase map. Type the rows you "
                       "will correct in step 6 (e.g. 100 and 410) to check all of them. Rows "
                       "without a clear phase (no lattice) are ignored.").pack(anchor="w", padx=4, pady=(0, 4))

        ttk.Button(a, text="5b-1  Inspect the phase map (is 5b needed?)",
                   command=lambda: self.run(self.inspect_clicked)).pack(anchor="w", padx=4, pady=(2, 0))
        self.lbl_insp = ttk.Label(a, text="Not inspected yet.", foreground="gray",
                                  wraplength=WRAP - 60, justify="left")
        self.lbl_insp.pack(anchor="w", padx=4, pady=(2, 6))
        ttk.Button(a, text="5b-2  Suggest the threshold",
                   command=lambda: self.run(self.suggest_clicked)).pack(anchor="w", padx=4)
        self.lbl_sugg = ttk.Label(a, text="-", foreground="gray",
                                  wraplength=WRAP - 60, justify="left")
        self.lbl_sugg.pack(anchor="w", padx=4, pady=(2, 6))
        r = ttk.Frame(a)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="If |phase| > threshold:").pack(side="left")
        ttk.Entry(r, textvariable=self.v_threshold, width=8).pack(side="left", padx=4)
        ttk.Button(r, text="5b-3  Add / subtract 2*Pi",
                   command=lambda: self.run(self.apply2pi)).pack(side="left", padx=4)
        ttk.Label(a, foreground="gray", wraplength=WRAP - 60, justify="left",
                  text="Negative threshold: every value BELOW it gets +2*Pi.  Positive threshold: "
                       "every value ABOVE it gets -2*Pi (the sign of the number decides, not "
                       "|phase|). After 5b-3 the map is inspected again automatically: repeat "
                       "5b-1 ... 5b-3 until the verdict says OK.").pack(anchor="w", padx=4, pady=(2, 4))

    def on_open(self):
        d = self.cell["data"]
        sy, sx = self.work.shape
        doc = ViewDoc(self.work, self.pm_name, is_fft=False)
        roi = d.get("view_roi") or d.get("roi")
        doc.selection = tuple(int(v) for v in roi) if roi else core.default_phase_roi(sy, sx)
        self.vdoc = doc
        self.docs["map"] = doc
        self.viewer.show_doc(doc)

    def roi_check(self, doc, sel):                           # original _chk_plane
        n = doc.data.shape[1]
        if sel is None:
            return "bad", "Draw a ROI on the phase map, inside the lattice area and free of colour jumps."
        t, l, b, r = sel
        h, w = b - t, r - l
        if w < 16 or h < 16:
            return "bad", "ROI %dx%d is too small for a plane fit (min 16x16, aim >= %dx%d)." % (
                w, h, n // 8, n // 8)
        if w < n // 8 or h < n // 8:
            return "warn", "ROI %dx%d is small; aim for >= %dx%d if the lattice allows." % (
                w, h, n // 8, n // 8)
        return "ok", "OK: %dx%d px. Check that it contains no abrupt colour jump." % (w, h)

    def commit_work(self, new):
        self.work = new
        self.st.put("clean_%d" % self.k, new)
        self.vdoc.data = new
        self.viewer.refresh(self.vdoc)
        self.changed()
        self.refresh_results()

    # ------------------------------------------------------------ 5a / reset
    def plane(self):
        sel = self.vdoc.selection
        if sel is None:
            raise DMError("Draw a ROI on the phase map first (see the status line under the image).")
        new = core.subtract_plane(self.work, sel)
        if not self.confirm_overwrite():
            return
        self.cell["data"]["roi"] = list(sel)
        self.cell["data"]["plane_done"] = True
        self.commit_work(new)
        self.log("\nPlane subtracted from '%s'. If colour jumps remain, use 5b." % self.pm_name)
        self.insp_reset("The map was changed by 5a - click 5b-1 to inspect it.")

    def reset_map(self):
        if not self.confirm_overwrite():
            return
        self.cell["data"]["plane_done"] = False
        self.commit_work(self.st.get("phase_%d" % self.k).copy())
        self.log("\nMap reset to the raw phase map of step 4.")
        self.insp_reset("The map was reset - do 5a again.")

    # ------------------------------------------------------------ 5b assistant
    def _insp_region(self, pm):
        """Rows / columns that are judged -> (top, bot, c0, c1, where the rows come from)."""
        sy, sx = pm.data.shape
        ts, bs = self.v_top.get().strip(), self.v_bot.get().strip()
        if ts == "" and bs == "":
            if pm.selection is not None:
                top, _l, bot, _r = pm.selection
                src = "ROI rows of this phase map"
            else:
                top, bot = sy // 3, 2 * sy // 3
                src = "central third (this map has no ROI)"
        else:
            top = 0 if ts == "" else self._int(self.v_top, "Top row")
            bot = sy if bs == "" else self._int(self.v_bot, "Bottom row")
            src = "rows typed in the Top / Bottom boxes"
        top, bot = max(0, min(sy, top)), max(0, min(sy, bot))
        if bot - top < core.INSP_MIN_ROWS:
            raise DMError("Rows to inspect: Bottom must be at least %d rows below Top." % core.INSP_MIN_ROWS)
        cw = max(4, min(sx, self._int(self.v_cols, "Central columns")))
        c0 = max(0, sx // 2 - cw // 2)
        c1 = min(sx, c0 + cw)
        return top, bot, c0, c1, src

    def _box_clear(self):
        p, self._insp_patch = self._insp_patch, None
        if p is not None:
            try:
                p.remove()
            except Exception:
                pass

    def _box_draw(self, top, bot, c0, c1):
        """Dashed cyan box in the viewer = the region that was judged."""
        self._box_clear()
        v = self.viewer
        try:
            xl, yl = v.ax.get_xlim(), v.ax.get_ylim()
            self._insp_patch = v.ax.add_patch(Rectangle((c0, top), c1 - c0, bot - top,
                                                        fill=False, ec="cyan", lw=1.3, ls="--"))
            v.ax.set_xlim(xl)
            v.ax.set_ylim(yl)
            v.canvas.draw_idle()
        except Exception:
            self._insp_patch = None

    @staticmethod
    def _set(lbl, text, level):
        lbl.config(text=text, foreground=COL[level])

    def insp_reset(self, text):
        self._box_clear()
        self._set(self.lbl_insp, text, "info")
        self._set(self.lbl_sugg, "-", "info")
        try:
            self.viewer.canvas.draw_idle()
        except Exception:
            pass

    def _insp_texts(self, name, res):
        """-> (verdict level, verdict text, suggestion level, suggestion text)"""
        reg = "rows %d-%d, columns %d-%d" % (res["top"], res["bot"], res["c0"], res["c1"])
        why = res["reason"]
        if why == "few_rows":
            return ("bad",
                    "CANNOT JUDGE '%s': only %d of the %d inspected rows (%s) have a clear phase "
                    "along the row. Type Top / Bottom so that only lattice rows are inspected, and "
                    "make sure 5a was done (once) with a good ROI."
                    % (name, res["n_rel"], res["n_rows"], reg),
                    "info", "No threshold can be suggested.")
        note = ""
        if res["n_rel"] < 0.5 * res["n_rows"]:
            note = ("\nNote: only %d of %d inspected rows have a clear phase (the others are noise / "
                    "no lattice) and are ignored. Narrow Top / Bottom to lattice rows for a safer "
                    "verdict." % (res["n_rel"], res["n_rows"]))
        if why == "clean":
            return ("ok",
                    "OK - 5b is NOT needed for '%s'. In %s no row is split by a 2*Pi jump and no "
                    "two neighbouring rows differ by more than pi (%d rows judged, their phases "
                    "span %.2f rad). You can move forward: press 'Complete task'.%s"
                    % (name, reg, res["n_rel"], res["span"], note),
                    "ok", "No threshold needed - leave the box as it is.")
        if why == "isolated":
            return ("ok",
                    "OK - 5b cannot improve '%s' any more. %d isolated problem(s) remain at row(s) "
                    "%s (%s; %d rows judged). Moving the 2*Pi cut does not remove them (single noisy "
                    "rows). If those rows lie inside the rows you will correct, leave them out of "
                    "the step-6 ROI. You can move forward.%s"
                    % (name, res["cur_bad"], core.fmt_rows(res["rows_now"]), reg, res["n_rel"], note),
                    "ok", "No threshold needed.")
        if why == "unfixable":
            return ("bad",
                    "5b CANNOT FIX THIS ('%s'): %d problem(s) at row(s) %s (%s) and no threshold "
                    "reduces them. The row phases do not form a tidy band (they use %.1f rad of the "
                    "full circle). Typical causes: rows without lattice are inside Top / Bottom, 5a "
                    "was not done (once) with a good ROI, or the spot / strip width of steps 3-4 is "
                    "poor. Narrow Top / Bottom to lattice rows first.%s"
                    % (name, res["cur_bad"], core.fmt_rows(res["rows_now"]), reg, res["arc"], note),
                    "bad", "No threshold can fix this - see the verdict above.")
        t = res["threshold"]                                  # why == "fix"
        side = ("Negative value: every value BELOW %+.2f gets +2*Pi." % t if t < 0 else
                "Positive value: every value ABOVE %+.2f gets -2*Pi." % t)
        residual = ""
        if res["best_bad"] > res["tol"]:
            residual = (" About %d problem(s) are predicted to remain (row(s) %s): apply it, then "
                        "inspect again." % (res["best_bad"], core.fmt_rows(res["rows_after"])))
        elif res["best_bad"] > 0:
            residual = (" %d isolated problem(s) are predicted to remain (row(s) %s)."
                        % (res["best_bad"], core.fmt_rows(res["rows_after"])))
        return ("warn",
                "5b IS NEEDED for '%s': in %s, %d row(s) are split by a 2*Pi jump and %d of %d "
                "neighbouring-row pairs jump by more than pi (%d rows judged). Click 5b-2 to get "
                "the exact threshold.%s" % (name, reg, res["n_split"], res["n_jump"],
                                             res["n_pair"], res["n_rel"], note),
                "warn",
                "Suggested threshold:  %+.2f   (already written into the box below). %s Any value "
                "from %+.2f to %+.2f gives the same result; the centre of that range is suggested. "
                "Problems: %d now -> %d after 5b-3.%s  Now click 5b-3."
                % (t, side, res["t_lo"], res["t_hi"], res["cur_bad"], res["best_bad"], residual))

    def _insp_log(self, name, res, tag):
        t = ("\n[%s] Inspection of '%s': rows %d-%d (%d), columns %d-%d (%d)   [rows from: %s]"
             % (tag, name, res["top"], res["bot"], res["n_rows"], res["c0"], res["c1"],
                res["c1"] - res["c0"], res["src"]))
        if res["reason"] == "few_rows":
            t += "\n    only %d row(s) with a clear phase - cannot judge." % res["n_rel"]
        else:
            t += ("\n    clear rows: %d of %d | split rows: %d | neighbour jumps > pi: %d of %d pairs "
                  "| row phases span %.2f rad"
                  % (res["n_rel"], res["n_rows"], res["n_split"], res["n_jump"], res["n_pair"], res["span"]))
            if res["status"] == "fix":
                t += ("\n    -> 5b needed. Best threshold %+.2f (any value %+.2f ... %+.2f): "
                      "problems %d -> %d"
                      % (res["threshold"], res["t_lo"], res["t_hi"], res["cur_bad"], res["best_bad"]))
            elif res["status"] == "ok":
                t += "\n    -> OK, 5b not needed (problems left: %d)." % res["cur_bad"]
            else:
                t += "\n    -> 5b cannot fix this (problems: %d)." % res["cur_bad"]
        self.log(t)

    def _do_inspect(self, tag, suggest):
        top, bot, c0, c1, src = self._insp_region(self.vdoc)
        res = core.inspect_phase_map(self.work, top, bot, c0, c1)
        res.update(top=top, bot=bot, c0=c0, c1=c1, src=src)
        self._box_draw(top, bot, c0, c1)
        vlevel, vtext, slevel, stext = self._insp_texts(self.pm_name, res)
        self._set(self.lbl_insp, vtext, vlevel)
        if suggest:
            if res["status"] == "fix":
                self.v_threshold.set("%.2f" % res["threshold"])
            self._set(self.lbl_sugg, stext, slevel)
        else:
            hint = {"fix": "Not asked yet - click 5b-2.", "ok": "No threshold needed.",
                    "bad": "No threshold can fix this."}[res["status"]]
            self._set(self.lbl_sugg, hint, "info")
        self._insp_log(self.pm_name, res, tag)
        self.refresh_log()
        return res

    def inspect_clicked(self):
        self._do_inspect("5b-1", False)

    def suggest_clicked(self):
        self._do_inspect("5b-2", True)

    def apply2pi(self):
        thr = self._float(self.v_threshold, "Threshold")        # validate before touching the map
        top, bot, c0, c1, _src = self._insp_region(self.vdoc)
        pre = core.inspect_phase_map(self.work, top, bot, c0, c1)
        if pre["status"] == "ok":
            if not messagebox.askyesno(
                    "5b-3", "The inspection says '%s' needs NO 5b (no 2*Pi jumps left).\n"
                            "Applying 5b with threshold %s anyway can create new jumps.\n\n"
                            "Apply it anyway?" % (self.pm_name, fmt(thr)), parent=self.win):
                return
        elif pre["status"] == "fix":
            post = core.inspect_phase_map(core.phase_threshold_op(self.work, thr), top, bot, c0, c1)
            if post["status"] != "bad" and post["cur_bad"] > pre["best_bad"]:
                if not messagebox.askyesno(
                        "5b-3", "With threshold %s about %d problem(s) would remain in the inspected "
                                "rows; the suggested threshold %+.2f would leave %d.\n\n"
                                "Apply %s anyway?" % (fmt(thr), post["cur_bad"], pre["threshold"],
                                                      pre["best_bad"], fmt(thr)), parent=self.win):
                    return
        new = core.correct_phase(self.work, thr)
        if not self.confirm_overwrite():
            return
        self.cell["data"]["threshold"] = fmt(thr)
        self.commit_work(new)
        self.log("\n2*Pi correction applied to '%s' (threshold %s)." % (self.pm_name, fmt(thr)))
        self._do_inspect("5b-3, inspected again after applying", False)

    # ------------------------------------------------------------ results
    def result_lines(self):
        if not self.cell["data"].get("plane_done"):
            return ["Clean Phase map %d: not cleaned yet (do 5a)" % self.k]
        n = self.work.shape
        return ["Clean Phase map %d: Phase_%d_clean   (%d x %d)" % (self.k, self.k, n[1], n[0]),
                "Clean Phase map %d csv: Phase_%d_clean.csv" % (self.k, self.k)]

    def downloads(self):
        if not self.cell["data"].get("plane_done"):
            return []
        k = self.k
        stem = "%s_Phase_%d_clean" % (self.name, k)
        return [("Download Phase %d Clean Image" % k,
                 lambda: download_array(self.win, self.work, stem, ("tif", "npy", "png"))),
                ("Download Phase %d Clean CSV" % k,
                 lambda: download_array(self.win, self.work, stem, ("csv",)))]

    def save_view_state(self):
        d = self.cell["data"]
        sel = self.vdoc.selection
        d["view_roi"] = list(sel) if sel else None
        d["threshold"] = self.v_threshold.get()
        d["insp_top"], d["insp_bot"], d["insp_cols"] = (self.v_top.get(), self.v_bot.get(),
                                                        self.v_cols.get())

    def validate(self):
        if not self.cell["data"].get("plane_done"):
            return "Click '5a  Subtract plane from ROI' first (5b is only needed if jumps remain)."
        return None

    def finalize(self):
        self.cell["label"] = "phase %d map cleaned" % self.k


# ==========================================================================
# STEP 6 / 7  -  correct flags / skips   (shared code)
# ==========================================================================
class _RowShiftWin(StepWindow):
    USE_ROI = True
    OUT = ""                  # array name of the result
    VEC = ""                  # array name of the per-row displacement
    KIND = ""                 # "Flags" / "Skips"
    VIEWS = []                # [(key, radio text)]

    def prepare(self):
        self.v_show = tk.StringVar(value="stem")

    def build_controls(self, f):
        self.build_main_button(f)
        h = self.viewer.header
        ttk.Label(h, text="Show:").pack(side="left")
        for key, text in self.VIEWS:
            ttk.Radiobutton(h, text=text, value=key, variable=self.v_show,
                            command=self._update_view).pack(side="left", padx=8)

    def build_main_button(self, f):
        raise NotImplementedError

    def _make_docs(self):
        src = self.st.get("source")
        d = self.cell["data"]
        old = self.docs.get("stem")
        self.docs = {"stem": old if old is not None else ViewDoc(
            src, self.name + "  (STEM image: the ROI is read from here)")}
        if old is None:
            roi = d.get("view_roi") or d.get("roi") or self.default_roi()
            self.docs["stem"].selection = tuple(int(v) for v in roi) if roi else None
        self.add_other_docs()

    def default_roi(self):
        return None

    def add_other_docs(self):
        pass

    def on_open(self):
        self._make_docs()
        self.v_show.set("out" if self.st.has(self.OUT) else "stem")
        self._update_view()

    def _update_view(self):
        d = self.docs.get(self.v_show.get())
        if d is None:
            self.viewer.show_doc(None, "Not available yet")
        else:
            self.viewer.show_doc(d)

    def roi_check(self, doc, sel):                           # original _chk_rows (choice = average)
        if doc is not self.docs.get("stem"):
            return "info", ""
        n = self.sizes[1]
        extra = self.extra_roi_note(sel)
        if sel is None:
            return "info", ("No ROI: all rows are corrected and all columns are averaged. Use a ROI "
                            "if part of the image has no lattice (edge columns have diverging phase)."
                            + extra)
        t, l, b, r = sel
        h, w = b - t, r - l
        if w < 2:
            return "warn", "ROI only %d px wide: 'Average selection' needs several columns (~20)." % w
        if w > n // 2:
            return "warn", ("ROI is %d px wide: very wide ROIs include edge regions where the "
                            "phase diverges. ~20 px around the centre is typical." % w + extra)
        return "ok", ("OK: rows %d-%d will be corrected (rows outside get no shift); "
                      "columns %d-%d feed the displacement." % (t, b, l, r) + extra)

    def extra_roi_note(self, sel):
        return ""

    def plates(self):
        st = self.st
        s1, s2 = st.cells["spot1"]["data"], st.cells["spot2"]["data"]
        pm1, pm2 = st.get("clean_1"), st.get("clean_2")
        sy, sx = self.sizes
        return core.flag_skip_plates(pm1, pm2, (s1["radius"], s1["angle"]),
                                     (s2["radius"], s2["angle"]), sx, sy)

    def save_view_state(self):
        sel = self.docs["stem"].selection
        self.cell["data"]["view_roi"] = list(sel) if sel else None

    def downloads(self):
        if not self.st.has(self.OUT):
            return []
        return [("Download %s Image" % self.OUT_NAME, lambda: download_array(
                    self.win, self.st.get(self.OUT), "%s_%s_Image" % (self.name, self.OUT_NAME))),
                ("Download Distortion Map CSV", self.dl_csv)]

    def dl_csv(self):
        vec = self.st.get(self.VEC)
        if vec is None:
            return
        download_table(self.win, "row,%s_px" % self.KIND.lower(),
                       [np.arange(len(vec)), vec], "%s_%s_distortion_map" % (self.name, self.KIND))

    def validate(self):
        if not self.st.has(self.OUT):
            return "Click the correction button first."
        return None


class FlagWin(_RowShiftWin):
    TITLE = "Correct flags (horizontal row shifts)"
    WHAT = ("Converts the phase maps into one horizontal displacement (flag) per image "
            "row and shifts every row back with the Fourier shift theorem (paper Eq. 13). The "
            "2-D map is reduced to one value per row either from the central column of the "
            "ROI or by averaging all ROI columns. Result image: 'Unflagged'.")
    OUT, VEC, KIND, OUT_NAME = "unflagged", "flag_vec", "Flags", "Unflagged"
    VIEWS = [("stem", "STEM image (ROI)"), ("out", "Unflagged image")]

    def build_main_button(self, f):
        ttk.Button(f, text="Correct flags", command=lambda: self.run(self.correct)).pack(
            anchor="w", padx=2, pady=4)
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="Method: 2 phases (both cleaned phase maps give the distortion map), one value "
                       "per row = AVERAGE of the ROI columns. Optional: draw a ROI on the STEM image "
                       "(use the 'STEM image' view): rows = rows that contain lattice, columns = "
                       "~20 central columns. No ROI = all rows and columns.").pack(anchor="w", pady=4)

    def add_other_docs(self):
        out = self.st.get("unflagged")
        if out is not None:
            self.docs["out"] = ViewDoc(out, "Unflagged")

    def correct(self):
        src = self.st.get("source")
        sy, sx = src.shape
        flags, _skips = self.plates()
        sel = self.docs["stem"].selection
        vec, text = core.displacement_per_row(flags, 2, sel, sx, sy, "Flags")
        unfl = core.unshifted(src, vec)
        if not self.confirm_overwrite():
            return
        self.st.put("unflagged", unfl)
        self.st.put("flag_vec", vec)
        self.cell["data"]["roi"] = list(sel) if sel else None
        self.changed()
        self.log(text)
        self._make_docs()
        self.v_show.set("out")
        self._update_view()
        self.refresh_results()

    def result_lines(self):
        if not self.st.has("unflagged"):
            return ["Unflagged Image: not computed yet"]
        return ["Unflagged Image: %s_Unflagged_Image" % self.name]

    def finalize(self):
        self.cell["label"] = "Flags corrected"


class SkipWin(_RowShiftWin):
    TITLE = "Correct skips (vertical row shifts)"
    WHAT = ("Skips are vertical row displacements. Each row's true vertical position b + "
            "delta_y is known; the image is re-sampled onto the regular grid by linear "
            "interpolation (paper Eq. 14), starting from the 'Unflagged' image. Rows never "
            "scanned are filled with the average of their neighbours. Information lost by "
            "skips cannot be recovered and a slight smoothing may appear.")
    OUT, VEC, KIND, OUT_NAME = "unskipped", "skip_vec", "Skips", "Unskipped"
    VIEWS = [("stem", "STEM image (ROI)"), ("unfl", "Unflagged image"), ("out", "Unskipped image")]

    def build_main_button(self, f):
        ttk.Button(f, text="Correct Skips", command=lambda: self.run(self.correct)).pack(
            anchor="w", padx=2, pady=4)
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="Starts from the 'Unflagged' image of step 6 and uses the same two phase maps "
                       "(2-phase method, average of the ROI columns). The ROI starts as the one you "
                       "used in step 6 - keep it the same.").pack(anchor="w", pady=4)

    def default_roi(self):
        return self.st.cells["flag"]["data"].get("roi")

    def extra_roi_note(self, sel):
        r6 = self.st.cells["flag"]["data"].get("roi")
        cur = list(sel) if sel else None
        if cur != (list(r6) if r6 else None):
            return "\n!! This ROI differs from the one used in step 6 (should be the same)."
        return ""

    def add_other_docs(self):
        unfl = self.st.get("unflagged")
        if unfl is not None:
            self.docs["unfl"] = ViewDoc(unfl, "Unflagged (input)")
        out = self.st.get("unskipped")
        if out is not None:
            self.docs["out"] = ViewDoc(out, "Unskipped")

    def correct(self):
        unfl = self.st.get("unflagged")
        if unfl is None:
            raise DMError("The 'Unflagged' image of step 6 is missing.")
        sy, sx = unfl.shape
        _flags, skips = self.plates()
        sel = self.docs["stem"].selection
        vec, text = core.displacement_per_row(skips, 2, sel, sx, sy, "Skips")
        unskipped = core.correct_skips(unfl, vec)
        if not self.confirm_overwrite():
            return
        self.st.put("unskipped", unskipped)
        self.st.put("skip_vec", vec)
        self.cell["data"]["roi"] = list(sel) if sel else None
        self.changed()
        self.log(text + "\nDone: 'Unskipped' is the fully restored image.")
        self._make_docs()
        self.v_show.set("out")
        self._update_view()
        self.refresh_results()

    def result_lines(self):
        if not self.st.has("unskipped"):
            return ["Unskipped Image: not computed yet"]
        return ["Unskipped Image: %s_Unskipped_Image" % self.name]

    def finalize(self):
        self.cell["label"] = "Skips corrected"


# ==========================================================================
# STEP 8  -  line profiles / hFT of the corrected image
# ==========================================================================
class HftWin(StepWindow):
    TITLE = "Optional: line profiles (check the result)"
    WHAT = ("Live profiles let you verify the correction: compare a profile through the streaks "
            "of the hFT before and after correction (paper Fig. 3g) - streak peaks should "
            "vanish. A profile of the image shows the intensity along any line.")

    def prepare(self):
        flag = self.slot == "hft_flag"
        self.corr_key = "unflagged" if flag else "unskipped"
        self.cname = "Unflagged" if flag else "Unskipped"
        d = self.cell["data"]
        self.v_top = tk.StringVar(value=str(d.get("lp_top", "20")))
        self.v_size = tk.StringVar(value=str(d.get("lp_size", "40")))
        self.v_width = tk.StringVar(value=str(d.get("lp_width", "10")))
        self.v_prof = tk.StringVar(value=str(d.get("prof_width", "20")))
        self.v_base = tk.StringVar(value="corr")

    def build_controls(self, f):
        a = ttk.LabelFrame(f, text="Profile of the Hanning FT of the displayed image")
        a.pack(fill="x", pady=3)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=4, pady=4)
        for lbl, var in (("Top %", self.v_top), ("Width %", self.v_size), ("Width (pixel)", self.v_width)):
            ttk.Label(r, text=lbl).pack(side="left")
            ttk.Entry(r, textvariable=var, width=5).pack(side="left", padx=(2, 8))
        ttk.Button(a, text="Profile from H-FT",
                   command=lambda: self.run(self.profile_ft)).pack(anchor="w", padx=4, pady=4)
        b = ttk.LabelFrame(f, text="Profile of the displayed image")
        b.pack(fill="x", pady=3)
        r = ttk.Frame(b)
        r.pack(fill="x", padx=4, pady=4)
        ttk.Label(r, text="Width (pixel)").pack(side="left")
        ttk.Entry(r, textvariable=self.v_prof, width=5).pack(side="left", padx=4)
        ttk.Button(b, text="Profile from Image",
                   command=lambda: self.run(self.profile_img)).pack(anchor="w", padx=4, pady=4)
        ttk.Label(f, foreground="gray", wraplength=WRAP - 30, justify="left",
                  text="'Profile from H-FT' draws a horizontal line over the hFT amplitude (Top % = "
                       "vertical position, 0 = top; Width % = line length as % of the image width; "
                       "Width (pixel) = averaging thickness). 'Profile from Image' draws a vertical "
                       "line through the image. Move a line with the RIGHT mouse button; the profile "
                       "plot updates live. Use the selector above the image to examine the corrected "
                       "image or the original STEM image (before / after comparison).").pack(anchor="w", pady=4)
        h = self.viewer.header
        ttk.Label(h, text="Image to examine:").pack(side="left")
        ttk.Radiobutton(h, text="%s image (after correction)" % self.cname, value="corr",
                        variable=self.v_base, command=self._show_hft).pack(side="left", padx=8)
        ttk.Radiobutton(h, text="Original STEM image (before)", value="orig",
                        variable=self.v_base, command=self._show_hft).pack(side="left", padx=8)

    def on_open(self):
        if not self.st.has(self.slot):                       # hFT of the corrected image
            corr = self.st.get(self.corr_key)
            hft = core.hanning_fft_array(corr, None)
            self.st.put(self.slot, hft)
            self.changed()
            self.log("\nHanning FT of '%s' computed (%d x %d)." % (self.cname, hft.shape[1], hft.shape[0]))
            self.autosave()
        self._show_hft()

    def _doc(self, which):
        base = self.v_base.get()
        key = (base, which)
        if key not in self.docs:
            if base == "corr":
                img, fft, nm = self.st.get(self.corr_key), self.st.get(self.slot), self.cname
            else:
                img, fft, nm = self.st.get("source"), self.st.get("fft"), "STEM (original)"
            if which == "hft":
                self.docs[key] = ViewDoc(fft, "Hanning FT of %s image" % nm, is_fft=True)
            else:
                self.docs[key] = ViewDoc(img, "%s image" % nm)
        return self.docs[key]

    def _show_hft(self):
        self.viewer.show_doc(self._doc("hft"))

    def profile_ft(self):
        doc = self._doc("hft")
        lp_size = self._int(self.v_size, "Width %")
        lp_top = self._int(self.v_top, "Top %")
        lp_width = self._int(self.v_width, "Width (Pixel)")
        sx = doc.data.shape[1]
        doc.new_live_profile(self.viewer, sx * (1 - lp_size / 100) / 2, lp_top / 100 * sx,
                             sx * (1 + lp_size / 100) / 2, lp_top / 100 * sx, lp_width, self.win)

    def profile_img(self):
        doc = self._doc("img")
        width = self._int(self.v_prof, "Width (Pixel)")
        sy, sx = doc.data.shape
        doc.new_live_profile(self.viewer, sx / 2, 0, sx / 2, sy, width, self.win)

    def result_lines(self):
        if not self.st.has(self.slot):
            return ["HFT of %s Image: not computed yet" % self.cname]
        n = self.st.get(self.slot).shape
        return ["HFT of %s Image: HFT_%s   (%d x %d, complex)" % (self.cname, self.cname, n[1], n[0])]

    def downloads(self):
        if not self.st.has(self.slot):
            return []
        return [("Download HFT of %s Image" % self.cname, lambda: download_array(
            self.win, self.st.get(self.slot), "%s_HFT_%s" % (self.name, self.cname),
            ("npy", "tif", "png", "csv")))]

    def save_view_state(self):
        d = self.cell["data"]
        d.update(lp_top=self.v_top.get(), lp_size=self.v_size.get(), lp_width=self.v_width.get(),
                 prof_width=self.v_prof.get())

    def validate(self):
        return None if self.st.has(self.slot) else "The hFT has not been computed."

    def finalize(self):
        self.cell["label"] = "hFT of %s\ncomputed" % self.cname


WINDOWS = {"load": LoadWin, "fft": FFTWin, "spot1": SpotWin, "spot2": SpotWin,
           "phase1": PhaseWin, "phase2": PhaseWin, "clean1": CleanWin, "clean2": CleanWin,
           "flag": FlagWin, "skip": SkipWin, "hft_flag": HftWin, "hft_skip": HftWin}


##############################################################################
# SECTION 5 - MAIN WINDOW (THE TABLE)   (was flag_workbench.py)
##############################################################################
#
# Flag / skip correction workbench  (table + popups + saved projects)
# ===================================================================
# Table-based GUI around the flag / skip correction of STEM images
# (N. Braidy et al., Ultramicroscopy 118 (2012) 67-76).
#
#   * one table ROW = one experiment (own image, own parameters)
#   * one table CELL (button) = one step of the workflow
#         double-click          open the step in a full-screen window
#         click + Delete        remove the work of that button (and what depends on it)
#         white / green / orange / red = not started / done / incomplete / error
#   * everything is saved automatically in a project folder and is there again
#     the next time the program starts.
#
# Numerics:  fc_core.py        (your original functions, unchanged)
# Storage:   fc_project.py
# Windows:   wb_steps.py, wb_widgets.py
#
##############################################################################

COLORS = {DONE: "#8fd694", ERROR: "#ff8f8f", INCOMPLETE: "#ffc266", EMPTY: "#ffffff"}
SELECT = "#1a5fb4"
HEADER_BG = "#9a9a9a"


def default_project_dir():
    return os.path.join(os.path.expanduser("~"), "Documents", "FlagCorrectionProjects", "Default")


def read_config():
    try:
        with open(os.path.join(app_data_dir(), "config.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def write_config(cfg):
    try:
        with open(os.path.join(app_data_dir(), "config.json"), "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
    except Exception:
        pass


# ==========================================================================
class App:
    def __init__(self, root):
        self.root = root
        root.title("Flag / skip correction workbench")
        try:
            root.state("zoomed")
        except tk.TclError:
            root.geometry("1500x800")
        style = ttk.Style()
        style.configure("Big.TButton", font=("Segoe UI", 14), padding=(26, 10))

        self.project = None
        self.sel = None                      # (row id, slot or None)
        self.btns = {}                       # (row id, slot) -> Label
        self.rowlbls = {}                    # row id -> (number label, note label)

        self._build_menu()
        self._build_toolbar()
        self._build_table_area()
        self._build_statusbar()

        root.bind("<Delete>", self.on_delete)
        root.protocol("WM_DELETE_WINDOW", self.on_quit)

        path = read_config().get("last_project") or default_project_dir()
        self.open_project(path, startup=True)

    # ------------------------------------------------------------------ layout
    def _build_menu(self):
        m = tk.Menu(self.root)
        fm = tk.Menu(m, tearoff=0)
        fm.add_command(label="New project...", command=self.new_project)
        fm.add_command(label="Open project...", command=self.open_project_dialog)
        fm.add_command(label="Save now", command=self.save_now)
        fm.add_command(label="Show project folder", command=self.show_folder)
        fm.add_separator()
        fm.add_command(label="Quit", command=self.on_quit)
        m.add_cascade(label="File", menu=fm)
        hm = tk.Menu(m, tearoff=0)
        hm.add_command(label="How it works", command=self.show_help)
        m.add_cascade(label="Help", menu=hm)
        self.root.config(menu=m)

    def _build_toolbar(self):
        bar = ttk.Frame(self.root)
        bar.pack(side="top", fill="x", padx=6, pady=4)
        ttk.Button(bar, text="+ Add row", command=self.add_row).pack(side="left", padx=2)
        ttk.Button(bar, text="Duplicate selected row", command=self.duplicate_row).pack(side="left", padx=2)
        ttk.Button(bar, text="Delete selected row", command=self.delete_row).pack(side="left", padx=2)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)
        for text, st in (("not started", EMPTY), ("done", DONE), ("incomplete", INCOMPLETE), ("error", ERROR)):
            tk.Label(bar, text=" %s " % text, bg=COLORS[st], relief="solid", bd=1).pack(side="left", padx=3)
        self.lbl_project = ttk.Label(bar, text="", foreground="gray")
        self.lbl_project.pack(side="right", padx=6)

    def _build_table_area(self):
        wrap = ttk.Frame(self.root)
        wrap.pack(fill="both", expand=True, padx=6, pady=2)
        self.canvas = tk.Canvas(wrap, bg="white", highlightthickness=0)
        vs = ttk.Scrollbar(wrap, orient="vertical", command=self.canvas.yview)
        hs = ttk.Scrollbar(wrap, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        hs.pack(side="bottom", fill="x")
        vs.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.table = tk.Frame(self.canvas, bg="black")
        self.canvas.create_window((0, 0), window=self.table, anchor="nw")
        self.table.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")

    def _build_statusbar(self):
        self.status = tk.StringVar(value="")
        bar = ttk.Frame(self.root)
        bar.pack(side="bottom", fill="x")
        ttk.Label(bar, textvariable=self.status, foreground="#444444").pack(side="left", padx=8, pady=3)
        ttk.Label(bar, foreground="gray",
                  text="Double-click = open step   |   click + Delete = remove its work   |   "
                       "a step unlocks when the step(s) before it are green").pack(side="right", padx=8)

    def set_status(self, text):
        self.status.set(text)

    # ------------------------------------------------------------------ table
    def row_by_id(self, rid):
        for r in self.project.rows:
            if r.id == rid:
                return r
        return None

    def rebuild_table(self):
        for w in self.table.winfo_children():
            w.destroy()
        self.btns.clear()
        self.rowlbls.clear()
        for c, text in enumerate(["Sr.No"] + fp.STEP_HEADERS):
            tk.Label(self.table, text=text, bg=HEADER_BG, fg="black", font=("Segoe UI", 13),
                     justify="center", wraplength=190).grid(row=0, column=c, sticky="nsew",
                                                            padx=1, pady=1, ipadx=8, ipady=12)
        by_step = {}
        for key, step, _t, _d in fp.SLOTS:
            by_step.setdefault(step, []).append(key)
        for r, row in enumerate(self.project.rows, start=1):
            self._build_row(r, row, by_step)
        self.table.columnconfigure(0, minsize=90)
        for c in range(1, 9):
            self.table.columnconfigure(c, minsize=200)

    def _build_row(self, r, row, by_step):
        f = tk.Frame(self.table, bg="white")
        f.grid(row=r, column=0, sticky="nsew", padx=1, pady=1)
        inner = tk.Frame(f, bg="white")
        inner.pack(expand=True, padx=4, pady=4)
        num = tk.Label(inner, text=str(r), bg="white", font=("Segoe UI", 18))
        num.pack()
        note = tk.Label(inner, text="", bg="white", fg="#666666", font=("Segoe UI", 8), wraplength=80)
        note.pack()
        self.rowlbls[row.id] = (num, note)
        for w in (f, inner, num, note):
            w.bind("<Button-1>", lambda e, rid=row.id: self.select(rid, None))
            w.bind("<Double-Button-1>", lambda e, rid=row.id: self.edit_note(rid))
        self.refresh_row_label(row)

        for step in range(1, 9):
            cf = tk.Frame(self.table, bg="white")
            cf.grid(row=r, column=step, sticky="nsew", padx=1, pady=1)
            box = tk.Frame(cf, bg="white")
            box.pack(expand=True, padx=8, pady=8)
            for slot in by_step[step]:
                lb = tk.Label(box, width=19, height=3, relief="raised", bd=3, wraplength=160,
                              font=("Segoe UI", 10), cursor="hand2", highlightthickness=3,
                              highlightbackground="white", highlightcolor="white")
                lb.pack(pady=3)
                lb.bind("<Button-1>", lambda e, rid=row.id, s=slot: self.select(rid, s))
                lb.bind("<Double-Button-1>", lambda e, rid=row.id, s=slot: self.open_cell(rid, s))
                lb.bind("<Button-3>", lambda e, rid=row.id, s=slot: self.context_menu(e, rid, s))
                self.btns[(row.id, slot)] = lb
                self.refresh_cell(row, slot)

    def refresh_row_label(self, row):
        num, note = self.rowlbls[row.id]
        idx = self.project.rows.index(row) + 1
        num.config(text=str(idx))
        txt = row.note or row.source_name()
        note.config(text=txt[:40])
        selected = self.sel is not None and self.sel[0] == row.id
        num.config(fg=SELECT if selected else "black")

    def refresh_cell(self, row, slot):
        lb = self.btns.get((row.id, slot))
        if lb is None:
            return
        cell = row.cells[slot]
        st = cell["status"]
        default = fp.DEFAULT_TEXT[slot]
        if st == DONE:
            text = self.done_text(slot, cell)
        elif st == ERROR:
            text = default + "\n(error - double-click)"
        elif st == INCOMPLETE:
            text = default + "\n(incomplete)"
        else:
            text = default
        unlocked = self.project.is_unlocked(row, slot)
        fg = "black" if (unlocked or st != EMPTY) else "#9a9a9a"
        selected = self.sel == (row.id, slot)
        lb.config(text=text, bg=COLORS[st], fg=fg,
                  highlightbackground=SELECT if selected else "white",
                  highlightcolor=SELECT if selected else "white")

    @staticmethod
    def done_text(slot, cell):
        """Text of a green button. Step 5 also shows the ROI rows used for the plane fit (5a)."""
        text = cell["label"] or "Done"
        if slot in ("clean1", "clean2"):
            roi = cell["data"].get("roi")                    # (top, left, bottom, right)
            if roi:
                text = "Phase %s map cleaned; Top=%d, Bottom=%d" % (slot[-1], int(roi[0]), int(roi[2]))
        return text

    def refresh_all(self):
        for row in self.project.rows:
            self.refresh_row_label(row)
            for _k, slot in enumerate(fp.SLOT_KEYS):
                self.refresh_cell(row, slot)

    # ------------------------------------------------------------------ selection / actions
    def select(self, rid, slot):
        old = self.sel
        self.sel = (rid, slot)
        for s in (old, self.sel):
            if s is None:
                continue
            row = self.row_by_id(s[0])
            if row is None:
                continue
            self.refresh_row_label(row)
            if s[1]:
                self.refresh_cell(row, s[1])
        self.root.focus_set()                 # so that the Delete key reaches the main window

    def context_menu(self, event, rid, slot):
        self.select(rid, slot)
        m = tk.Menu(self.root, tearoff=0)
        m.add_command(label="Open", command=lambda: self.open_cell(rid, slot))
        m.add_command(label="Delete work of this button", command=self.on_delete)
        try:
            m.tk_popup(event.x_root, event.y_root)
        finally:
            m.grab_release()

    def open_cell(self, rid, slot):
        row = self.row_by_id(rid)
        if row is None:
            return
        unmet = self.project.unmet(row, slot)
        if unmet:
            messagebox.showinfo(
                "Not available yet",
                "Complete (green) first:\n\n   " + "\n   ".join(fp.SLOT_NAME[k] for k in unmet),
                parent=self.root)
            return
        if row.status(slot) == EMPTY:
            row.cells[slot]["status"] = INCOMPLETE          # opened but not completed (yet)
            self.refresh_cell(row, slot)
            self.root.update_idletasks()
        try:
            WINDOWS[slot](self, row, slot)
        except Exception as e:                              # noqa
            log_exception()
            for w in self.root.winfo_children():
                if isinstance(w, tk.Toplevel):
                    try:
                        w.destroy()
                    except Exception:
                        pass
            row.cells[slot]["status"] = ERROR
            row.cells[slot]["error"] = str(e)
            messagebox.showerror("Error", "The window could not be opened:\n%s\n\n"
                                          "Details: %s" % (e, os.path.join(app_data_dir(), "error.log")),
                                 parent=self.root)
            self.popup_closed(row)

    def popup_closed(self, row):
        try:
            self.project.save(release=True)
            self.set_status("Saved to " + self.project.path)
        except Exception as e:                              # noqa
            log_exception()
            messagebox.showerror("Save", "The project could not be saved:\n%s" % e, parent=self.root)
        self.refresh_all()
        self.root.focus_set()
        gc.collect()                                        # free the arrays of the closed window

    def on_delete(self, event=None):
        if self.sel is None or self.sel[1] is None:
            return
        row = self.row_by_id(self.sel[0])
        slot = self.sel[1]
        if row is None:
            return
        ds = self.project.nonempty_downstream(row, slot)
        if row.status(slot) == EMPTY and not ds:
            return
        msg = "Remove the work of\n\n   %s\n" % fp.SLOT_NAME[slot]
        if ds:
            msg += "\nand everything that was built on it:\n\n   " + "\n   ".join(
                fp.SLOT_NAME[k] for k in ds) + "\n"
        msg += "\nThis cannot be undone. Continue?"
        if not messagebox.askyesno("Delete work", msg, parent=self.root):
            return
        self.project.delete_work(row, slot)
        self._save_and_refresh("Deleted: " + fp.SLOT_NAME[slot])

    def _save_and_refresh(self, text=""):
        try:
            self.project.save(release=True)
        except Exception as e:                              # noqa
            log_exception()
            messagebox.showerror("Save", "The project could not be saved:\n%s" % e, parent=self.root)
        self.refresh_all()
        if text:
            self.set_status(text)

    # ------------------------------------------------------------------ rows
    def add_row(self):
        row = self.project.add_row()
        self._save_and_refresh("Row added.")
        self.rebuild_table()
        self.select(row.id, None)
        self.canvas.update_idletasks()
        self.canvas.yview_moveto(1.0)

    def _selected_row(self):
        if self.sel is None:
            messagebox.showinfo("Select a row", "Click a button (or the Sr.No) of a row first.",
                                parent=self.root)
            return None
        return self.row_by_id(self.sel[0])

    def duplicate_row(self):
        row = self._selected_row()
        if row is None:
            return
        try:
            new = self.project.duplicate_row(row)
        except Exception as e:                              # noqa
            log_exception()
            messagebox.showerror("Duplicate", "Could not duplicate the row:\n%s" % e, parent=self.root)
            return
        self.project.save(release=True)
        self.rebuild_table()
        self.select(new.id, None)
        self.set_status("Row duplicated. Select a button of the copy and press Delete to redo "
                        "that step (and the following ones) with other parameters.")

    def delete_row(self):
        row = self._selected_row()
        if row is None:
            return
        idx = self.project.rows.index(row) + 1
        if not messagebox.askyesno("Delete row", "Delete row %d with ALL its results?\n\n"
                                                 "This cannot be undone." % idx, parent=self.root):
            return
        self.sel = None
        self.project.delete_row(row)
        self.rebuild_table()
        self.set_status("Row %d deleted." % idx)

    def edit_note(self, rid):
        row = self.row_by_id(rid)
        if row is None:
            return
        txt = simpledialog.askstring("Row note", "Short note for this experiment\n"
                                                 "(parameters, sample, ...):",
                                     initialvalue=row.note, parent=self.root)
        if txt is None:
            return
        row.note = txt.strip()
        self._save_and_refresh()

    # ------------------------------------------------------------------ projects
    def open_project(self, path, startup=False):
        try:
            prj = Project.open_or_create(path)
        except Exception as e:                              # noqa
            log_exception()
            messagebox.showerror("Project", "Could not open the project folder:\n%s\n\n%s" % (path, e),
                                 parent=self.root)
            if startup:
                prj = Project.open_or_create(os.path.join(default_project_dir() + "_recovered"))
            else:
                return
        self.project = prj
        self.sel = None
        write_config({"last_project": prj.path})
        self.lbl_project.config(text="Project: " + prj.path)
        self.root.title("Flag / skip correction workbench  -  " + prj.path)
        self.rebuild_table()
        self.set_status("Project opened: " + prj.path)

    def open_project_dialog(self):
        path = filedialog.askdirectory(parent=self.root, title="Open a project folder",
                                       initialdir=os.path.dirname(self.project.path))
        if not path:
            return
        if not Project.exists(path):
            if not messagebox.askyesno("Project", "This folder contains no project yet.\n"
                                                  "Create a new project in it?", parent=self.root):
                return
        self.project.save()
        self.open_project(path)

    def new_project(self):
        path = filedialog.askdirectory(parent=self.root, title="Choose (or create) an empty folder "
                                                               "for the new project",
                                       initialdir=os.path.dirname(self.project.path))
        if not path:
            return
        if Project.exists(path):
            if not messagebox.askyesno("Project", "A project already exists in this folder. Open it?",
                                       parent=self.root):
                return
        self.project.save()
        self.open_project(path)

    def save_now(self):
        self._save_and_refresh("Saved to " + self.project.path)

    def show_folder(self):
        try:
            os.startfile(self.project.path)                  # Windows
        except Exception:
            messagebox.showinfo("Project folder", self.project.path, parent=self.root)

    def show_help(self):
        messagebox.showinfo(
            "How it works",
            "ROWS are experiments (own image, own parameters). Add rows with '+ Add row'.\n\n"
            "Each button is one step. Double-click it to open the step in a full-screen window; "
            "'Complete task' (or the window's close button) saves your work.\n\n"
            "white = not started, orange = opened but not completed, green = done, red = error.\n\n"
            "Click a button and press Delete to remove its work (and the work that depends on it).\n\n"
            "A step unlocks when the step(s) before it are green. Everything is saved "
            "automatically in the project folder:\n" + self.project.path, parent=self.root)

    def on_quit(self):
        try:
            self.project.save()
        except Exception:                                   # noqa
            log_exception()
        self.root.destroy()


# ==========================================================================
def main():
    if sys.platform == "win32":                              # sharp text on high-DPI screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:                                        # noqa
        log_exception()
        raise
