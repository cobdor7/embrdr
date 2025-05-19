import argparse
import os
import time
from io import BytesIO

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
from PIL import Image

from preprocess import preprocess_image
from vectorize_improved import image_to_contours_improved as image_to_contours
from stitchgen_mixed import generate_stitch_paths
from pyembroidery import EmbPattern, STITCH, COLOR_CHANGE, write_pes

# ─── Pipeline runner ─────────────────────────────────────────────────────────
def run_pipeline(img_path, settings):
    # 1) color reduction
    _, reduced_img, _ = preprocess_image(
        img_path,
        n_colors=int(settings['colors'])
    )

    # 2) vectorization
    buf = BytesIO()
    reduced_img.save(buf, format='PNG')
    buf.seek(0)
    img_np, contours_by_color = image_to_contours(
        buf,
        simplify_ratio=settings['simplify_ratio'],
        union_simplify=settings['union_simplify'],
        min_area=settings['min_area'],
        morph_ksize=int(settings['morph_ksize'])
    )

    # 3) stitch generation
    contour_data = [{
        'color': list(col),
        'contours': [cnt.squeeze().tolist() for cnt in cnts]
    } for col, cnts in contours_by_color]

    stitches = generate_stitch_paths(
        contour_data,
        spacing=settings['spacing'],
        width=settings['width'],
        use_satin=not settings['no_satin'],
        use_zigzag=not settings['no_zigzag'],
        use_outline=not settings['no_outline']
    )

    h, w = img_np.shape[:2]
    return reduced_img, (w, h), contours_by_color, stitches


# ─── PES saver ────────────────────────────────────────────────────────────────
def save_pes(stitch_paths, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pattern = EmbPattern()
    last_color = None
    for color, path in stitch_paths:
        if color != last_color:
            pattern.add_command(COLOR_CHANGE)
            last_color = color
        for x, y in path:
            pattern.add_stitch_absolute(STITCH, x, y)
    pattern.end()
    write_pes(pattern, out_path)
    print(f"✅ Saved PES to {out_path}")


# ─── Main interactive GUI ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Input image (PNG/JPG)")
    parser.add_argument("--output-dir", "-o", default="output", help="Where to save PES")
    args = parser.parse_args()

    # initial settings
    settings = {
        'colors': 6,
        'simplify_ratio': 0.003,
        'union_simplify': 2.0,
        'min_area': 100,
        'morph_ksize': 5,
        'spacing': 2.0,
        'width': None,
        'no_satin': False,
        'no_zigzag': False,
        'no_outline': False
    }

    # first render
    reduced_img, (W, H), contours, stitches = run_pipeline(args.file, settings)

    # figure + axes
    fig, (ax_red, ax_vec, ax_stitch) = plt.subplots(1, 3, figsize=(15, 5))
    for ax in (ax_red, ax_vec, ax_stitch):
        ax.axis('off')

    # Panel 1: reduced image
    img_artist = ax_red.imshow(reduced_img)
    ax_red.set_title("Reduced")

    # Panel 2: contours only
    ax_vec.set_xlim(0, W)
    ax_vec.set_ylim(H, 0)
    ax_vec.set_title("Contours")
    vec_lines = []
    for col, cnts in contours:
        for cnt in cnts:
            ln, = ax_vec.plot(cnt.squeeze()[:,0], cnt.squeeze()[:,1], 'k-', lw=1)
            vec_lines.append(ln)

    # Panel 3: stitches only
    ax_stitch.set_xlim(0, W)
    ax_stitch.set_ylim(H, 0)
    ax_stitch.set_title("Stitches")
    stitch_lines = []
    for col, path in stitches:
        xs, ys = zip(*path)
        hexc = "#{:02x}{:02x}{:02x}".format(*col)
        ln, = ax_stitch.plot(xs, ys, '-', color=hexc, lw=1)
        stitch_lines.append(ln)

    plt.subplots_adjust(bottom=0.35)

    # ─── UI controls ───────────────────────────────────────────────────────────
    axc = 'lightgoldenrodyellow'
    slider_defs = {
        'colors':      ([0.15, 0.25, 0.65, 0.03], 'Colors',        2,   12,   settings['colors'], 1),
        'simplify_ratio': ([0.15, 0.20, 0.65, 0.03], 'Simplify',      0.0, 0.02, settings['simplify_ratio'], None),
        'union_simplify': ([0.15, 0.15, 0.65, 0.03], 'Union simp',    0.0, 10.0, settings['union_simplify'], None),
        'min_area':    ([0.15, 0.10, 0.65, 0.03], 'Min Area',      0,   500,  settings['min_area'],   None),
        'morph_ksize': ([0.15, 0.05, 0.65, 0.03], 'Morph ksize',   1,   21,   settings['morph_ksize'], 2),
        'spacing':     ([0.15, 0.00, 0.65, 0.03], 'Spacing',       0.5, 10.0, settings['spacing'],    None),
    }
    sliders = {}
    for key, (pos, name, lo, hi, val, step) in slider_defs.items():
        axs = plt.axes(pos, facecolor=axc)
        sliders[key] = Slider(axs, name, lo, hi, valinit=val, valstep=step)

    cb_ax = plt.axes([0.02, 0.35, 0.1, 0.2], facecolor=axc)
    checks = CheckButtons(cb_ax,
                          ['no_satin','no_zigzag','no_outline'],
                          [settings['no_satin'], settings['no_zigzag'], settings['no_outline']])

    # ─── debounce logic ────────────────────────────────────────────────────────
    dirty = False
    last_t = time.time()
    def mark_dirty(val):
        nonlocal dirty
        dirty = True

    for s in sliders.values():
        s.on_changed(mark_dirty)
    checks.on_clicked(lambda lbl: (settings.__setitem__(lbl, not settings[lbl]), mark_dirty(None)))

    def on_release(event):
        nonlocal dirty, last_t
        # only on mouse release, and throttle
        if dirty and (time.time() - last_t) > 0.1:
            # pull slider values
            settings['colors']        = int(sliders['colors'].val)
            settings['simplify_ratio']= sliders['simplify_ratio'].val
            settings['union_simplify']= sliders['union_simplify'].val
            settings['min_area']      = sliders['min_area'].val
            settings['morph_ksize']   = sliders['morph_ksize'].val
            settings['spacing']       = sliders['spacing'].val
            settings['width']         = None  # you can expose width if you like

            # rerun pipeline
            reduced_img, (W, H), contours, stitches = run_pipeline(args.file, settings)

            # update reduced
            img_artist.set_data(reduced_img)

            # redraw contours
            for ln in vec_lines: ln.remove()
            vec_lines.clear()
            ax_vec.set_xlim(0, W); ax_vec.set_ylim(H, 0)
            for col, cnts in contours:
                for cnt in cnts:
                    ln, = ax_vec.plot(cnt.squeeze()[:,0], cnt.squeeze()[:,1], 'k-', lw=1)
                    vec_lines.append(ln)

            # redraw stitches
            for ln in stitch_lines: ln.remove()
            stitch_lines.clear()
            ax_stitch.set_xlim(0, W); ax_stitch.set_ylim(H, 0)
            for col, path in stitches:
                xs, ys = zip(*path)
                hexc = "#{:02x}{:02x}{:02x}".format(*col)
                ln, = ax_stitch.plot(xs, ys, '-', color=hexc, lw=1)
                stitch_lines.append(ln)

            fig.canvas.draw_idle()
            dirty = False
            last_t = time.time()

    fig.canvas.mpl_connect('button_release_event', on_release)

    # ─── Save button ───────────────────────────────────────────────────────────
    btn_ax = plt.axes([0.85, 0.02, 0.1, 0.04], facecolor=axc)
    btn = Button(btn_ax, 'Save PES', color=axc, hovercolor='0.975')
    btn.on_clicked(lambda ev: save_pes(
        run_pipeline(args.file, settings)[3],  # stitches
        os.path.join(args.output_dir, 'interactive_output.pes')
    ))

    plt.show()


if __name__ == '__main__':
    main()
