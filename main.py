import argparse
import os
import time
from io import BytesIO

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
from PIL import Image

from preprocess import preprocess_image
from vectorize_smooth import image_to_contours
from stitchgen_mixed import generate_stitch_paths
from pyembroidery import EmbPattern, STITCH, COLOR_CHANGE, write_pes

def run_pipeline(img_path, settings):
    # 1) reduce colors
    _, reduced_img, _ = preprocess_image(img_path, n_colors=6)

    # 2) contours via regular Canny
    buf = BytesIO()
    reduced_img.save(buf, format='PNG')
    buf.seek(0)
    img_np, contours = image_to_contours(
        buf,
        blur_ksize=int(settings['blur_ksize']),
        thresh1=int(settings['thresh1']),
        thresh2=int(settings['thresh2'])
    )

    # 3) prep for stitchgen
    contour_data = [{
        'color': list(col),
        'contours': [cnt.squeeze().tolist() for cnt in cnts]
    } for col, cnts in contours]

    # 4) generate stitches
    stitches = generate_stitch_paths(
        contour_data,
        spacing=2.0,
        width=None,
        use_satin=not settings['no_satin'],
        use_zigzag=not settings['no_zigzag'],
        use_outline=not settings['no_outline']
    )

    h, w = img_np.shape[:2]
    return reduced_img, (w, h), contours, stitches

def save_pes(stitch_paths, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pat = EmbPattern()
    last = None
    for col, path in stitch_paths:
        if col != last:
            pat.add_command(COLOR_CHANGE)
            last = col
        for x, y in path:
            pat.add_stitch_absolute(STITCH, x, y)
    pat.end()
    write_pes(pat, out_path)
    print(f"✅ Saved PES to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Input image (PNG/JPG)")
    parser.add_argument("--output-dir", "-o", default="output", help="Where to save PES")
    args = parser.parse_args()

    # GUI state
    settings = {
        'blur_ksize': 5,
        'thresh1': 50,
        'thresh2': 150,
        'no_satin': False,
        'no_zigzag': False,
        'no_outline': False
    }

    # initial draw
    reduced_img, (W, H), contours, stitches = run_pipeline(args.file, settings)

    # set up figure + axes
    fig, (ax_red, ax_vec, ax_stitch) = plt.subplots(1, 3, figsize=(15, 5))
    for ax in (ax_red, ax_vec, ax_stitch):
        ax.axis('off')

    # Panel 1: Reduced image
    img_artist = ax_red.imshow(reduced_img)
    ax_red.set_title("Reduced")

    # Panel 2: Contours only
    ax_vec.set_xlim(0, W); ax_vec.set_ylim(H, 0)
    ax_vec.set_title("Contours")
    vec_lines = []
    for col, cnts in contours:
        for cnt in cnts:
            ln, = ax_vec.plot(cnt.squeeze()[:,0], cnt.squeeze()[:,1], 'k-', lw=1)
            vec_lines.append(ln)

    # Panel 3: Stitches only
    ax_stitch.set_xlim(0, W); ax_stitch.set_ylim(H, 0)
    ax_stitch.set_title("Stitches")
    stitch_lines = []
    for col, path in stitches:
        xs, ys = zip(*path)
        hexc = "#{:02x}{:02x}{:02x}".format(*col)
        ln, = ax_stitch.plot(xs, ys, '-', color=hexc, lw=1)
        stitch_lines.append(ln)

    plt.subplots_adjust(bottom=0.30)

    # ─── Sliders ────────────────────────────────────────────────────────────
    axc = 'lightgoldenrodyellow'
    s_blur = Slider(plt.axes([0.15, 0.20, 0.65, 0.03], facecolor=axc),
                    'Blur ksize', 3, 31, valinit=settings['blur_ksize'], valstep=2)
    s_th1  = Slider(plt.axes([0.15, 0.15, 0.65, 0.03], facecolor=axc),
                    'Thresh1',    0, 255, valinit=settings['thresh1'],    valstep=1)
    s_th2  = Slider(plt.axes([0.15, 0.10, 0.65, 0.03], facecolor=axc),
                    'Thresh2',    0, 255, valinit=settings['thresh2'],    valstep=1)

    # ─── Checkboxes ─────────────────────────────────────────────────────────
    cb = CheckButtons(plt.axes([0.02, 0.35, 0.1, 0.2], facecolor=axc),
                      ['no_satin','no_zigzag','no_outline'],
                      [settings['no_satin'], settings['no_zigzag'], settings['no_outline']])

    # ─── Debounce/update-on-release ────────────────────────────────────────
    dirty, last_t = False, time.time()
    def mark_dirty(val=None):
        nonlocal dirty
        dirty = True

    for sl in (s_blur, s_th1, s_th2):
        sl.on_changed(mark_dirty)
    cb.on_clicked(lambda lbl: (settings.__setitem__(lbl, not settings[lbl]), mark_dirty()))

    def on_release(evt):
        nonlocal dirty, last_t
        if dirty and (time.time() - last_t) > 0.1:
            # update settings
            settings['blur_ksize'] = int(s_blur.val)
            settings['thresh1']    = int(s_th1.val)
            settings['thresh2']    = int(s_th2.val)

            # rerun pipeline
            reduced_img, (W, H), contours, stitches = run_pipeline(args.file, settings)

            # update reduced image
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
            dirty, last_t = False, time.time()

    fig.canvas.mpl_connect('button_release_event', on_release)

    # ─── Save PES button ────────────────────────────────────────────────────
    btn = Button(plt.axes([0.85, 0.02, 0.1, 0.04], facecolor=axc),
                 'Save PES', color=axc, hovercolor='0.95')
    btn.on_clicked(lambda ev: save_pes(
        run_pipeline(args.file, settings)[3],
        os.path.join(args.output_dir, 'interactive_output.pes')
    ))

    plt.show()

if __name__ == '__main__':
    main()
