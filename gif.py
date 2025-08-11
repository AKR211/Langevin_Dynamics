def fig2img(fig):
    from PIL import Image
    import io
    buf = io.BytesIO()
    fig.savefig(buf)
    buf.seek(0)
    return buf

def save_gif_PIL(outfile, files, fps=5, loop=0):
    from PIL import Image
    import os
    imgs = [Image.open(os.path.join('temp',file)) for file in files]
    imgs[0].save(fp=outfile, format='GIF', append_images=imgs[1:], save_all=True, duration=int(1000/fps), loop=loop)
    for file in files:
        os.remove(os.path.join('temp', file))
    os.rmdir('temp')