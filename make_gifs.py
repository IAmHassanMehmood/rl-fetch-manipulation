import imageio.v2 as imageio
from PIL import Image

for name in ["reach", "pick"]:
    reader = imageio.get_reader(f"videos/{name}.mp4")
    frames = []
    for i, frame in enumerate(reader):
        if i % 3 == 0:  # keep every 3rd frame
            img = Image.fromarray(frame).resize((240, 240), Image.BILINEAR)
            frames.append(img)
    reader.close()
    frames[0].save(
        f"videos/{name}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,  # ms per frame (~12 fps)
        loop=0,
        optimize=True,
    )
    print(f"videos/{name}.gif | {len(frames)} frames")
