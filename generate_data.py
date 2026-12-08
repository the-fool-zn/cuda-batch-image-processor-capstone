import os
import numpy as np
os.makedirs("data", exist_ok=True)
for i in range(200):
    img = np.random.randint(0, 256, (256,256), dtype=np.uint8)
    img[80:180, 80:180] = 200
    with open(f"data/img_{i:03d}.pgm","wb") as f:
        f.write(b"P5\n256 256\n255\n")
        f.write(img.tobytes())
print("Generated 200 images")
