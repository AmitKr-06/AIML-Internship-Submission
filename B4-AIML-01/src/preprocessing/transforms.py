"""
Image transform for the damage classifier (ResNet18, EXP-03).

Frozen from NB11 the transform behind every number in the contract:
  Resize(256) -> CenterCrop(224) -> ToTensor -> ImageNet normalize

Resize(256) scales the SHORTER side to 256 and keeps the aspect ratio, so the centre crop
cuts off the edges of wide photos. (NB03-NB05 trained and tested with Resize((256, 256)),
which squashes the image; the contract numbers were measured with the version below.)

The YOLO models need no transform here: Ultralytics resizes and normalizes inside predict().
They receive the RGB image from image_validator.load_rgb_image().

"""
from torchvision import transforms

from src.constants import CLASSIFIER_CROP, CLASSIFIER_RESIZE, IMAGENET_MEAN, IMAGENET_STD


# Builds the transform once; the pipeline reuses it for every image.
def build_classifier_transform():
    return transforms.Compose([
        transforms.Resize(CLASSIFIER_RESIZE),
        transforms.CenterCrop(CLASSIFIER_CROP),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# Standalone check.
if __name__ == "__main__":
    import numpy as np
    from PIL import Image

    tf = build_classifier_transform()

    # 1. shape and dtype on a wide and a tall image
    for size in [(640, 480), (300, 600)]:
        img = Image.fromarray(np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))
        out = tf(img)
        print(f"{size} -> shape {tuple(out.shape)}, dtype {out.dtype}   (expect (3, 224, 224), torch.float32)")

    # 2. a white strip on the far right of a wide image must be cropped away (aspect ratio is kept)
    arr = np.zeros((200, 400, 3), dtype=np.uint8)
    arr[:, 320:] = 255
    out = tf(Image.fromarray(arr))
    print(f"right-edge strip cropped away: {bool(out.max() < 0)}   (expect True)")