"""Image transforms shared by classifier training and inference."""


def build_transform(training: bool = False):
    from PIL import Image, ImageOps
    from torchvision import transforms

    operations = []
    if training:
        operations.extend([transforms.RandomHorizontalFlip(.5),
                           transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.05)])
    # Preserve the complete reviewed head; no center crop or random eye clipping.
    operations.extend([transforms.Lambda(lambda image: ImageOps.pad(image, (224, 224),
                       method=Image.Resampling.BILINEAR, color=(124, 116, 104))),
                       transforms.ToTensor(),
                       transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    return transforms.Compose(operations)
