from PIL import Image


class ImageGridMerger:
    def __init__(self, image_paths):
        if len(image_paths) != 4:
            raise ValueError("Exactly 4 images are required.")

        self.image_paths = image_paths
        self.images = [Image.open(path) for path in image_paths]

    def _validate_images(self):
        """Ensure all images have the same resolution."""
        w, h = self.images[0].size

        for img in self.images:
            if img.size != (w, h):
                raise ValueError("All images must have the same resolution.")

        return w, h

    def merge(self, output_path="merged.png"):
        """Merge 4 images into a 2x2 grid."""
        w, h = self._validate_images()

        canvas = Image.new("RGB", (w * 2, h * 2), (255, 255, 255))

        positions = [
            (0, 0),      # Top-left
            (w, 0),      # Top-right
            (0, h),      # Bottom-left
            (w, h)       # Bottom-right
        ]

        for img, pos in zip(self.images, positions):
            canvas.paste(img, pos)

        canvas.save(output_path, quality=100)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    image_paths = [
        "image1.png",
        "image2.png",
        "image3.png",
        "image4.png"
    ]

    merger = ImageGridMerger(image_paths)
    merger.merge("merged.png")