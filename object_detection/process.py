from typing import List
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
import json
import os

class Process():
    def __init__(self):
        pass

    def resize(self, image , save_path = "/home/nbc/nbc-docprocesssrv-python/object_detection"):
        image = cv2.imread(image)
        image = cv2.resize(image, (1024, 1024))
        save_name = save_path + "/output.jpg"
        cv2.imwrite(save_name, image)
        
        return save_name
    
    def drawing_bbox(self, image , bboxes, save_path = "/home/nbc/nbc-docprocesssrv-python/object_detection"):
        image = cv2.imread(image)
        for bbox in bboxes:
            image = cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        draw_save_path = save_path + "/output.jpg"
        cv2.imwrite(draw_save_path, image)

        return draw_save_path
    
    def parse_bbox_list(self, data):
        h, w = 1024, 1024
        bbox_list = []

        for item in data.values():
            b = item["bbox"]

            x1 = int(b["x"] * w)
            y1 = int(b["y"] * h)
            x2 = int((b["x"] + b["w"]) * w)
            y2 = int((b["y"] + b["h"]) * h)

            bbox_list.append([x1, y1, x2, y2])

        return bbox_list
    

    def create_grid(self, images, output_dir, image_size=(1024, 1024)):
        rows = 2
        cols = 2
        distance = 10  
        background_color = (255, 255, 255)

        w, h = image_size

        canvas_h = rows * h + (rows + 1) * distance
        canvas_w = cols * w + (cols + 1) * distance

        grid = np.full(
            (canvas_h, canvas_w, 3),
            background_color,
            dtype=np.uint8,
        )

        for idx, img_path in enumerate(images[:4]):
            image = cv2.imread(img_path)

            if image is None:
                continue

            image = cv2.resize(image, (w, h))

            row = idx // cols
            col = idx % cols

            x = distance + col * (w + distance)
            y = distance + row * (h + distance)

            grid[y:y + h, x:x + w] = image

        os.makedirs(output_dir, exist_ok=True)

        save_path = os.path.join(output_dir, "grid.png")
        cv2.imwrite(save_path, grid)

        return save_path

           