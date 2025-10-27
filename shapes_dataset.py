import json
import os
import random
from typing import Tuple, Dict

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from shape_generator import ShapeGenerator


class ShapesDataset(Dataset):
    def __init__(self, num_images: int = 1000, image_size: int = 512,
                 save_dir: str = "./shapes_dataset", generate: bool = True,
                 min_shapes: int = 1, max_shapes: int = 10, balanced: bool = True):
        self.num_images = num_images
        self.image_size = image_size
        self.save_dir = save_dir
        self.generator = ShapeGenerator(image_size)
        self.min_shapes = min_shapes
        self.max_shapes = max_shapes
        self.balanced = balanced

        self.shape_counts = {i: 0 for i in range(5)}
        self.num_shape_types = 5

        self.images_dir = os.path.join(save_dir, "images")
        self.masks_dir = os.path.join(save_dir, "masks")
        self.annotations_file = os.path.join(save_dir, "annotations.json")

        if generate:
            os.makedirs(self.images_dir, exist_ok=True)
            os.makedirs(self.masks_dir, exist_ok=True)
            self.generate_dataset()
        else:
            self.load_annotations()

    def generate_dataset(self):
        self.annotations = []

        for idx in range(self.num_images):
            if idx % 100 == 0:
                print(f"Generating image {idx}/{self.num_images}")

            image, mask, annotation = self.generate_single_image()

            image_path = os.path.join(self.images_dir, f"image_{idx:04d}.png")
            mask_path = os.path.join(self.masks_dir, f"mask_{idx:04d}.png")

            Image.fromarray(image).save(image_path)
            Image.fromarray(mask).save(mask_path)

            annotation["image_path"] = image_path
            annotation["mask_path"] = mask_path
            self.annotations.append(annotation)

        with open(self.annotations_file, 'w') as f:
            json.dump(self.annotations, f, indent=2)

        if self.balanced:
            print("\nClasses distribution:")
            shape_names = ["Circle", "Rectangle", "Triangle", "Pentagon", "Star"]
            total_shapes = sum(self.shape_counts.values())
            for shape_type, count in self.shape_counts.items():
                percentage = (count / total_shapes * 100) if total_shapes > 0 else 0
                print(f"{shape_names[shape_type]}: {count} ({percentage:.1f}%)")

    def get_next_shape_type(self) -> int:
        if not self.balanced:
            return random.randint(0, 4)

        min_count = min(self.shape_counts.values())
        candidates = [shape_type for shape_type, count in self.shape_counts.items()
                      if count == min_count]

        return random.choice(candidates)

    def update_shape_count(self, shape_type: int):
        if self.balanced:
            self.shape_counts[shape_type] += 1

    def generate_single_image(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        max_attempts = 100

        for attempt in range(max_attempts):
            image = np.ones((self.image_size, self.image_size, 3), dtype=np.uint8) * 255
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            shapes_info = []

            num_shapes = random.randint(self.min_shapes, self.max_shapes)

            placed_masks = []
            combined_mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

            success = True
            for i in range(num_shapes):
                shape_type = self.get_next_shape_type()

                placed = False
                for _ in range(50):
                    shape_mask, shape_params = self.generator.generate_random_shape(shape_type)

                    overlap = False
                    for prev_mask in placed_masks:
                        if self.generator.check_overlap(prev_mask, shape_mask, self.generator.min_gap):
                            overlap = True
                            break

                    if not overlap:
                        temp_combined = cv2.bitwise_or(combined_mask, shape_mask)
                        if self.generator.check_background_connectivity(temp_combined):
                            placed = True
                            break

                if placed:
                    self.update_shape_count(shape_type)

                    placed_masks.append(shape_mask)
                    combined_mask = cv2.bitwise_or(combined_mask, shape_mask)

                    color = [random.randint(50, 200) for _ in range(3)]

                    image[shape_mask > 0] = color
                    mask[shape_mask > 0] = shape_type + 1

                    shapes_info.append({
                        "shape_id": i,
                        "shape_type": shape_type,
                        "color": color,
                        "params": shape_params
                    })
                else:
                    if i == 0:
                        success = False
                        break

            if success and len(shapes_info) > 0:
                annotation = {
                    "num_shapes": len(shapes_info),
                    "shapes": shapes_info
                }
                return image, mask, annotation

        print(f"Warning: Could not generate complex image, returning simple one")
        shape_mask, shape_params = self.generator.generate_random_shape(0)
        color = [random.randint(50, 200) for _ in range(3)]
        image[shape_mask > 0] = color
        mask[shape_mask > 0] = 1

        annotation = {
            "num_shapes": 1,
            "shapes": [{
                "shape_id": 0,
                "shape_type": 0,
                "color": color,
                "params": shape_params
            }]
        }
        return image, mask, annotation

    def get_next_shape_type(self) -> int:
        if not self.balanced:
            return random.randint(0, 4)

        min_count = min(self.shape_counts.values())
        candidates = [shape_type for shape_type, count in self.shape_counts.items()
                      if count == min_count]

        return random.choice(candidates)

    def load_annotations(self):
        with open(self.annotations_file, 'r') as f:
            self.annotations = json.load(f)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        annotation = self.annotations[idx]

        image = np.array(Image.open(annotation["image_path"]))
        mask = np.array(Image.open(annotation["mask_path"]))

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).long() * 5
        weight_map = torch.where(mask_tensor > 0, torch.tensor(10.0), torch.tensor(1.0))

        return image_tensor, mask_tensor, weight_map