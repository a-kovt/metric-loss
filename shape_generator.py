import random
from typing import Tuple, List, Dict

import cv2
import numpy as np


class ShapeGenerator:
    def __init__(self, image_size: int = 100):
        self.image_size = image_size
        self.min_shape_size = 10
        self.max_shape_size = 30
        self.min_gap = 5

    def generate_circle(self, center: Tuple[int, int], radius: int) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)
        return mask

    def generate_rectangle(self, top_left: Tuple[int, int], width: int, height: int) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        bottom_right = (top_left[0] + width, top_left[1] + height)
        cv2.rectangle(mask, top_left, bottom_right, 255, -1)
        return mask

    def generate_triangle(self, vertices: List[Tuple[int, int]]) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        pts = np.array(vertices, np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def generate_pentagon(self, center: Tuple[int, int], radius: int) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        angles = np.linspace(0, 2 * np.pi, 6)[:-1] - np.pi / 2
        vertices = [(int(center[0] + radius * np.cos(a)),
                     int(center[1] + radius * np.sin(a))) for a in angles]
        pts = np.array(vertices, np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def generate_star(self, center: Tuple[int, int], outer_radius: int) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        inner_radius = outer_radius // 2

        vertices = []
        for i in range(10):
            angle = i * np.pi / 5 - np.pi / 2
            if i % 2 == 0:
                r = outer_radius
            else:
                r = inner_radius
            x = int(center[0] + r * np.cos(angle))
            y = int(center[1] + r * np.sin(angle))
            vertices.append((x, y))

        pts = np.array(vertices, np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def check_overlap(self, mask1: np.ndarray, mask2: np.ndarray, gap: int = 10) -> bool:
        kernel = np.ones((gap * 2, gap * 2), np.uint8)
        mask1_dilated = cv2.dilate(mask1, kernel, iterations=1)

        intersection = cv2.bitwise_and(mask1_dilated, mask2)
        return np.any(intersection > 0)

    def check_background_connectivity(self, combined_mask: np.ndarray) -> bool:
        background = 255 - combined_mask
        num_labels, labels = cv2.connectedComponents(background)

        return num_labels == 2

    def generate_random_shape(self, shape_type: int) -> Tuple[np.ndarray, Dict]:
        size = random.randint(self.min_shape_size, self.max_shape_size)

        if shape_type == 0:
            center = (random.randint(size, self.image_size - size),
                      random.randint(size, self.image_size - size))
            mask = self.generate_circle(center, size // 2)
            params = {"type": "circle", "center": center, "radius": size // 2}

        elif shape_type == 1:
            width = random.randint(self.min_shape_size, self.max_shape_size)
            height = random.randint(self.min_shape_size, self.max_shape_size)
            top_left = (random.randint(0, self.image_size - width),
                        random.randint(0, self.image_size - height))
            mask = self.generate_rectangle(top_left, width, height)
            params = {"type": "rectangle", "top_left": top_left, "width": width, "height": height}

        elif shape_type == 2:
            center_x = random.randint(size, self.image_size - size)
            center_y = random.randint(size, self.image_size - size)
            vertices = [
                (center_x, center_y - size // 2),
                (center_x - size // 2, center_y + size // 2),
                (center_x + size // 2, center_y + size // 2)
            ]
            mask = self.generate_triangle(vertices)
            params = {"type": "triangle", "vertices": vertices}

        elif shape_type == 3:
            center = (random.randint(size, self.image_size - size),
                      random.randint(size, self.image_size - size))
            mask = self.generate_pentagon(center, size // 2)
            params = {"type": "pentagon", "center": center, "radius": size // 2}

        else:
            center = (random.randint(size, self.image_size - size),
                      random.randint(size, self.image_size - size))
            mask = self.generate_star(center, size // 2)
            params = {"type": "star", "center": center, "radius": size // 2}

        return mask, params
