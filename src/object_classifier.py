import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    color: str
    area: float
    bbox: tuple[int, int, int, int]
    contour: np.ndarray


COLOR_RANGES = {
    "rojo": [((0, 80, 80), (10, 255, 255)), ((170, 80, 80), (180, 255, 255))],
    "verde": [((35, 60, 60), (85, 255, 255))],
    "azul": [((90, 60, 60), (130, 255, 255))],
    "amarillo": [((20, 80, 80), (35, 255, 255))],
    "naranja": [((10, 80, 80), (20, 255, 255))],
    "morado": [((130, 60, 60), (165, 255, 255))],
}


def resize_for_processing(image: np.ndarray, max_width: int = 900) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    new_size = (max_width, int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def create_color_mask(hsv: np.ndarray) -> np.ndarray:
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for ranges in COLOR_RANGES.values():
        for lower, upper in ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            combined = cv2.bitwise_or(combined, mask)
    return combined


def preprocess_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    resized = resize_for_processing(image)
    blurred = cv2.GaussianBlur(resized, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = create_color_mask(hsv)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return resized, mask


def classify_shape(contour: np.ndarray) -> str:
    perimeter = cv2.arcLength(contour, True)
    approximation = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approximation)

    if vertices == 3:
        return "triangulo"
    if vertices == 4:
        x, y, w, h = cv2.boundingRect(approximation)
        aspect_ratio = w / float(h)
        return "cuadrado" if 0.90 <= aspect_ratio <= 1.10 else "rectangulo"
    if vertices == 5:
        return "pentagono"

    area = cv2.contourArea(contour)
    circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter else 0
    if circularity > 0.72:
        return "circulo"
    return "objeto irregular"


def classify_color(image: np.ndarray, contour: np.ndarray) -> str:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    object_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    cv2.drawContours(object_mask, [contour], -1, 255, -1)

    best_color = "desconocido"
    best_score = 0
    for color, ranges in COLOR_RANGES.items():
        color_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            color_mask = cv2.bitwise_or(
                color_mask,
                cv2.inRange(hsv, np.array(lower), np.array(upper)),
            )
        score = cv2.countNonZero(cv2.bitwise_and(color_mask, object_mask))
        if score > best_score:
            best_color = color
            best_score = score

    return best_color


def detect_objects(image: np.ndarray, min_area: int = 900) -> list[Detection]:
    processed, mask = preprocess_image(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections: list[Detection] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        shape = classify_shape(contour)
        color = classify_color(processed, contour)
        detections.append(
            Detection(
                label=f"{shape} {color}",
                color=color,
                area=area,
                bbox=(x, y, w, h),
                contour=contour,
            )
        )
    return sorted(detections, key=lambda item: item.area, reverse=True)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    result = resize_for_processing(image).copy()
    for detection in detections:
        x, y, w, h = detection.bbox
        cv2.drawContours(result, [detection.contour], -1, (0, 255, 0), 3)
        cv2.rectangle(result, (x, y), (x + w, y + h), (35, 35, 35), 2)
        cv2.putText(
            result,
            detection.label,
            (x, max(24, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            result,
            detection.label,
            (x, max(24, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return result


def process_image(input_path: Path, output_path: Path, min_area: int) -> list[Detection]:
    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {input_path}")

    detections = detect_objects(image, min_area=min_area)
    annotated = draw_detections(image, detections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    return detections


def print_summary(detections: list[Detection]) -> None:
    print(f"Objetos detectados: {len(detections)}")
    for index, detection in enumerate(detections, start=1):
        x, y, w, h = detection.bbox
        print(
            f"{index}. {detection.label} | area={detection.area:.0f} | "
            f"bbox=({x}, {y}, {w}, {h})"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconocimiento y clasificacion de objetos en imagenes con Python y OpenCV."
    )
    parser.add_argument("--image", required=True, type=Path, help="Ruta de la imagen de entrada.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/detections.png"),
        help="Ruta donde se guardara la imagen procesada.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=900,
        help="Area minima del contorno para considerarlo objeto.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    detections = process_image(args.image, args.output, args.min_area)
    print_summary(detections)
    print(f"Imagen procesada guardada en: {args.output}")


if __name__ == "__main__":
    main()
