import cv2
import numpy as np
from collections import Counter


class AttributeExtractor:
    def __init__(self):
        self.supported_objects = {
            "car", "motorcycle", "bus", "truck"
        }

        print("[INFO] AttributeExtractor initialised")

    def extract(self, crop, object_type):
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return {}

        if object_type == "person":
            return self._extract_person(crop)

        if object_type in self.supported_objects:
            return {"color": self._estimate_color(crop)}

        return {}

    def extract_multiple(self, crops, object_type):
        if crops is None:
            crops = []

        predictions = []

        for item in crops:
            if item is None:
                continue

            # Find the image if the tracker stores it inside a tuple.
            if isinstance(item, tuple):
                crop = next(
                    (
                        value for value in item
                        if isinstance(value, np.ndarray)
                        and value.ndim == 3
                    ),
                    None
                )
            else:
                crop = item

            if not isinstance(crop, np.ndarray) or crop.size == 0:
                continue

            result = self.extract(crop, object_type)

            if result:
                predictions.append(result)

        if not predictions:
            if object_type == "person":
                return {"shirt": "unknown", "pants": "unknown"}

            if object_type in self.supported_objects:
                return {"color": "unknown"}

            return {}

        def majority_color(key):
            colors = [
                prediction[key]
                for prediction in predictions
                if prediction.get(key) not in (None, "unknown")
            ]

            if not colors:
                return "unknown"

            return Counter(colors).most_common(1)[0][0]

        if object_type == "person":
            return {
                "shirt": majority_color("shirt"),
                "pants": majority_color("pants"),
            }

        if object_type in self.supported_objects:
            return {"color": majority_color("color")}

        return {}

    def _extract_person(self, crop):
        height, width = crop.shape[:2]

        if height < 10 or width < 5:
            return {"shirt": "unknown", "pants": "unknown"}

        # Approximate upper-body and lower-body regions.
        # These are not semantic clothing segmentation.
        shirt_crop = crop[
            int(height * 0.15):int(height * 0.45),
            int(width * 0.20):int(width * 0.80)
        ]

        pants_crop = crop[
            int(height * 0.50):int(height * 0.90),
            int(width * 0.20):int(width * 0.80)
        ]

        return {
            "shirt": self._estimate_color(shirt_crop),
            "pants": self._estimate_color(pants_crop),
        }

    def _estimate_color(self, crop):
        if (
            crop is None
            or not isinstance(crop, np.ndarray)
            or crop.size == 0
            or crop.ndim != 3
            or crop.shape[2] < 3
        ):
            return "unknown"

        hsv = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2HSV)

        # Ignore extreme crop edges.
        height, width = hsv.shape[:2]

        if height >= 10 and width >= 10:
            my = max(1, int(height * 0.05))
            mx = max(1, int(width * 0.05))
            hsv = hsv[my:-my, mx:-mx]

        if hsv.size == 0:
            return "unknown"

        pixels = hsv.reshape(-1, 3)
        h = pixels[:, 0]
        s = pixels[:, 1]
        v = pixels[:, 2]

        # Calculate colour statistics before hue classification
        black_ratio = np.mean(v < 65)
        white_ratio = np.mean((s < 55) & (v > 155))
        gray_ratio = np.mean((s < 40) & (v >= 65) & (v <= 155))

        median_v = float(np.median(v))
        median_s = float(np.median(s))

        # Prioritise genuinely dark regions
        if black_ratio >= 0.35 or median_v < 45:
            return "black"

        # Detect white while allowing for moderate shadows
        if white_ratio >= 0.45:
            return "white"

        # Detect neutral grey
        if gray_ratio >= 0.60 and median_s < 40:
            return "gray"

        # Use the hue distribution of sufficiently saturated pixels.
        valid = (s >= 35) & (v >= 25)
        valid_h = h[valid]

        if len(valid_h) < max(5, int(len(pixels) * 0.03)):
            median_v = float(np.median(v))

            if median_v < 75:
                return "black"
            if median_v > 180:
                return "white"

            return "gray"

        # Find the dominant hue using a histogram.
        histogram = cv2.calcHist([valid_h.astype(np.uint8).reshape(-1, 1)],[0],None,[180],[0, 180]).flatten()
        dominant_hue = int(np.argmax(histogram))
        median_v = float(np.median(v))
        median_s = float(np.median(s))

        # OpenCV hue range is 0–179.
        if dominant_hue < 10 or dominant_hue >= 170:
            if median_v < 120:
                return "brown"
            if median_v > 175 and median_s < 180:
                return "pink"
            return "red"

        if dominant_hue < 22:
            if median_v < 120:
                return "brown"
            return "orange"

        if dominant_hue < 35:
            return "yellow"

        if dominant_hue < 85:
            return "green"

        if dominant_hue < 125:
            return "blue"

        if dominant_hue < 150:
            return "purple"

        return "pink"