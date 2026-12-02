"""CPU portrait texture transfer driven by tracked expressions."""
import cv2
import mediapipe as mp
import numpy as np

# Inner lip contours, ordered clockwise. The source photograph cannot provide
# pixels for the inside of an open mouth, so the driver supplies those pixels.
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
              324, 318, 402, 317, 14, 87, 178, 88, 95]
VOCAL = sorted(set(INNER_LIPS + [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146, 152, 175, 199, 200,
]))
EYELIDS = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
CHEEKS = [50, 101, 118, 119, 205, 280, 330, 347, 348, 425]


def signed_area(triangles):
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def filtered_points(poses, index):
    pose = poses[index]
    center = pose.points
    old, new = max(0, index - 1), min(len(poses) - 1, index + 1)
    if old == index or new == index or poses[old] is None or poses[new] is None:
        return center
    left, right = poses[old].points, poses[new].points
    displacement = np.maximum(np.linalg.norm(left - center, axis=1),
                              np.linalg.norm(right - center, axis=1))
    weight = 0.22 * np.exp(-(displacement / (pose.width * 0.035)) ** 2)
    # One-frame symmetric smoothing for speech preserves timing and closures.
    # Fast mouth shapes and blinks remain anchored to the current frame.
    weight[VOCAL] *= 0.17
    weight[EYELIDS] *= 0.30
    return center + weight[:, None] * (left + right - 2 * center)


def warp_face(image, source, source_areas, dest, shape):
    areas = signed_area(dest)
    # Skip flipped or collapsed triangles at the edge of the visible face.
    valid = np.flatnonzero((areas * source_areas > 0) & (np.abs(areas) > 0.1))
    mx = np.full(shape, -1, np.float32)
    my = mx.copy()
    for i in valid:
        tri = dest[i]
        bx0, by0 = np.maximum(np.floor(tri.min(axis=0)).astype(int), 0)
        bx1, by1 = np.minimum(np.ceil(tri.max(axis=0)).astype(int) + 1, shape[::-1])
        if bx1 <= bx0 or by1 <= by0:
            continue
        mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        relative = tri - np.array([bx0, by0], np.float32)
        cv2.fillConvexPoly(mask, np.rint(relative * 16).astype(np.int32), 1, shift=4)
        yy, xx = np.nonzero(mask)
        inverse = cv2.getAffineTransform(relative, source[i])
        mx[yy + by0, xx + bx0] = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
        my[yy + by0, xx + bx0] = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]

    mapped = ((mx >= 0) & (my >= 0)).astype(np.uint8)
    # Close small rasterization cracks between adjacent subpixel triangles.
    coverage = cv2.morphologyEx(mapped, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    warped = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    holes = coverage > mapped
    if np.any(holes):
        repaired = cv2.blur(warped.astype(np.float32) * mapped[..., None], (3, 3))
        support = cv2.blur(mapped.astype(np.float32), (3, 3))
        warped[holes] = repaired[holes] / np.maximum(support[holes, None], 0.001)
    return warped, coverage


class Portrait:
    def __init__(self, path, model, canonical_path, oval, jaw_padding):
        if not path.is_file():
            raise ValueError(f"No se encontró el retrato {path}.")
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("No se pudo leer el retrato. Usa un JPG o PNG.")
        h, w = image.shape[:2]
        scale = min(1.0, 1600 / max(h, w))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
        )
        with vision.FaceLandmarker.create_from_options(options) as detector:
            rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            found = detector.detect(rgb).face_landmarks
        if len(found) != 1:
            raise ValueError("El retrato debe mostrar una sola cara claramente visible.")
        points = np.array([(p.x * w, p.y * h) for p in found[0]], np.float32)
        if np.ptp(points[oval, 0]) < 55:
            raise ValueError("El rostro es demasiado pequeño. Usa un retrato más cercano.")
        self.oval = oval
        self.jaw_padding = jaw_padding
        self.image = image
        self.points = points
        self.cheek_luma = self.luminance(image, points)
        triangles = []
        with canonical_path.open(encoding="utf-8") as mesh:
            for line in mesh:
                if line.startswith("f "):
                    triangles.append([int(vertex.split("/")[0]) - 1 for vertex in line.split()[1:]])
        self.indices = np.asarray(triangles)
        self.triangles = points[self.indices]
        self.areas = signed_area(self.triangles)

    @staticmethod
    def luminance(frame, points):
        h, w = frame.shape[:2]
        x, y = np.rint(points[CHEEKS]).astype(int).T
        pixels = frame[y.clip(0, h - 1), x.clip(0, w - 1)]
        return np.median(pixels @ np.array([0.114, 0.587, 0.299]))

    def render(self, frame, poses, index):
        pose = poses[index]
        points = filtered_points(poses, index).astype(np.float32)
        if self.jaw_padding:
            # Facial landmarks trace the skin line, which can sit inside a
            # beard. Extend the cheeks and chin without moving the lips.
            down = points[152] - points[10]
            down /= np.linalg.norm(down)
            right = np.array([down[1], -down[0]], np.float32)
            jaw = self.oval[9:28]
            offsets = points[jaw] - points[1]
            lower = np.clip((offsets @ down) / (pose.width * 0.45), 0, 1)
            lateral = np.clip((offsets @ right) / (pose.width * 0.35), -1, 1)
            direction = 0.95 * lower[:, None] * down + 0.45 * lateral[:, None] * right
            points[jaw] += self.jaw_padding * pose.width * lower[:, None] * direction
        min_corner = np.floor(points[self.oval].min(axis=0)).astype(int) - 2
        max_corner = np.ceil(points[self.oval].max(axis=0)).astype(int) + 3
        h, w = frame.shape[:2]
        x0, y0 = np.maximum(min_corner, 0)
        x1, y1 = np.minimum(max_corner, [w, h])
        if x1 <= x0 or y1 <= y0:
            return np.zeros_like(frame)
        local = points - np.array([x0, y0], np.float32)
        shape = (y1 - y0, x1 - x0)
        warped, coverage = warp_face(self.image, self.triangles, self.areas, local[self.indices], shape)
        outline = np.rint(local[self.oval]).astype(np.int32)
        silhouette = np.zeros(shape, np.uint8)
        cv2.fillPoly(silhouette, [outline], 255)
        distance = cv2.distanceTransform(silhouette, cv2.DIST_L2, 3)
        feather = pose.width * (0.061 if self.jaw_padding else 0.081)
        blend = np.minimum(distance / max(2, feather), 1)
        alpha = ((3 - 2 * blend) * blend ** 2 * coverage)[..., None]
        shift = float(np.clip((self.luminance(frame, points) - self.cheek_luma) * 0.59, -40, 40))
        roi = frame[y0:y1, x0:x1]
        mixed = np.clip(warped.astype(np.float32) + shift, 0, 255)
        if self.jaw_padding:
            yy, xx = np.ogrid[:shape[0], :shape[1]]
            chin_y = (xx * down[0] + yy * down[1] - local[152] @ down) / pose.width
            shade = np.clip((chin_y + 0.16) / 0.18, 0, 1) ** 1.4
            mixed *= (1 - 0.16 * shade[..., None])

        # Keep the cavity and teeth from the synchronized video, inside the
        # tracked lip line. This avoids stretching a closed smile over vowels.
        opening = np.linalg.norm(points[13] - points[14]) / pose.width
        if opening > 0.010:
            lip = np.rint(local[INNER_LIPS] * 16).astype(np.int32)
            cavity = np.zeros(shape, np.uint8)
            cv2.fillPoly(cavity, [lip], 255, lineType=cv2.LINE_AA, shift=4)
            strength = min((opening - 0.010) / 0.013, 1)
            mouth = (cavity.astype(np.float32) * (strength / 255))[..., None]
            mixed = mixed * (1 - mouth) + roi * mouth

        result = frame.copy()
        result[y0:y1, x0:x1] = np.rint(roi * (1 - alpha) + mixed * alpha).astype(np.uint8)
        return result


class FullPortrait:
    """Animate the face inside its own photograph using the video's expressions."""

    def __init__(self, portrait, poses, geometry, anchors):
        self.photo = portrait
        self.height, self.width = portrait.image.shape[:2]
        self.points = portrait.points[:len(geometry)].copy()
        stable = geometry[anchors]
        self.basis = np.linalg.lstsq(stable, self.points[anchors], rcond=None)[0][:2]
        self.face_width = float(np.ptp(self.points[portrait.oval, 0]))
        self.mouth_width = np.linalg.norm(self.points[291] - self.points[61])
        self.head_center = np.mean(self.points[[10, 1, 152]], axis=0)

        valid = [i for i, pose in enumerate(poses) if pose is not None]
        self.motion = {}
        raw = {}
        for i in valid:
            pose = poses[i]
            landmarks = filtered_points(poses, i)[:len(geometry)]
            expression = (landmarks - geometry @ pose.projection) @ np.linalg.pinv(pose.projection[:2])
            mouth = landmarks[291] - landmarks[61]
            opening = np.linalg.norm(landmarks[14] - landmarks[13]) / np.linalg.norm(mouth)
            direction = pose.projection[0]
            roll = np.degrees(np.arctan2(direction[1], direction[0]))
            raw[i] = expression, opening, landmarks[168], roll
        if not raw:
            raise ValueError("El clip conductor debe contener una cara claramente visible.")
        closed = sorted(raw, key=lambda i: raw[i][1])[:max(3, len(raw) // 6)]
        neutral = np.median([raw[i][0] for i in closed], axis=0)
        neutral_opening = float(np.median([raw[i][1] for i in closed]))
        center = np.median([raw[i][2] for i in valid], axis=0)
        roll = float(np.median([raw[i][3] for i in valid]))

        # Expressions move the central face. The original ears, hair and edges
        # of the jaw stay aligned with the photograph.
        depth = (self.points[:, 1] - self.points[1, 1]) / self.face_width
        region = 0.55 * np.clip(0.72 - np.abs(depth - 0.23), 0, 0.65)
        region[VOCAL] = 0.85
        region[EYELIDS] = 0.53
        region[portrait.oval] = 0
        for i in valid:
            expression, opening, face_center, face_roll = raw[i]
            delta = ((expression - neutral) @ self.basis) * region[:, None]
            delta = np.clip(delta, -self.face_width * 0.042, self.face_width * 0.042)
            dest = (self.points + delta).astype(np.float32)
            target_opening = np.clip((opening - neutral_opening) * 0.94, 0, 0.34)
            if target_opening > 0.008:
                # Direct aperture retargeting keeps vowels open and preserves
                # the timing of closures for consonants.
                half = 0.5 * target_opening * self.mouth_width
                right = dest[291] - dest[61]
                right /= np.linalg.norm(right)
                down = np.array([-right[1], right[0]], np.float32)
                middle = 0.5 * (dest[13] + dest[14])
                for j in VOCAL:
                    if j not in INNER_LIPS and j not in (61, 291):
                        side = (self.points[j] - 0.5 * (self.points[13] + self.points[14])) @ down
                        extent = abs((self.points[j] - middle) @ right) / (0.55 * self.mouth_width)
                        delta_lip = 0.50 * half * max(0, 1 - extent ** 2)
                        dest[j] += np.copysign(delta_lip, side) * down
                upper, lower = INNER_LIPS[1:10], INNER_LIPS[11:]
                for group, sign in ((upper, -1), (lower, 1)):
                    lip = dest[group] - middle
                    across = lip @ right
                    curve = np.clip(1 - (across / (self.mouth_width * 0.48)) ** 2, 0.03, 1)
                    dest[group] = middle + across[:, None] * right + sign * half * curve[:, None] * down
            drift = np.clip((face_center - center) * 0.21, -3.5, 3.5)
            angle = float(np.clip(-(face_roll - roll) * 0.32, -1.65, 1.65))
            self.motion[i] = dest, float(target_opening), drift, angle

    @staticmethod
    def aperture_basis(points):
        side = points[308] - points[78]
        side /= np.linalg.norm(side)
        vertical = np.array([-side[1], side[0]], np.float32)
        center = (points[13] + points[14]) * 0.5
        half_width = np.linalg.norm(points[308] - points[78]) * 0.5
        half_height = max(0.4, abs((points[14] - points[13]) @ vertical) * 0.5)
        return np.array([center, center + side * half_width, center + vertical * half_height], np.float32)

    def render(self, frame, poses, index, *, camera_motion=True):
        if index not in self.motion:
            return self.photo.image
        dest, opening, drift, angle = self.motion[index]
        size = (self.width, self.height)
        warped, coverage = warp_face(self.photo.image, self.photo.triangles, self.photo.areas,
                                     dest[self.photo.indices], size[::-1])
        alpha = cv2.GaussianBlur(coverage.astype(np.float32), (5, 5), 0.9) * coverage
        alpha = alpha[..., None]
        result = self.photo.image * (1 - alpha) + warped * alpha

        if opening > 0.008:
            drive = filtered_points(poses, index).astype(np.float32)
            mapping = cv2.getAffineTransform(self.aperture_basis(drive), self.aperture_basis(dest))
            cavity = cv2.warpAffine(frame, mapping, size, flags=cv2.INTER_LINEAR)
            mask = np.zeros(size[::-1], np.uint8)
            lip = dest[INNER_LIPS]
            horizontal = dest[308] - dest[78]
            horizontal /= np.linalg.norm(horizontal)
            lip_center = np.mean(dest[[13, 14]], axis=0)
            lip = lip - 0.13 * ((lip - lip_center) @ horizontal)[:, None] * horizontal
            lip = np.rint(lip * 16).astype(np.int32)
            cv2.fillPoly(mask, [lip], 255, lineType=cv2.LINE_AA, shift=4)
            strength = min(1, (opening - 0.008) / 0.025)
            mouth_alpha = (mask.astype(np.float32) * (strength / 255))[..., None]
            result = result * (1 - mouth_alpha) + cavity * mouth_alpha

        pixels = np.rint(result).astype(np.uint8)
        if not camera_motion:
            return pixels
        camera = cv2.getRotationMatrix2D(self.head_center, angle, 1.038)
        camera[:, 2] += drift
        return cv2.warpAffine(
            pixels, camera, size, flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def fit_original(self, frame):
        scale = min(self.width / frame.shape[1], self.height / frame.shape[0])
        shape = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        x = (self.width - shape[0]) // 2
        y = (self.height - shape[1]) // 2
        canvas[y:y + shape[1], x:x + shape[0]] = cv2.resize(frame, shape, interpolation=cv2.INTER_AREA)
        return canvas
