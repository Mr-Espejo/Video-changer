"""Composite the animated head and hair onto the original interview shot."""
import cv2
import mediapipe as mp
import numpy as np

from animate_portrait import signed_area, warp_face


def segmenter(path):
    if not path.is_file():
        raise ValueError(f"Falta el modelo de segmentación {path}. Consulta el README.")
    vision = mp.tasks.vision
    options = vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        output_confidence_masks=True,
    )
    return vision.ImageSegmenter.create_from_options(options)


def probabilities(detector, frame):
    rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    segmented = detector.segment(rgb)
    return np.stack([layer.numpy_view() for layer in segmented.confidence_masks])


class PosturePortrait:
    def __init__(self, portrait, model_path, source_frames, poses, geometry, anchors, smoother,
                 foreground=None, transfer_outfit=False):
        self.animation = portrait
        self.smoother = smoother
        self.head_masks = []
        self.collar_masks = []
        self.foreground = foreground
        self.transfer_outfit = transfer_outfit
        self.outfit_masks = []
        photo = portrait.photo
        first = next(p for p in poses if p is not None)
        # The removal mask needs only the neighborhood of the tracked head.
        ovals = np.concatenate([p.oval for p in poses if p is not None])
        padding = np.array([first.width * 0.75, first.width * 0.83])
        bounds_min = np.maximum(np.floor(ovals.min(axis=0) - padding).astype(int), 0)
        bounds_max = np.ceil(ovals.max(axis=0) + padding * [1.45, 1.60]).astype(int)
        if transfer_outfit:
            bounds_min[:] = 0
        self.origin = bounds_min.astype(np.float32)

        with segmenter(model_path) as detector:
            labels = probabilities(detector, photo.image)
            photo_y = np.arange(photo.image.shape[0])[:, None]
            neck_y = photo.points[152, 1]
            neck = np.clip((neck_y + portrait.face_width * 0.40 - photo_y) /
                           (portrait.face_width * 0.10), 0, 1)
            alpha = np.clip(labels[1] + labels[3] + labels[2] * neck, 0, 1)
            self.alpha = np.clip((alpha - 0.13) / 0.74, 0, 1)
            self.neck = self.alpha * np.clip(labels[2] / np.maximum(alpha, 0.01), 0, 1)
            if transfer_outfit:
                self.prepare_outfit(photo, labels, neck_y, portrait.face_width)
            x0, y0 = bounds_min
            x1, y1 = bounds_max
            accum, count = None, None
            first_crop = None
            shoulder_samples = []
            for frame, pose in zip(source_frames, poses, strict=True):
                if first_crop is None:
                    y1, x1 = min(y1, frame.shape[0]), min(x1, frame.shape[1])
                    if transfer_outfit:
                        y1, x1 = frame.shape[:2]
                    first_crop = frame[y0:y1, x0:x1].copy()
                    count = np.zeros(first_crop.shape[:2], dtype=np.float32)
                    accum = np.zeros_like(first_crop, dtype=np.float32)
                    if foreground is not None and foreground.shape != frame.shape[:2]:
                        raise ValueError("La máscara de primer plano debe tener la resolución del clip.")
                labels = probabilities(detector, frame)[:, y0:y1, x0:x1]
                head = labels[1] + labels[2] + labels[3]
                if pose is not None:
                    cutoff = int(pose.points[152, 1] + pose.width * 0.23 - y0)
                    head[max(0, cutoff):] = 0
                head = ((head > 0.28) & (labels[4] < 0.76)).astype(np.uint8)
                if pose is not None:
                    # Segmentation sometimes assigns beard edges to the background.
                    contour = np.rint(pose.oval - self.origin).astype(np.int32)
                    cv2.fillConvexPoly(head, cv2.convexHull(contour), 1)
                head = cv2.morphologyEx(head, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                head = cv2.dilate(head, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                head[labels[4] > 0.64] = 0
                head = cv2.GaussianBlur(head.astype(np.float32), (5, 5), 0.8)
                self.head_masks.append(np.rint(head * 255).astype(np.uint8))
                collar = np.clip((labels[4] - 0.50) / 0.45, 0, 1)
                self.collar_masks.append(np.rint(collar * 255).astype(np.uint8))
                if transfer_outfit:
                    clothes = np.clip((labels[4] - 0.10) / 0.82, 0, 1)
                    self.outfit_masks.append(np.rint(clothes * 255).astype(np.uint8))
                seen = (labels[0] > 0.94) & (head < 0.02)
                count += seen
                accum += seen[..., None] * frame[y0:y1, x0:x1]
                if pose is not None and len(shoulder_samples) < 12:
                    shoulder_samples.append(self.shoulder_line(labels, pose))

        self.roi = np.s_[y0:y1, x0:x1]
        self.shape = count.shape
        # Sample the static set where the original head moves away. Inpaint only
        # areas that are never visible in the five-second source.
        observed = count >= 2
        clean = np.rint(accum / np.maximum(count[..., None], 1)).astype(np.uint8)
        hidden = ~observed
        if np.any(observed):
            profile = np.median(first_crop[:max(2, min(12, len(first_crop)))], axis=0)
            seed = np.broadcast_to(profile, first_crop.shape).copy().astype(np.float32)
            rows = np.arange(self.shape[0])[:, None]
            cols = np.arange(self.shape[1])
            # Extend the set's vertical lines into areas the head always hid.
            # Rows with a direct view of the set provide a robust luminance correction.
            nearest = np.abs(first_crop.astype(np.float32) - seed).mean(axis=2) < 22
            for y in range(self.shape[0]):
                usable = observed[y] & nearest[y]
                if usable.sum() >= 8:
                    correction = np.median(clean[y, usable].astype(np.float32) - seed[y, usable], axis=0)
                    seed[y] += np.clip(correction, -16, 16)
            self.plate = np.where(observed[..., None], clean, seed).astype(np.float32)
            # Where the head overlaps the shoulder line, fill with dark fabric
            # sampled from the jacket. Visible clothes stay in the source frame.
            if shoulder_samples:
                shoulder = np.median(shoulder_samples, axis=0)
                jacket_mix = np.clip((rows - shoulder + 1.5) / 4.0, 0, 1)
                left = int(np.clip(first.oval[:, 0].min() - x0 - first.width * 0.27, 0, len(cols) - 1))
                right = int(np.clip(first.oval[:, 0].max() - x0 + first.width * 0.29, 0, len(cols) - 1))
                row_indices = np.arange(self.shape[0])
                horizontal = np.clip((cols - left) / max(1, right - left), 0, 1)
                fabric = []
                for side in (left, right):
                    start = int(np.clip(shoulder[side] + 10, 0, self.shape[0] - 1))
                    sampled = first_crop[np.maximum(start, row_indices), side]
                    fabric.append(sampled.astype(np.float32))
                fill = (fabric[0][:, None] * (1 - horizontal[None, :, None])
                        + fabric[1][:, None] * horizontal[None, :, None])
                weight = (hidden * jacket_mix)[..., None]
                self.plate = self.plate * (1 - weight) + fill * weight
            self.plate = np.clip(self.plate, 0, 255)
        else:
            self.plate = first_crop
        source_projection = np.linalg.lstsq(geometry[anchors], photo.points[anchors], rcond=None)[0]

        yy, xx = np.meshgrid(np.linspace(0, portrait.height - 1, 27),
                             np.linspace(0, portrait.width - 1, 27), indexing="ij")
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        face_center = photo.points[[168, 1, 2]].mean(axis=0)
        u, v = ((grid - face_center) / portrait.face_width).T
        z = -3.3 + 10.0 * np.exp(-(u / 0.47) ** 2 - (v / 0.80) ** 2)
        xy = (grid - source_projection[3] - z[:, None] * source_projection[2]) @ np.linalg.inv(source_projection[:2])
        self.head_grid = np.column_stack([xy, z, np.ones(len(z))])
        if transfer_outfit:
            self.outfit_neck = self.head_grid[np.argmin(np.linalg.norm(
                grid - [photo.points[152, 0], neck_y + portrait.face_width * 0.19], axis=1
            ))]
            self.outfit_depth = np.clip((grid[:, 1] - neck_y) / (portrait.face_width * 0.60), 0, 1)
            self.outfit_projection = np.median(
                [p.projection for p in poses if p is not None], axis=0
            )
        upper_left = np.arange(26 * 27).reshape(26, 27)[:, :26].ravel()
        a, b, c, d = upper_left, upper_left + 1, upper_left + 27, upper_left + 28
        self.indices = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
        self.source_triangles = grid[self.indices].astype(np.float32)
        self.source_areas = signed_area(self.source_triangles)

    def prepare_outfit(self, photo, labels, neck_y, face_width):
        clothing = np.clip((labels[4] - 0.25) / 0.57, 0, 1)
        if not np.any(clothing > 0.8):
            raise ValueError("El retrato debe mostrar parte de la prenda que se va a transferir.")
        colors = photo.image[clothing > 0.8]
        luma = colors @ np.array([0.114, 0.587, 0.299])
        median = np.median(luma)
        midtones = colors[np.abs(luma - median) < 10]
        self.outfit_color = np.median(midtones if len(midtones) else colors, axis=0)
        h, w = clothing.shape
        yy, xx = np.ogrid[:h, :w]
        # Transfer the real collar and fabric around the neck. The shoulders
        # and sleeves get their shape and shading from the moving body.
        chest_center = photo.points[152, 0]
        across = np.clip(1.0 - np.abs(xx - chest_center) / (face_width * 1.22), 0, 1)
        central = np.minimum(across * 2.0, 1)
        above = np.clip((yy - neck_y + 4) / (face_width * 0.09), 0, 1)
        neck = np.clip((labels[2] - 0.22) / 0.55, 0, 1)
        self.outfit_texture = np.clip((clothing + neck) * central * above, 0, 1)

    def render_outfit(self, backdrop, frame, index, projection, remove, head_top):
        mask = self.outfit_masks[index].astype(np.float32) / 255
        # Restore the fabric plane where the original chin hid part of it.
        rows = np.arange(self.shape[0])[:, None]
        fill_clothing = np.clip((rows - head_top) / 4, 0, 1) * remove[..., 0]
        mask = np.maximum(mask, fill_clothing)
        gray = cv2.cvtColor(frame[self.roi], cv2.COLOR_BGR2GRAY).astype(np.float32)
        expanded = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        dark_edge = np.clip((118 - gray) / 70, 0, 1)
        mask = np.maximum(mask, expanded * dark_edge)
        low = cv2.GaussianBlur(gray, (0, 0), 11)
        small = cv2.GaussianBlur(gray, (0, 0), 1.8)
        shade = 0.46 * (low - 63) + 0.26 * (small - low) + 0.15 * (gray - small)
        recolored = np.clip(self.outfit_color + np.clip(shade, -48, 34)[..., None], 0, 255)
        base = backdrop * (1 - mask[..., None]) + recolored * mask[..., None]

        pixels = self.animation.photo.image
        matte = self.outfit_texture[..., None]
        garment = np.concatenate([np.rint(pixels * matte), np.rint(255 * matte)], axis=2).astype(np.uint8)
        transform = projection + (self.outfit_projection - projection) * 0.34
        dest = self.head_grid @ transform - self.origin
        pivot = (self.outfit_neck @ transform)[1] - self.origin[1]
        excess = np.maximum(dest[:, 1] - pivot, 0)
        # Smoothly compress the visible fabric below the neckline while
        # keeping the warp monotonic all the way to the bottom of the frame.
        dest[:, 1] -= 0.57 * (excess - 13 * (1 - np.exp(-excess / 13)))
        center = (self.outfit_neck @ transform)[0] - self.origin[0]
        dest[:, 0] += (dest[:, 0] - center) * 0.17 * self.outfit_depth
        mapped, _ = warp_face(garment, self.source_triangles, self.source_areas,
                              dest[self.indices].astype(np.float32), self.shape)
        alpha = mapped[..., 3:4].astype(np.float32) / 255
        return base * (1 - alpha * mask[..., None]) + mapped[..., :3] * mask[..., None]

    def shoulder_line(self, labels, pose):
        clothes = labels[4] > 0.78
        has_clothes = np.any(clothes, axis=0)
        height = np.argmax(clothes, axis=0)
        cols = np.arange(clothes.shape[1])
        left, right = pose.oval[:, 0].min() - self.origin[0], pose.oval[:, 0].max() - self.origin[0]
        around = pose.width * 0.55
        eligible = has_clothes & (
            ((cols < left - 8) & (cols > left - around))
            | ((cols > right + 8) & (cols < right + around))
        )
        if eligible.sum() < 8:
            return np.full_like(cols, pose.points[234, 1] - self.origin[1])
        return np.interp(cols, cols[eligible], height[eligible])

    def render(self, frame, poses, index):
        if poses[index] is None:
            return np.zeros_like(frame)
        texture = self.animation.render(frame, poses, index, camera_motion=False)
        premultiplied = np.rint(texture * self.alpha[..., None]).astype(np.uint8)
        texture = np.dstack([premultiplied, np.rint(self.alpha * 255).astype(np.uint8),
                            np.rint(self.neck * 255).astype(np.uint8)])
        projection = self.smoother(poses, index, self.head_grid, 2).copy()
        # The source silhouette includes long hair. It drapes over the retained
        # jacket while the original shoulder line controls the body posture.
        target = self.head_grid @ projection
        target -= self.origin
        mapped, _ = warp_face(texture, self.source_triangles, self.source_areas,
                              target[self.indices].astype(np.float32), self.shape)
        result = frame.copy()
        original = frame[self.roi].astype(np.float32)
        remove = self.head_masks[index].astype(np.float32)[..., None] / 255
        backdrop = original * (1 - remove) + self.plate * remove
        if self.transfer_outfit:
            shoulder = min(poses[index].points[234, 1], poses[index].points[454, 1])
            neck_top = max(shoulder, poses[index].points[152, 1] - poses[index].width * 0.18)
            backdrop = self.render_outfit(backdrop, frame, index, projection, remove, neck_top)
        alpha = mapped[..., 3:4].astype(np.float32) / 255
        neck_fraction = np.clip(mapped[..., 4:5] / np.maximum(mapped[..., 3:4], 1), 0, 1)
        collar = self.collar_masks[index][..., None].astype(np.float32) / 255
        visible = 1 if self.transfer_outfit else 1 - collar * neck_fraction
        composite = backdrop * (1 - alpha * visible) + mapped[..., :3] * visible
        if self.foreground is not None:
            foreground = self.foreground[self.roi][..., None].astype(np.float32) / 255
            composite = composite * (1 - foreground) + original * foreground
        result[self.roi] = np.clip(np.rint(composite), 0, 255).astype(np.uint8)
        return result
