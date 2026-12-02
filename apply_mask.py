"""Render a tracked visor or animate a portrait over a five-second clip."""
import argparse
import json
import math
import shutil
import subprocess
import tempfile
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
DURATION = 5
# Landmarks anchored on the orbits, nose bridge, forehead and temples.
ANCHORS = [10, 109, 67, 103, 54, 21, 127, 234, 93, 33, 133, 168, 6, 1,
           362, 263, 338, 297, 332, 284, 251, 356, 454, 323, 70, 105, 300, 334]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397,
        365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58,
        132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
# BGR base color and reflectivity for each material.
MATERIALS = {
    "bevel": ((24, 21, 19), 0.78),
    "top": ((37, 34, 32), 0.93),
    "carbon": ((28, 26, 25), 0.78),
    "temple": ((15, 13, 12), 0.37),
    "glass": ((19, 16, 14), 1.34),
    "shell": ((21, 19, 18), 0.51),
    "cheek": ((29, 26, 25), 0.64),
    "nose": ((15, 13, 13), 0.48),
    "jaw": ((12, 11, 11), 0.32),
    "lower": ((31, 28, 27), 0.65),
    "chin": ((17, 15, 14), 0.40),
}


@dataclass
class Pose:
    projection: np.ndarray
    points: np.ndarray
    width: float

    @property
    def oval(self):
        return self.points[OVAL]


def run_ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *map(str, args)],
        check=True,
    )


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def source_format(info):
    video = next(s for s in info["streams"] if s["codec_type"] == "video"
                 and not s.get("disposition", {}).get("attached_pic"))
    avg = Fraction(video.get("avg_frame_rate", "0/1").replace("0/0", "0/1"))
    nominal = Fraction(video.get("r_frame_rate", "0/1").replace("0/0", "0/1"))
    # Some WebM files report their millisecond timebase as the average FPS.
    fps = nominal if nominal > 0 else avg
    if fps <= 0 or fps > 240:
        raise ValueError("No se pudo determinar una frecuencia de video compatible.")
    side_data = video.get("side_data_list", [])
    angle = next((data["rotation"] for data in side_data if "rotation" in data), 0)
    width, height = video["width"], video["height"]
    if abs(round(angle)) % 180 == 90:
        width, height = height, width
    sar = video.get("sample_aspect_ratio", "1:1")
    if sar in ("0:1", "N/A"):
        sar = "1:1"
    if abs(round(angle)) % 180 == 90:
        sar = ":".join(reversed(sar.split(":")))
    return video["index"], width, height, fps, sar.replace(":", "/")


def decode_frames(path, start, stream_index, width, height, fps, frame_count):
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", str(start), "-i", str(path), "-map", f"0:{stream_index}",
        "-an", "-sn", "-vf", f"fps={fps}:start_time=0:round=up:eof_action=pass",
        "-frames:v", str(frame_count), "-pix_fmt", "bgr24", "-threads:v", "1",
        "-f", "rawvideo", "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for number in range(frame_count):
                data = process.stdout.read(width * height * 3)
                if len(data) != width * height * 3:
                    raise ValueError(
                        f"Solo se pudieron leer {number} de {frame_count} fotogramas. "
                        "Elige un inicio con cinco segundos disponibles."
                    )
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
            if process.wait():
                raise ValueError("FFmpeg no pudo decodificar el clip.")
        finally:
            if process.poll() is None:
                process.kill()


def estimate_pose(landmarks, canonical, width, height):
    points = np.array([(p.x * width, p.y * height) for p in landmarks])
    oval = points[OVAL]
    face_width = float(np.ptp(oval[:, 0]))
    if not np.isfinite(points).all() or face_width < 26:
        return None

    targets = points[ANCHORS]
    fit = np.linalg.lstsq(canonical, targets, rcond=None)[0]
    # Reweight once to reduce the influence of noisy temple and brow anchors.
    error = np.linalg.norm(canonical @ fit - targets, axis=1)
    weights = np.sqrt(np.minimum(1.0, face_width * 0.04 / np.maximum(error, 0.01)))
    fit = np.linalg.lstsq(canonical * weights[:, None], targets * weights[:, None], rcond=None)[0]
    error = np.linalg.norm(canonical @ fit - targets, axis=1)
    if np.median(error) > 0.065 * face_width:
        return None
    return Pose(fit, points, face_width)


def track(frames, model, canonical, fps):
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for i, frame in enumerate(frames):
            height, width = frame.shape[:2]
            scale = min(1.0, 960 / max(width, height))
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(1000 * i / fps)
            )
            yield (estimate_pose(result.face_landmarks[0], canonical, width, height)
                   if result.face_landmarks else None)


def smooth_projection(poses, index, mesh, radius):
    pose = poses[index]
    weights = [1.0]
    projections = [pose.projection]
    reference = mesh @ pose.projection
    for direction in (-1, 1):
        for step in range(1, radius + 1):
            neighbor = index + step * direction
            if not 0 <= neighbor < len(poses) or poses[neighbor] is None:
                break
            other = poses[neighbor]
            motion = np.median(np.linalg.norm(mesh @ other.projection - reference, axis=1))
            if motion > pose.width * 0.15:
                break
            weight = math.exp(-0.5 * (step / (radius * 0.65)) ** 2
                              -0.5 * (motion / (pose.width * 0.065)) ** 2)
            projections.append(other.projection)
            weights.append(weight)
    return np.average(projections, axis=0, weights=weights)


class Visor:
    def __init__(self, path):
        asset = json.loads(path.read_text(encoding="utf-8"))
        xyz = np.asarray(asset["vertices"], dtype=float)
        self.mesh = np.column_stack([xyz, np.ones(len(xyz))])
        self.faces = []
        for face in asset["faces"]:
            indices = np.array(face["vertices"])
            a, b, c = xyz[indices[:3]]
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal)
            self.faces.append((indices, normal, face["material"]))

    def render(self, frame, pose, projection):
        screen = self.mesh @ projection
        # The landmark envelope backs the shell with opaque material when the
        # person's jaw or cheek protrudes beyond the standardized model.
        center = np.mean(pose.oval, axis=0)
        backing = center + (pose.oval - center) * 1.022
        bounds = np.concatenate([screen, backing])
        height, width = frame.shape[:2]
        x0, y0 = np.maximum(0, np.floor(bounds.min(axis=0)).astype(int) - 2)
        x1, y1 = np.minimum([width, height], np.ceil(bounds.max(axis=0)).astype(int) + 3)
        if x1 <= x0 or y1 <= y0:
            return np.zeros_like(frame)

        supersample = 2
        size = ((x1 - x0) * supersample, (y1 - y0) * supersample)
        canvas = np.zeros((size[1], size[0], 4), np.uint8)
        origin = np.array([x0, y0])
        contour = np.rint((backing - origin) * supersample).astype(np.int32)
        cv2.fillConvexPoly(canvas, cv2.convexHull(contour), (10, 9, 9, 255))
        pixels = np.rint((screen - origin) * supersample).astype(np.int32)

        camera_right = projection[:3, 0].copy()
        camera_right /= np.linalg.norm(camera_right)
        camera_up = -projection[:3, 1]
        camera_up = camera_up - np.dot(camera_up, camera_right) * camera_right
        camera_up /= np.linalg.norm(camera_up)
        view = np.cross(camera_right, camera_up)
        depth = self.mesh[:, :3] @ view

        # Broad studio reflections are evaluated in camera coordinates.
        grid_y, grid_x = np.ogrid[:size[1], :size[0]]
        u = (grid_x / supersample + x0 - center[0]) / pose.width
        v = (grid_y / supersample + y0 - center[1]) / pose.width
        softbox = np.exp(-((1.16 * u + 0.47 * v + 0.12) / 0.37) ** 2
                         -((v + 0.44) / 0.89) ** 2)
        strip = np.exp(-((v + 0.14 + 0.19 * u) / 0.054) ** 2
                       -((u + 0.03) / 0.51) ** 4)
        bounce = np.exp(-((u - 0.34) / 0.28) ** 2 - ((v - 0.32) / 0.62) ** 2)
        for indices, normal, material in sorted(self.faces, key=lambda f: depth[f[0]].mean()):
            front = float(normal @ view)
            if front <= 0:
                continue
            surface = np.zeros(canvas.shape[:2], np.uint8)
            polygon = pixels[indices]
            cv2.fillConvexPoly(surface, polygon, 255)
            if material == "glass":
                # The polished insert sits inside a narrow, opaque gasket.
                canvas[surface != 0] = (10, 9, 9, 255)
                inset = polygon.mean(axis=0) + (polygon - polygon.mean(axis=0)) * [0.983, 0.915]
                surface.fill(0)
                cv2.fillConvexPoly(surface, np.rint(inset).astype(np.int32), 255)
            ys, xs = np.nonzero(surface)
            if not len(xs):
                continue
            reflect = 2.0 * front * normal - view
            light = max(0.0, float(reflect @ (-0.40 * camera_right + 0.35 * camera_up + 0.85 * view)))
            base, gloss = MATERIALS[material]
            highlight = gloss * ((11 + 48 * light ** 2) * softbox[ys, xs]
                                 + (4 + 9 * front) * bounce[ys, xs])
            if material == "glass":
                highlight += (26 + 18 * light) * strip[ys, xs]
            if material == "bevel":
                highlight += 9 * max(0.0, float(normal @ camera_up))
            canvas[ys, xs, :3] = np.clip(
                np.asarray(base) + highlight[:, None] * np.array([1.16, 1.04, 0.92]), 0, 255
            ).astype(np.uint8)
            canvas[ys, xs, 3] = 255

        # Downsampling a premultiplied layer only antialiases the outer edge.
        layer = cv2.resize(canvas, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        roi = frame[y0:y1, x0:x1]
        alpha = layer[:, :, 3:4].astype(np.uint16)
        composite = layer[:, :, :3].astype(np.uint16) + (roi * (255 - alpha) + 127) // 255
        result = frame.copy()
        result[y0:y1, x0:x1] = np.minimum(composite, 255).astype(np.uint8)
        return result


def encode(path, start, width, height, fps, sar, pairs, temp, audio_mode):
    # Feed one side-by-side stream to FFmpeg and crop its right half for the demo.
    stage_demo, stage_comparison = temp / "demo_encoded.mp4", temp / "comparison_encoded.mp4"
    pix_fmt = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
    preset = ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-bf", "0",
              "-pix_fmt", pix_fmt, "-video_track_timescale", str(fps.numerator)]
    audio = ["-map", "1:a:0", "-c:a", audio_mode] if audio_mode else []
    if audio_mode == "aac":
        audio += ["-b:a", "192k"]
    seek = ["-ss", str(start)] if start else []
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width * 2}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", *seek, "-i", str(path),
        "-filter_complex", (f"[0:v]setsar={sar},split=2[wide][right];"
                            f"[right]crop={width}:{height}:{width}:0:exact=1[demo]"),
        "-map", "[demo]", *audio, *preset, "-t", str(DURATION), str(stage_demo),
        "-map", "[wide]", *audio, *preset, "-t", str(DURATION), str(stage_comparison),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for original, masked in pairs:
                process.stdin.write(np.concatenate([original, masked], axis=1).tobytes())
            process.stdin.close()
            if process.wait():
                raise ValueError("FFmpeg no pudo codificar los MP4.")
        finally:
            if process.poll() is None:
                process.kill()
    return stage_demo, stage_comparison


def finalize(encoded, destination, fps, frame_count, credit):
    # Only the final sample is shortened for fractional frame rates.
    last_pts = (frame_count - 1) * fps.denominator
    last_duration = DURATION * fps.numerator - last_pts
    temp_file = encoded.with_name(destination.name)
    args = ["-i", encoded, "-map", "0", "-c", "copy", "-map_metadata", "-1"]
    if last_duration != fps.denominator:
        args += ["-bsf:v", f"setts=duration='if(eq(PTS,{last_pts}),{last_duration},DURATION)'"]
    if credit:
        args += ["-metadata", f"comment={credit}"]
    run_ffmpeg(*args, "-movflags", "+faststart", temp_file)
    temp_file.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="Video de entrada. Si se omite, usa input/.")
    parser.add_argument("--start", type=float, default=0, help="Segundo inicial del recorte.")
    parser.add_argument("--portrait", type=Path, help="Retrato JPG o PNG para sustituir el visor.")
    parser.add_argument("--full-portrait", action="store_true",
                        help="Anima la foto completa y conserva su pelo, ropa y fondo.")
    parser.add_argument("--keep-posture", action="store_true",
                        help="Integra el rostro y pelo del retrato en la postura del video.")
    parser.add_argument("--portrait-outfit", action="store_true",
                        help="Transfiere también la ropa visible en el retrato.")
    parser.add_argument("--foreground", type=Path,
                        help="Máscara gris de un elemento fijo del video que queda delante del pelo.")
    parser.add_argument("--jaw-padding", type=float, default=0,
                        help="Extensión de la mandíbula como fracción del ancho facial, para barba visible.")
    parser.add_argument("--output", type=Path, help="Directorio de resultados.")
    args = parser.parse_args()
    if args.full_portrait and (args.portrait is None or args.jaw_padding):
        parser.error("--full-portrait requiere --portrait y usa la mandíbula de la foto.")
    if args.keep_posture and (args.portrait is None or args.jaw_padding or args.full_portrait):
        parser.error("--keep-posture requiere --portrait y usa el encuadre del video.")
    if args.foreground is not None and not args.keep_posture:
        parser.error("--foreground solo se usa con --keep-posture.")
    if args.portrait_outfit and not args.keep_posture:
        parser.error("--portrait-outfit requiere --keep-posture.")
    if args.output is None:
        args.output = ROOT / "output"
        if args.portrait:
            if args.keep_posture:
                args.output /= "outfit" if args.portrait_outfit else "posture"
            else:
                args.output /= "full_portrait" if args.full_portrait else "portrait"
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start debe ser un número finito mayor o igual a cero.")
    if not 0 <= args.jaw_padding <= 0.15 or (args.jaw_padding and args.portrait is None):
        parser.error("--jaw-padding admite valores entre 0 y 0.15 en modo retrato.")
    if args.input is None:
        candidates = [p for p in (ROOT / "input").glob("*")
                      if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")]
        if len(candidates) != 1:
            parser.error("Indica el video de entrada si input/ no contiene exactamente un video.")
        args.input = candidates[0]
    if not args.input.is_file():
        parser.error(f"No se encontró el video {args.input}.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("Instala FFmpeg y añade ffmpeg y ffprobe a PATH.")
    args.output.mkdir(parents=True, exist_ok=True)
    destinations = [args.output / name for name in ("demo_5s.mp4", "comparison_5s.mp4")]
    if args.input.resolve() in [path.resolve() for path in destinations]:
        parser.error("La entrada y las salidas deben ser archivos distintos.")

    model = ROOT / "assets" / "face_landmarker.task"
    if not model.is_file():
        parser.error("Falta assets/face_landmarker.task. Consulta el README.")
    canonical_path = ROOT / "assets" / "canonical_face_model.obj"
    with canonical_path.open(encoding="utf-8") as file:
        xyz = np.array([line.split()[1:] for line in file if line.startswith("v ")], dtype=float)
    canonical = np.column_stack([xyz[ANCHORS], np.ones(len(ANCHORS))])
    if args.portrait:
        from animate_portrait import Portrait

        portrait = Portrait(args.portrait, model, canonical_path, OVAL, args.jaw_padding)
    else:
        visor = Visor(ROOT / "assets" / "visor.json")

    info = probe(args.input)
    stream, width, height, fps, sar = source_format(info)
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    audio_mode = None
    if audio:
        audio_mode = "aac"
        if (args.start == 0 and audio.get("codec_name") == "aac"
                and audio.get("start_time") == "0.000000"
                and float(audio.get("duration", "inf")) <= DURATION):
            audio_mode = "copy"
    credit = info["format"].get("tags", {}).get("comment", "")
    count = math.ceil(DURATION * fps)
    geometry = (args.input, args.start, stream, width, height, fps, count)
    with closing(decode_frames(*geometry)) as frames:
        poses = list(track(frames, model, canonical, fps))
    lost = sum(pose is None for pose in poses)
    radius = max(1, round(float(fps) * 0.069))
    if args.full_portrait or args.keep_posture:
        from animate_portrait import FullPortrait

        canonical_mesh = np.column_stack([xyz, np.ones(len(xyz))])
        scene = FullPortrait(portrait, poses, canonical_mesh, ANCHORS)
        if args.keep_posture:
            from posture_portrait import PosturePortrait

            foreground = None
            if args.foreground is not None:
                foreground = cv2.imdecode(np.fromfile(args.foreground, np.uint8), cv2.IMREAD_GRAYSCALE)
                if foreground is None:
                    parser.error("No se pudo leer la máscara de primer plano.")
            with closing(decode_frames(*geometry)) as frames:
                scene = PosturePortrait(scene, ROOT / "assets" / "selfie_multiclass.tflite",
                                        frames, poses, canonical_mesh, ANCHORS, smooth_projection,
                                        foreground, args.portrait_outfit)
        else:
            width, height, sar = scene.width, scene.height, "1/1"

    def frame_pairs(frames):
        for i, (frame, pose) in enumerate(zip(frames, poses, strict=True)):
            if args.full_portrait:
                yield scene.fit_original(frame), scene.render(frame, poses, i)
            elif args.keep_posture:
                yield frame, scene.render(frame, poses, i)
            elif pose is None:
                # If the face cannot be located, covering the entire frame
                # avoids revealing it at a stale position or after a cut.
                yield frame, np.zeros_like(frame)
            elif args.portrait:
                yield frame, portrait.render(frame, poses, i)
            else:
                projection = smooth_projection(poses, i, visor.mesh, radius)
                yield frame, visor.render(frame, pose, projection)

    with tempfile.TemporaryDirectory(prefix=".visor-", dir=args.output) as work:
        with closing(decode_frames(*geometry)) as frames:
            encoded = encode(args.input, args.start, width, height, fps, sar, frame_pairs(frames),
                             Path(work), audio_mode)
        for stage, destination in zip(encoded, destinations, strict=True):
            finalize(stage, destination, fps, count, credit)
    inactive = "sin animación" if args.full_portrait else "ocultos"
    print(f"{width}x{height} · {fps} FPS · {count} fotogramas · {lost} {inactive} por pérdida de seguimiento.")
    for destination in destinations:
        print(destination)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, StopIteration, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Error: {error}") from error
