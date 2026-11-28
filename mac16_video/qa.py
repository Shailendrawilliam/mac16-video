"""Face-consistency QA: ArcFace cosine similarity of every video frame vs. a reference face.

  mac16-qa --ref scene.jpg clip.mp4 [clip2.mp4 ...]   # standalone scoring

Models (CPU, OpenCV dnn, no extra pip packages), in ./weights or $MAC16_QA_WEIGHTS:
  arcfaceresnet100-8.onnx              ONNX Model Zoo ArcFace ResNet100 (Apache-2.0 listed)
  face_detection_yunet_2023mar.onnx    OpenCV Zoo YuNet detector (MIT)
Download: scripts/download_qa_models.sh

A frame is "bad" when no face is found or its similarity is below the threshold.
ArcFace similarity drops with head rotation even for the same person (0.95 frontal -> ~0.45 at
|yaw| 0.6 in a requested head turn), so turned frames (|yaw| > YAW_LIMIT, from the YuNet landmarks)
are judged against threshold - PROFILE_MARGIN instead. Other people score <= 0.37 even frontal.
A clip passes when the share of bad frames is at most max_bad.
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(os.environ.get("MAC16_QA_WEIGHTS", Path(__file__).resolve().parent.parent / "weights"))
ARCFACE = "arcfaceresnet100-8.onnx"
YUNET = "face_detection_yunet_2023mar.onnx"

# insightface 112x112 template: subject's right eye, left eye, nose, right/left mouth corner
# (same order as YuNet landmarks).
YAW_LIMIT = 0.35       # |nose offset from eye midpoint| / eye distance
PROFILE_MARGIN = 0.2   # turned frames: threshold - 0.2

_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class FaceQA:
    def __init__(self, ref_image, det_score=0.6):
        for f in (ARCFACE, YUNET):
            if not (WEIGHTS / f).exists():
                raise SystemExit(f"[mac16-qa] missing {WEIGHTS / f}: run scripts/download_qa_models.sh")
        self.det = cv2.FaceDetectorYN.create(str(WEIGHTS / YUNET), "", (320, 320), det_score)
        self.net = cv2.dnn.readNetFromONNX(str(WEIGHTS / ARCFACE))
        img = cv2.imread(str(ref_image))
        if img is None:
            raise SystemExit(f"[mac16-qa] cannot read reference image {ref_image}")
        self.ref = self.embed(img)
        if self.ref is None:
            raise SystemExit(f"[mac16-qa] no face found in reference image {ref_image}")

    def _face(self, bgr):
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])  # largest face
        return f[4:14].reshape(5, 2).astype(np.float32)

    @staticmethod
    def yaw(lm):
        eye_mid = (lm[0] + lm[1]) / 2
        return float((lm[2][0] - eye_mid[0]) / max(np.linalg.norm(lm[1] - lm[0]), 1e-6))

    def embed(self, bgr, with_yaw=False):
        lm = self._face(bgr)
        if lm is None:
            return (None, None) if with_yaw else None
        M, _ = cv2.estimateAffinePartial2D(lm, _TEMPLATE, method=cv2.LMEDS)
        crop = cv2.warpAffine(bgr, M, (112, 112), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (112, 112), swapRB=True)  # RGB, 0-255, NCHW
        self.net.setInput(blob)
        e = self.net.forward()[0].astype(np.float64)
        e /= np.linalg.norm(e)
        return (e, self.yaw(lm)) if with_yaw else e

    def score_video(self, path, stride=1):
        """[(similarity or None, yaw or None)] per sampled frame."""
        cap = cv2.VideoCapture(str(path))
        scores, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                e, y = self.embed(frame, with_yaw=True)
                scores.append((None, None) if e is None else (float(e @ self.ref), y))
            i += 1
        cap.release()
        if not scores:
            raise RuntimeError(f"[mac16-qa] no frames read from {path}")
        return scores


def verdict(scores, threshold=0.6, max_bad=0.1):
    def is_bad(s, y):
        if s is None:
            return True
        return s < (threshold - PROFILE_MARGIN if abs(y) > YAW_LIMIT else threshold)
    bad = [i for i, (s, y) in enumerate(scores) if is_bad(s, y)]
    found = [s for s, _ in scores if s is not None]
    turned = sum(1 for s, y in scores if s is not None and abs(y) > YAW_LIMIT)
    return {
        "passed": len(bad) / len(scores) <= max_bad,
        "frames": len(scores),
        "bad_frames": len(bad),
        "bad_fraction": round(len(bad) / len(scores), 3),
        "no_face_frames": len(scores) - len(found),
        "turned_frames": turned,
        "min": round(min(found), 3) if found else None,
        "median": round(float(np.median(found)), 3) if found else None,
        "mean": round(float(np.mean(found)), 3) if found else None,
        "threshold": threshold,
        "profile_threshold": round(threshold - PROFILE_MARGIN, 3),
        "max_bad": max_bad,
        "bad_frame_index": bad,
    }


def main():
    ap = argparse.ArgumentParser(description="ArcFace face-consistency score of videos vs. a reference image")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--ref", required=True, help="reference face image (usually the I2V --image)")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--max-bad", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--json", action="store_true", help="print full JSON per video")
    a = ap.parse_args()
    qa = FaceQA(a.ref)
    for v in a.videos:
        r = verdict(qa.score_video(v, a.stride), a.threshold, a.max_bad)
        if a.json:
            print(json.dumps({"video": v, **r}))
        else:
            print(f"{'PASS' if r['passed'] else 'FAIL'}  median {r['median']}  min {r['min']}  "
                  f"bad {r['bad_frames']}/{r['frames']} (no face {r['no_face_frames']}, turned {r['turned_frames']})  {v}")


if __name__ == "__main__":
    main()
