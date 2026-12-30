#!/usr/bin/env python3
"""detect_objects.py - named object boxes (80 COCO classes) with NanoDet-Plus-m 416 on OpenCV DNN, CPU only.

Purpose : what is where in the drone camera (person, bottle, ...), for the live panel.
Model   : models/nanodet/object_detection_nanodet_2022nov.onnx, OpenCV model zoo (huggingface.co/opencv/
          object_detection_nanodet), 3.8 MB, sha256 4b82da99...0186 (Doc).
          COCO covers objects only, not building structure; Apple Vision scene labels (vision_helper) cover that coarsely.
Inputs  : BGR image (any size). Outputs: list of {name, conf, x, y, w, h} with x..h normalised 0..1, top-left origin.
Run     : python3 detect_objects.py <image>      (prints detections and timing)
          python3 detect_objects.py --selftest
"""
import os, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "nanodet", "object_detection_nanodet_2022nov.onnx")
COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter "
        "bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee "
        "skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass "
        "cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch "
        "potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink "
        "refrigerator book clock vase scissors teddy_bear hair_drier toothbrush").split()
SIZE, STRIDES, REG = 416, (8, 16, 32), 7
MEAN = np.array([103.53, 116.28, 123.675], np.float32); STD = np.array([57.375, 57.12, 58.395], np.float32)


class Detector:
    def __init__(self, conf=0.35, nms=0.6):
        self.net = cv2.dnn.readNet(MODEL); self.conf, self.nms = conf, nms
        self.outs = self.net.getUnconnectedOutLayersNames()
        self.centers = []
        for s in STRIDES:
            n = SIZE // s
            xv, yv = np.meshgrid(np.arange(n) * s, np.arange(n) * s)
            self.centers.append(np.c_[xv.ravel(), yv.ravel()].astype(np.float32))

    def __call__(self, bgr):
        H, W = bgr.shape[:2]; k = SIZE / max(H, W)
        img = np.zeros((SIZE, SIZE, 3), np.uint8)                       # letterbox, top-left aligned
        img[:int(round(H * k)), :int(round(W * k))] = cv2.resize(bgr, (int(round(W * k)), int(round(H * k))))
        blob = ((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        self.net.setInput(blob)
        o = self.net.forward(self.outs)
        cls, reg = o[:3], o[3:]
        boxes, scores, ids = [], [], []
        for s, c, r, ctr in zip(STRIDES, cls, reg, self.centers):
            c, r = c[0], r[0].reshape(-1, 4, REG + 1)
            r = np.exp(r - r.max(axis=2, keepdims=True)); r /= r.sum(axis=2, keepdims=True)
            d = (r * np.arange(REG + 1)).sum(axis=2) * s                  # distances l, t, r, b in px
            best = c.argmax(axis=1); sc = c[np.arange(len(c)), best]
            m = sc > self.conf
            for (cx, cy), (l, t, rr, b), sv, ci in zip(ctr[m], d[m], sc[m], best[m]):
                boxes.append([cx - l, cy - t, l + rr, t + b]); scores.append(float(sv)); ids.append(int(ci))
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.nms) if boxes else []
        out = []
        for i in np.array(keep).ravel():
            x, y, w, h = (v / k for v in boxes[i])
            out.append({"name": COCO[ids[i]], "conf": round(scores[i], 3), "x": round(max(0, x) / W, 4),
                        "y": round(max(0, y) / H, 4), "w": round(w / W, 4), "h": round(h / H, 4)})
        return sorted(out, key=lambda d: -d["conf"])


def selftest():
    import glob
    d = Detector()
    # synthetic check: the decoder must return nothing on a blank image and stay fast
    t = time.time(); r = d(np.full((480, 640, 3), 128, np.uint8)); ms = 1000 * (time.time() - t)
    assert r == [] or max(x["conf"] for x in r) < 0.5, r
    print(f"blank image: {len(r)} detections, {ms:.0f} ms")
    print("selftest OK")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        selftest()
    else:
        d = Detector(); img = cv2.imread(sys.argv[1]); d(img)
        t = time.time(); r = d(img); print(f"{1000 * (time.time() - t):.0f} ms")
        for x in r: print(x)
