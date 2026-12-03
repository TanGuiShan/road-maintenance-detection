r"""
prepare_yolo_dataset.py - turns your hand labels into a YOLO training folder.

WHY CROP?  Markings live only in the bottom third of the frame. We cut each frame to the road strip
(y >= CROP_Y) so the model sees the road at higher resolution and never learns from sky/buildings.

SPLIT (this is the important part for a fair report):
  train = seg1, seg2, seg5     the model learns from these
  val   = seg4                 used during training only to pick the best epoch
  test  = seg3                 NEVER used in training; scored once at the end
Neighbouring frames are almost identical, so splitting by SEGMENT (not by random frame) is what keeps this honest.

Run (PowerShell, repo root):
  python scripts\prepare_yolo_dataset.py --frames ..\fyp_data\frames --labels labels\labels_seg_12.csv labels\labels_seg_3.csv labels\labels_seg_45.csv labels\labels_seg2_fix.csv --calib calibration\marina_dashcam_v1\calibration.json --out ..\fyp_data\yolo_markings
Then zip the 'yolo_markings' folder and upload it to Google Drive / Colab.
"""
import argparse, os, collections, cv2, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import video_score as v

CROP_Y = 850
SPLIT = {'seg1': 'train', 'seg2': 'train', 'seg5': 'train', 'seg4': 'val', 'seg3': 'test'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True); ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--calib', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    det = v.Detector(a.calib)
    raw, nomark = v.load_labels(a.labels)
    stats = collections.Counter()
    # same cleaning as the scorer, but WITHOUT the zone filter, so the model also sees far markings
    z = v.ZONE_Y; v.ZONE_Y = CROP_Y
    gt = v.clean_labels(raw, det.vpx, stats); v.ZONE_Y = z
    counts = collections.Counter()
    for f, boxes in sorted(gt.items()):
        seg = f.split('_')[0]
        if seg not in SPLIT: continue
        img = cv2.imread(os.path.join(a.frames, f))
        if img is None: print('missing', f); continue
        H, W = img.shape[:2]
        crop = img[CROP_Y:]; ch = crop.shape[0]
        d = os.path.join(a.out, SPLIT[seg]); os.makedirs(os.path.join(d, 'images'), exist_ok=True); os.makedirs(os.path.join(d, 'labels'), exist_ok=True)
        cv2.imwrite(os.path.join(d, 'images', f), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for (x, y, w, h) in boxes:
            y0 = max(y, CROP_Y) - CROP_Y; y1 = min(y + h, H) - CROP_Y
            x0 = max(x, 0); x1 = min(x + w, W)
            if x1 - x0 < 5 or y1 - y0 < 5: continue
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / ch:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / ch:.6f}")
        open(os.path.join(d, 'labels', f.rsplit('.', 1)[0] + '.txt'), 'w').write('\n'.join(lines))   # empty file = no markings
        counts[SPLIT[seg], 'frames'] += 1; counts[SPLIT[seg], 'boxes'] += len(lines)
    open(os.path.join(a.out, 'data.yaml'), 'w').write("path: /content/yolo_markings\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: marking\n")
    print("label cleaning:", dict(stats)); print(dict(counts))
    print("done ->", a.out)

if __name__ == '__main__':
    main()
