import sys, cv2, torch, numpy as np
sys.path.insert(0, '.')
from lib.models.preproc import detector as D
cap = cv2.VideoCapture(sys.argv[1]); fps = cap.get(5)
det = D.DetectionModel('cuda')
raw, kept = [], []
with torch.no_grad():
    while True:
        ok, img = cap.read()
        if not ok: break
        b = det.bbox_model.predict(img, device='cuda', classes=0, conf=D.BBOX_CONF, save=False, verbose=False)[0].boxes.xyxy
        raw.append(len(b))
        n0 = len(det.tracking_results['id']); det.track(img, fps, 0); kept.append(len(det.tracking_results['id']) - n0)
ids = np.array(det.tracking_results['id']); u, c = np.unique(ids, return_counts=True)
print('YOLO detections/frame (conf>=0.5): mean %.1f min %d max %d' % (np.mean(raw), min(raw), max(raw)))
print('after >=6 visible joints filter : mean %.1f' % np.mean(kept))
print('tracks before length filter: %d, of which >=30 frames: %d' % (len(u), (c >= 30).sum()))
fr = np.array(det.tracking_results['frame_id'])
keep = np.isin(ids, u[c >= 30])
print('persons/frame after dropping <30-frame tracks: mean %.1f' % (np.bincount(fr[keep], minlength=len(raw)).mean()))
for thr in [10, 20]:
    keep = np.isin(ids, u[c >= thr]); print('  if min track length were %d: mean %.1f/frame, %d tracks' % (thr, np.bincount(fr[keep], minlength=len(raw)).mean(), (c >= thr).sum()))
print('track length histogram:', np.histogram(c, bins=[1,5,10,20,30,60,100,163])[0].tolist(), 'bins 1-5-10-20-30-60-100-163')
