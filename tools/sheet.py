"""sheet.py VIDEO OUT t1,t2,... : frames tiled 3 wide at 640x360, time on each."""
import sys, cv2, numpy as np
v, out, ts = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(',')]
cap = cv2.VideoCapture(v); tiles = []
for t in ts:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
    f = cv2.resize(f if ok else np.zeros((540, 960, 3), np.uint8), (640, 360))
    cv2.putText(f, f"{int(t//60):02d}:{t%60:04.1f}", (8, 350), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2); tiles.append(f)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
