"""Refine hand-picked check points with local NCC and draw loupes for visual checking.
usage: cp.py frameA frameB out.jpg "xa,ya,xb_guess,yb_guess;..." [search]"""
import cv2, numpy as np, sys, json
A = cv2.imread(sys.argv[1], 0).astype(np.float32); B = cv2.imread(sys.argv[2], 0).astype(np.float32)
CA = cv2.imread(sys.argv[1]); CB = cv2.imread(sys.argv[2])
pts = [tuple(map(float, p.split(","))) for p in sys.argv[4].split(";")]
R = int(sys.argv[5]) if len(sys.argv) > 5 else 50; h = 20
out, tiles = [], []
def sub(c, i, j):
    # parabola fit on 3x3
    dy = (c[i+1, j] - c[i-1, j]) / 2; dx = (c[i, j+1] - c[i, j-1]) / 2
    dyy = c[i+1, j] - 2*c[i, j] + c[i-1, j]; dxx = c[i, j+1] - 2*c[i, j] + c[i, j-1]
    return (-dx/dxx if dxx < 0 else 0), (-dy/dyy if dyy < 0 else 0)
for xa, ya, xg, yg in pts:
    xa, ya = int(round(xa)), int(round(ya))
    T = A[ya-h:ya+h+1, xa-h:xa+h+1]
    x0, y0 = int(xg) - R - h, int(yg) - R - h
    W = B[max(y0,0):int(yg)+R+h+1, max(x0,0):int(xg)+R+h+1]
    c = cv2.matchTemplate(W, T, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (j, i) = cv2.minMaxLoc(c)
    ddx, ddy = sub(c, i, j) if 0 < i < c.shape[0]-1 and 0 < j < c.shape[1]-1 else (0, 0)
    xb = max(x0,0) + j + h + ddx; yb = max(y0,0) + i + h + ddy
    out.append([xa, ya, round(xb, 1), round(yb, 1), round(mx, 3)])
    def loupe(C, x, y):
        x, y = int(round(x)), int(round(y)); p = 30
        crop = cv2.copyMakeBorder(C, p, p, p, p, cv2.BORDER_CONSTANT)[y:y+2*p+1, x:x+2*p+1]
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.line(crop, (0, 122), (243, 122), (0, 0, 255), 1); cv2.line(crop, (122, 0), (122, 243), (0, 0, 255), 1)
        return crop
    t = np.hstack([loupe(CA, xa, ya), np.full((244, 6, 3), 255, np.uint8), loupe(CB, xb, yb)])
    cv2.putText(t, f"{len(out)} ncc {mx:.2f}", (4, 16), 0, 0.5, (0, 255, 255), 1)
    tiles.append(t)
rows = [np.hstack(tiles[k:k+3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[k:k+3]))) for k in range(0, len(tiles), 3)]
cv2.imwrite(sys.argv[3], np.vstack(rows))
print(json.dumps(out))
