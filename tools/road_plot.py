"""Compare two real camera observations and one shared crop of the left-view results."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _faces():
    for regular, bold, korean in (("malgun.ttf", "malgunbd.ttf", True),
                                  ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc", True),
                                  ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", False)):
        try:
            ImageFont.truetype(regular, 16)
            ImageFont.truetype(bold, 16)
        except OSError:
            continue
        return regular, bold, korean
    return None, None, False


def select_crop(left, mask):
    """Select a textured, contaminated window using only clean RGB and the generator mask."""
    height, width = mask.shape
    cw = min(width, max(64, int(round(width * .126))))
    ch = min(height, max(48, int(round(cw * .70))))
    grey = np.asarray(Image.fromarray(left).convert("L"), dtype=np.float32)
    gy, gx = np.gradient(grey)
    energy = np.minimum(np.hypot(gx, gy), 65) * mask
    # Central road area; use a fixed grid and row-major tie-break independent of outputs.
    x_starts = np.rint(np.linspace(.08 * (width-cw), .92 * (width-cw), 31)).astype(int)
    y_starts = np.rint(np.linspace(.20 * (height-ch), .84 * (height-ch), 17)).astype(int)
    sums = np.pad(energy.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))
    y, x = np.meshgrid(y_starts, x_starts, indexing="ij")
    score = sums[y+ch, x+cw] - sums[y, x+cw] - sums[y+ch, x] + sums[y, x]
    row, col = np.unravel_index(np.argmax(score), score.shape)
    return (int(x_starts[col]), int(y_starts[row]), cw, ch)


def render_road_figure(path, *, left, right, dirty, restored, mask, frame_id,
                       oracle=None, disparity=None, crop=None, native_detected=None):
    """Write a side-by-side PNG, computing whole-ROI metrics from the measured RGB."""
    left, right, dirty, restored = [np.asarray(v) for v in (left, right, dirty, restored)]
    mask = np.asarray(mask, dtype=bool)
    if oracle is not None:
        oracle = np.asarray(oracle)
    for rgb in [left, right, dirty, restored] + ([] if oracle is None else [oracle]):
        if rgb.shape != (*mask.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("All cameras/results must be uint8 RGB, same size as left mask")
    h, w = mask.shape
    rw = w - w % 4
    rh = h - h % 4
    truth = left[:rh, :rw]
    marked = mask[:rh, :rw]
    if not marked.any():
        raise ValueError("The common evaluation ROI contains no contamination")
    if crop is None:
        crop = select_crop(truth, marked)
    x, y, cw, ch = crop
    if not (0 <= x < x+cw <= rw and 0 <= y < y+ch <= rh):
        raise ValueError("Crop outside evaluation area")

    def mae(rgb):
        residual = np.abs(rgb[:rh, :rw][marked].astype(np.int16) - truth[marked])
        return float(residual.mean())

    m = {"input": mae(dirty), "automatic": mae(restored)}
    if oracle is not None:
        m["oracle_mask"] = mae(oracle)
    reg, heavy, ko = _faces()
    def tr(k, e):
        return k if ko else e

    width, margin, gap = 1500, 43, 22
    pair_w = (width - 2*margin - gap) // 2
    pair_h = round(pair_w*h/w)
    top = 140
    details = top+pair_h+36
    tiles_y = details+100
    views = [(tr("오염된 왼쪽 입력", "Contaminated input"), dirty),
             (tr("자동 스테레오 복원", "Automatic stereo"), restored)]
    if oracle is not None:
        views.append((tr("정답 마스크 제공 · 진단", "Known-mask diagnostic"), oracle))
    views.append((tr("깨끗한 왼쪽 정답", "Clean left reference"), left))
    tile_w = (width-2*margin-(len(views)-1)*gap)//len(views)
    tile_h = round(tile_w*ch/cw)
    footer = tiles_y+tile_h+(61 if native_detected is not None else 29)
    dark, subdued = "#192F40", "#42586A"
    plate = Image.new("RGB", (width,footer+86), "#F7F9FA")
    draw = ImageDraw.Draw(plate)

    @lru_cache(maxsize=None)
    def face(size, bold):
        name = heavy if bold else reg
        return ImageFont.truetype(name, size) if name else ImageFont.load_default(size=size)

    def text(px, py, value, size=21, bold=False, ink=dark):
        draw.text((px,py), value, fill=ink, font=face(size,bold), anchor="lt")

    def panel(rgb, pos, size, roi=None):
        photo = Image.fromarray(rgb)
        if roi:
            photo = photo.crop(roi)
        plate.paste(photo.resize(size, Image.Resampling.LANCZOS), pos)
        xx, yy = pos
        draw.rectangle((xx, yy, xx+size[0]-1, yy+size[1]-1), outline="#8094A2", width=1)

    stamp = frame_id.rsplit("_", 1)[-1]
    text(margin, 18, tr("DrivingStereo 실촬영 사진의 렌즈 오염 복원", "Lens-soiling restoration on real DrivingStereo images"), 39, True)
    text(margin, 75, f"Sunny  ·  {stamp}  ·  {w} × {h} px", 21, ink=subdued)
    draw.line((margin, 106, width-margin, 106), fill="#BDCAD1", width=2)
    right_x = margin+pair_w+gap
    text(margin, 112, tr("왼쪽 카메라 원본", "Original left camera"), 21, True)
    text(right_x, 112, tr("오른쪽 카메라 원본", "Original right camera"), 21, True)
    panel(left,(margin,top),(pair_w,pair_h))
    panel(right,(right_x,top),(pair_w,pair_h))
    box = (margin+round(x*pair_w/w),top+round(y*pair_h/h),
           margin+round((x+cw)*pair_w/w),top+round((y+ch)*pair_h/h))
    draw.rectangle(box, outline="#263D42", width=5)
    draw.rectangle((box[0]+1,box[1]+1,box[2]-1,box[3]-1), outline="#55FAE4", width=3)
    text(margin, details, tr("같은 왼쪽 영역 확대", "Same crop in the left view"), 29, True)
    text(margin+365, details+7, f"x={x}, y={y}   ·   {cw} × {ch} px", 20, ink=subdued)
    text(margin, details+42, tr("왼쪽에만 인공 물방울을 합성했습니다. 확대 영역은 원본의 윤곽과 오염 위치로 골랐습니다.",
                                "Synthetic drops are applied only to the left frame. Crop selection uses clean edges and soil location."),
         20, ink=subdued)
    roi = (x,y,x+cw,y+ch)
    for i,(name,rgb) in enumerate(views):
        px=margin+i*(tile_w+gap)
        text(px,tiles_y-28,name,20,True)
        panel(rgb,(px,tiles_y),(tile_w,tile_h),roi)
    if native_detected is not None:
        n = int(native_detected)
        note = tr(f"21 cm 공통 유리를 가정한 원법의 검출은 {n:,}픽셀입니다.",
                  f"The original common-glass gate at 21 cm detected {n:,} pixels.")
        if n == 0:
            note += tr(" 이 조건의 출력은 오염 입력과 같습니다.", " Its output equals the contaminated input.")
        text(margin,tiles_y+tile_h+16,note,20,False,subdued)
    draw.rectangle((0,footer,width,plate.height),fill=dark)
    text(margin,footer+15,tr("평가 영역 전체의 오염부 RGB 평균 절대오차", "RGB MAE inside contamination across the evaluation ROI"),
         22,True,"#FFFFFF")
    text(margin,footer+51,tr("0–255  ·  낮을수록 좋음", "0–255  ·  lower is better"),17,False,"#D2DFE5")
    num_labels = [tr("입력", "Input"), tr("자동 복원", "Automatic"), tr("정답 마스크", "Known mask")]
    for j,(name,value) in enumerate(zip(num_labels,m.values())):
        text(662+j*253,footer+28,f"{name}  {value:.2f}",23,True,"#FFFFFF")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plate.save(path,"PNG")
    details = {"frame_id":frame_id,"crop_xywh":list(crop),"evaluation_roi_wh":[rw,rh],
               "evaluation_mask_pixels":int(marked.sum()),"mae_mask_0_255":m}
    if disparity is not None:
        dp = np.asarray(disparity)
        if dp.shape != (h,w):
            raise ValueError("Disparity and image shapes differ")
        details["valid_disparity_pixels_in_crop"] = int(np.count_nonzero(dp[y:y+ch,x:x+cw]>0))
    return details
