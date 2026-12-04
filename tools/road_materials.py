"""Deterministic material controls for the stereo restoration benchmark.

Mud uses the transmission, scene blur and color mixture of JannLi's add_mud.
Grime uses the attenuation/scattering equation of ReDNet. Pattern geometry,
fixed coverage, insect proxy and the local clean exterior are team adaptations.
"""
import hashlib
import math

import cv2
import numpy as np

from road_drops import contaminate


def noise_field(rng, shape, spacing_x, spacing_y):
    h, w = shape
    coarse = rng.standard_normal((max(2, math.ceil(h / spacing_y)),
                                 max(2, math.ceil(w / spacing_x)))).astype(np.float32)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)


def impact_field(rng, shape, fraction):
    h, w = shape
    field = np.zeros(shape, np.float32)
    count = max(4, round(fraction * h * w / 1000))
    for _ in range(count):
        x, y = rng.integers(w), rng.integers(h)
        size = rng.uniform(6, 17)
        angle = rng.uniform(-45, 45)
        # Elongated translucent streak, dense impact core, secondary flecks.
        cv2.ellipse(field, (x, y), (int(3.2*size), int(size)), angle, 0, 360, 0.42, -1)
        cv2.ellipse(field, (x, y), (int(size), int(size*.65)), angle, 0, 360, 1.0, -1)
        for _ in range(8):
            dx, dy = rng.normal(0, size*1.6, 2)
            cv2.circle(field, (int(x+dx), int(y+dy)), int(rng.integers(2,6)), .65, -1)
    return cv2.GaussianBlur(field, (0,0), 2.6) + 0.025*noise_field(rng, shape, 8, 8)


def soil(rgb, frame_id, material, coverage_pct, side, *, diagnostics=None):
    if material == "water":
        return contaminate(rgb, frame_id, side=side, coverage_pct=coverage_pct, diagnostics=diagnostics)
    if material not in ("mud", "grime", "insect") or coverage_pct not in (5,15):
        raise ValueError("Unknown condition")
    key = f"v1|{frame_id}|{material}|{coverage_pct}|{side}|0"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    h,w = rgb.shape[:2]
    fraction = coverage_pct/100
    if material == "insect":
        field = impact_field(rng,(h,w),fraction)
    elif material == "grime":
        field = noise_field(rng,(h,w),100,19) + .45*noise_field(rng,(h,w),10,8)
    else:
        field = noise_field(rng,(h,w),41,35) + .28*noise_field(rng,(h,w),11,9)
    roi = np.s_[:h-h%4,:w-w%4]
    low,high = np.quantile(field[roi], [1-fraction,1-fraction*.09])
    mask = field >= low
    strength = np.where(mask,.05+.95*np.clip((field-low)/max(high-low,1e-6),0,1),0).astype(np.float32)
    if diagnostics is not None:
        diagnostics["strength"] = strength
        diagnostics["displacement_px"] = np.zeros_like(strength)
    a = strength[:,:,None]
    scene = rgb.astype(np.float32)
    if material == "grime":
        attenuation = rng.uniform(1.8,1.8+1/3)
        scattering = rng.uniform(.9,1.1)
        illumination = scene.mean(2,keepdims=True)*rng.uniform(.9,1.1,3)
        mixed = scene + a * (255*scattering-illumination*attenuation)
    elif material == "mud":
        pigment = np.array([63,42,20])*rng.uniform(.45,1.8)*.9+scene.mean()*.1
        blurred = cv2.GaussianBlur(scene,(0,0),15)
        mixed = (scene*(1-a)+blurred*a)*(1-a)+pigment*a
    else:
        pigment = rng.uniform((53,44,18),(109,86,46))
        mixed = scene*(1-a)+pigment*a
    dirty = np.rint(mixed).clip(0,255).astype(np.uint8)
    if abs(mask[roi].mean()-fraction)>.01:
        raise ValueError("Material coverage outside tolerance")
    return dirty,mask,dict(seed=seed,seed_key=key,coverage=float(mask[roi].mean()),
                          material=material,renderer="sunny_materials_v1")
