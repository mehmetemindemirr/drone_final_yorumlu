"""Pad dedektoru.

PadDetector  : ana gorevin bagimli oldugu SOYUT arayuz (Protocol).
HsvPadDetector: HSV renk + sekil filtresiyle calisan somut gerceklestirme.

Ana gorev sadece PadDetector'u bilir. Yarin YOLO tabanli bir dedektor yazilirsa,
ana gorev koduna dokunmadan onunla degistirilir.

Bu modul ROS, abonelik, zamanlayici, global durum ICERMEZ. Cagrilinca bir goruntuyu
isler ve sonucu dondurur; baska bir sey yapmaz.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Protocol, Sequence, Tuple
""" burada Sequence sıralı eleman koleksiyonlarını ifade eder. tuple da olabilir liste de olabilir.
Protocol ise -> bir interface tir. bizim ana görevimiz iniş alanı tespit etmek istiyor ama bunu
bilmek zorunda değil.
Optional -> bir değerin boş olabilmesine izin veren tip tanımıdır. 
"""
import cv2
import numpy as np

from .analysis import Candidate, ShapeAnalyzer
from .imaging import downscale_to_width, ensure_bgr
from .models import BLUE, RED, ColorProfile, DetectionHint, DetectorConfig, PadDetection
from .segmentation import ColorSegmenter


class DetectionStats:
    """Dedektorun neden aday ELEDIGINI sayar (teshis icin). Karar vermez, davranisi degistirmez.

    Renk basina: islenen kare, aday cikmayan kare, aday sayisi, kabul, kapi basina elenme ve
    elenen en BUYUK adayin olculeri (esige ne kadar yakin kaldigini gosterir).
    Bir aday birden fazla kapida kalabilir; sayaclar kapi basinadir.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.frames: Counter = Counter()
        self.empty: Counter = Counter()
        self.cands: Counter = Counter()
        self.accepted: Counter = Counter()
        self.mask_frac: Dict[str, float] = {}
        self.fail: Dict[str, Counter] = {}
        self.biggest: Dict[str, Tuple[float, Candidate, Tuple[str, ...]]] = {}

    def frame(self, color: str, n_candidates: int, mask_fraction: float) -> None:
        self.frames[color] += 1
        self.cands[color] += n_candidates
        if n_candidates == 0:
            self.empty[color] += 1
        self.mask_frac[color] = self.mask_frac.get(color, 0.0) + mask_fraction

    def accept(self, color: str) -> None:
        self.accepted[color] += 1

    def reject(self, color: str, cand: Candidate, gates: Sequence[str]) -> None:
        cnt = self.fail.setdefault(color, Counter())
        for g in gates:
            cnt[g] += 1
        cur = self.biggest.get(color)
        if cur is None or cand.area > cur[0]:
            self.biggest[color] = (cand.area, cand, tuple(gates))

    def report(self, cfg: DetectorConfig) -> str:
        if not self.frames:
            return "[DEDEKTOR] henuz kare islenmedi"
        lines: List[str] = []
        for color in sorted(self.frames):
            n = self.frames[color]
            avg = 100.0 * self.mask_frac.get(color, 0.0) / n
            lines.append(f"[DEDEKTOR] {color.upper()}: kare={n} adaysiz_kare={self.empty[color]} "
                         f"aday={self.cands[color]} kabul={self.accepted[color]} maske_orani_ort=%{avg:.2f}")
            fails = self.fail.get(color)
            if fails:
                lines.append("  eleme nedenleri: " + ", ".join(f"{k}={v}" for k, v in fails.most_common()))
            big = self.biggest.get(color)
            if big is not None:
                _, c, gates = big

                def mark(name: str) -> str:
                    return "HATA" if name in gates else "ok"
                lines.append(
                    f"  elenen en buyuk aday: yaricap={c.radius:.1f}px (>={cfg.min_radius_px:g} {mark('yaricap')}) "
                    f"dairesellik={c.circularity:.2f} (>={cfg.min_circularity:g} {mark('dairesellik')}) "
                    f"doluluk={c.solidity:.2f} (>={cfg.min_solidity:g} {mark('doluluk')}) "
                    f"eksen={c.axis_ratio:.2f} (>={cfg.min_axis_ratio:g} {mark('eksen')}) "
                    f"elips={c.ellipse_iou:.2f} (>={cfg.min_ellipse_iou:g} {mark('elips')}) "
                    f"dikdortgen={c.rect_fill:.2f} (<={cfg.max_rect_fill:g} {mark('dikdortgen')})")
        return "\n".join(lines)


class PadDetector(Protocol):
    def detect(self, image_bgr: np.ndarray,
               hint: Optional[DetectionHint] = None) -> List[PadDetection]:
        """BGR uint8 goruntudeki pad'leri, guvene gore azalan sirada dondurur."""
        ...


class HsvPadDetector:
    def __init__(self,
                 profiles: Sequence[ColorProfile] = (RED, BLUE),
                 config: Optional[DetectorConfig] = None,
                 segmenter: Optional[ColorSegmenter] = None,
                 analyzer: Optional[ShapeAnalyzer] = None):
        self._profiles = tuple(profiles)
        self._cfg = config or DetectorConfig()
        self._segmenter = segmenter or ColorSegmenter(self._cfg.morph_kernel_frac)
        self._analyzer = analyzer or ShapeAnalyzer(self._cfg.min_area_px,
                                                   self._cfg.max_candidates)
        self.stats = DetectionStats()

    @property
    def config(self) -> DetectorConfig:
        return self._cfg

    def detect(self, image_bgr: np.ndarray,
               hint: Optional[DetectionHint] = None) -> List[PadDetection]:
        ensure_bgr(image_bgr)

        h0, w0 = image_bgr.shape[:2]
        work = downscale_to_width(image_bgr, self._cfg.work_width)
        sx = work.shape[1] / w0
        sy = work.shape[0] / h0
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)

        results: List[PadDetection] = []
        for profile in self._profiles:
            mask = self._segmenter.mask(hsv, profile)
            cands = self._analyzer.analyze(mask)
            self.stats.frame(profile.name, len(cands), cv2.countNonZero(mask) / float(mask.size))
            for cand in cands:
                det = self._evaluate(cand, profile.name, sx, sy, hint)
                if det is not None:
                    self.stats.accept(profile.name)
                    results.append(det)

        results.sort(key=lambda d: d.confidence, reverse=True)
        return results

    # ------------------------------------------------------------------
    def _evaluate(self, c: Candidate, color: str, sx: float, sy: float,
                  hint: Optional[DetectionHint]) -> Optional[PadDetection]:
        cfg = self._cfg

        # --- sert filtreler (sekil) --- (hepsi olculur ki istatistik hangi kapilarin elediginii gostersin)
        failed: List[str] = []
        if c.radius < cfg.min_radius_px:
            failed.append("yaricap")
        if c.circularity < cfg.min_circularity:
            failed.append("dairesellik")
        if c.solidity < cfg.min_solidity:
            failed.append("doluluk")
        if c.axis_ratio < cfg.min_axis_ratio:
            failed.append("eksen")
        if c.ellipse_iou < cfg.min_ellipse_iou:
            failed.append("elips")
        if c.rect_fill > cfg.max_rect_fill:
            failed.append("dikdortgen")
        if failed:
            self.stats.reject(color, c, failed)
            return None

        # --- islem olcegi -> orijinal cozunurluk ---
        # Piksel-merkezi kuralinda olcek donusumu: u = (u_w + 0.5)/s - 0.5
        u = (c.center[0] + 0.5) / sx - 0.5
        v = (c.center[1] + 0.5) / sy - 0.5
        s_mean = 0.5 * (sx + sy)
        radius = c.radius / s_mean
        area = c.area / (sx * sy)

        # --- boyut ipucu (opsiyonel) ---
        size_score = 1.0
        if hint is not None and hint.expected_radius_px and hint.expected_radius_px > 0.0:
            dev = abs(radius / hint.expected_radius_px - 1.0)
            if dev > cfg.size_tolerance:
                self.stats.reject(color, c, ["boyut"])
                return None
            size_score = 1.0 - 0.5 * dev / cfg.size_tolerance

        # --- guven puani: SIRALAMA icin sezgisel; olasilik degildir ---
        shape = (min(c.circularity, 1.0) + min(c.solidity, 1.0)
                 + min(c.axis_ratio, 1.0) + min(c.ellipse_iou, 1.0)) / 4.0
        conf = shape * size_score * (cfg.border_penalty if c.touches_border else 1.0)
        if conf < cfg.min_confidence:
            self.stats.reject(color, c, ["guven"])
            return None

        return PadDetection(color=color, center_px=(u, v), radius_px=radius, area_px=area,
                            confidence=conf, circularity=c.circularity,
                            touches_border=c.touches_border)
