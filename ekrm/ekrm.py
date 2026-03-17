import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import cupy as cp
import cupyx.scipy as sp
import cupyx.scipy.signal
import cv2
import numba
import numpy as np
from PIL import Image

from . import utils
from .constants import Channel, Colorspace, SaveAs
from .cupy.PIL import Image, ImageCms
from .cupy.sklearn.cluster import KMeans


def hex2rgb(hex_str):
    return cp.array([
        int(hex_str[i:i + 2], 16)
        for i in range(1, len(hex_str), 2)
    ]).astype(np.uint8)


class EKRM:
    def __init__(self, path):
        path = path if isinstance(path, Path) else Path(path)
        self.raw_path = path

        # 初始化路径
        self.in_dir = path.parent
        self.out_root = self.in_dir / 'output' / path.stem
        self.km_dir = (
            self.out_root /
            f'{self.cs.label}-cluster-{self.km_n}'
        )
        self.cls_dir = self.km_dir / 'current'
        self.comb_dir = self.cls_dir / 'combined-colors'

        # 创建目录
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.km_dir.mkdir(parents=True, exist_ok=True)
        self.cls_dir.mkdir(parents=True, exist_ok=True)
        self.comb_dir.mkdir(parents=True, exist_ok=True)

    @dataclass
    class Group:
        name: str
        idx: int
        color: str

        @cached_property
        def rgba(self):
            c = self.color
            if len(c.lstrip('#')) == 6:
                c = f'{c}FF'
            return hex2rgb(c)

    groups = None
    cs = Colorspace.lab
    idx_fill = 0
    km_n = 100

    def idx2rgba(self, img):
        idxs = [g.idx for g in self.groups]
        cols = [g.rgba for g in self.groups]
        idxs.append(self.idx_fill)
        cols.append(hex2rgb('#FFFFFF00'))
        idxs = cp.array(idxs)
        cols = cp.array(cols)
        mapping = cp.zeros(int(max(idxs)) + 1, dtype=cp.int_)
        for i, g in enumerate(idxs):
            mapping[g] = i
        g_idx = mapping[img]
        img = cp.array(cols)[g_idx]
        return img

    def save(self, img, path):
        path = Path(path)
        path = path if path.suffix else path.with_suffix('.png')
        # 相对路径相对于输出根目录
        if not path.is_absolute():
            path = self.out_root / path
        path.parent.mkdir(parents=True, exist_ok=True)

        if not isinstance(img, Image.Image):
            if not isinstance(img, cp.ndarray):
                img = cp.asarray(img)
            typ = None
            if typ is None:
                if img.dtype == cp.bool_:
                    typ = SaveAs.bit
                elif cp.min(img) >= 0 and cp.max(img) <= 1:
                    typ = SaveAs.gray
                elif cp.all(cp.in1d(
                        img, cp.array(
                            [g.idx for g in self.groups] +
                            [cp.nan, 0]
                        )
                )):
                    typ = SaveAs.idx
            match typ:
                case SaveAs.bit | SaveAs.gray:
                    img = img * 255
                case SaveAs.idx:
                    img = self.idx2rgba(img)
            img = Image.fromarray(img)
        img.save(str(path))

    @lru_cache(maxsize=20)
    def get_arr(self, spec):
        match spec:
            case Colorspace.rgb:
                with Image.open(self.raw_path, 'r') as img:
                    return cp.asarray(img)
            case Colorspace.lab:
                img = self.get_arr(Colorspace.rgb)
                img = Image.fromarray(img.get())
                in_prof = ImageCms.createProfile("sRGB")
                out_prof = ImageCms.createProfile("LAB")
                trans = ImageCms.buildTransformFromOpenProfiles(
                    in_prof, out_prof, "RGB", "LAB"
                )
                img = ImageCms.applyTransform(img, trans)
                img = cp.asarray(img)
                return img
            case _:
                raise NotImplementedError(f'Unknown: {spec}')

    @cached_property
    def rgb(self):
        return self.get_arr(Colorspace.rgb)

    @cached_property
    def lab(self):
        return self.get_arr(Colorspace.lab)

    def load_npz(self, path, use_np=False):
        """加载npz文件，相对路径相对于输出根目录"""
        path = Path(path)
        if not path.is_absolute():
            path = self.out_root / path
        arr = cp.load(path).npz_file
        arr = arr[arr.files[0]]
        return arr if use_np else cp.array(arr)

    @cached_property
    def n_pix(self):
        return int(np.prod(self.rgb.shape[:2]))

    @classmethod
    def c2i(cls, img):
        return utils.c2i(img)

    @classmethod
    def i2c(cls, ints, n_ch=3):
        return utils.i2c(ints, n_ch)

    def get_uniq(self, img):
        return utils.get_uniq(img)

    def km_fit(self):
        model = KMeans(
            n_clusters=self.km_n,
            random_state=8,
            max_iter=1000,
            tol=1E-10
        )
        img = self.lab
        cols, cnt = self.get_uniq(img)
        model.fit(cols, sample_weight=cnt)
        return model

    def pred(self, use_cache=True, img=None):
        arr = self.lab if img is None else img
        n_ch = arr.shape[-1]
        to_pred = arr.reshape((-1, n_ch))
        pred = self.km_fit().predict(to_pred)
        pred = pred.reshape(arr.shape[:-1])
        return pred

    @classmethod
    def to_sq(cls, data):
        n_ch = data.shape[-1]
        idxs = cp.argsort(data, axis=0)
        data = cp.take_along_axis(data, idxs, axis=0)
        n = data.shape[0]
        side = cp.ceil(cp.sqrt(n)).astype(cp.int_)
        shape = (int(side ** 2 - n), n_ch)
        data = cp.vstack((data, cp.ones(shape) * 255))
        data = data.reshape(
            (int(side), int(side), n_ch)
        ).astype(cp.uint8)
        return data

    def gen_pred_res(self, col_dir):
        pred = self.pred()
        rgb = self.rgb
        for i in range(self.km_n):
            sel = pred == i
            data = rgb[sel]
            n = data.shape[0]
            data = self.to_sq(data)
            name = (
                f'{n / self.n_pix * 10000:04.0f}'
                f'-color{i}'
            )
            self.save(data, col_dir / name)

    def get_map(self):
        files = self.cls_dir.glob(
            r'[0-9]*-*/[0-9]*-color[0-9]*.png'
        )
        files = (f'{f.parent.name}-{f.stem}' for f in files)
        pat = re.compile(r'^(\d{1,2})-.*?-\d{4}-color(\d+)$')
        files = (pat.match(f) for f in files)
        files = (f.groups() for f in files if f)
        files = (map(int, f) for f in files)
        map_dict = {
            c_idx: g_idx
            for g_idx, c_idx in files
        }
        return map_dict

    def km_eval(self, use_cache=True, img=None):
        grps = self.groups
        res_name = 'classification-result'
        res_path = self.cls_dir / f'{res_name}.npz'

        if use_cache and res_path.exists():
            return self.load_npz(
                res_path.relative_to(self.out_root)
            )

        map_dict = self.get_map()
        unmatch = list(grps)[0].idx
        mapping = cp.array(
            tuple(
                map_dict.get(i, unmatch)
                for i in range(self.km_n)
            ), dtype=cp.int_
        )
        pred = self.pred(use_cache=use_cache, image=img)
        if img is None:
            rgb = self.get_arr(Colorspace.rgb)
            comb_dict = {g.idx: [] for g in grps}
            for i in range(self.km_n):
                comb_dict[map_dict[i]].append(
                    rgb[pred == i])
            for g in grps:
                comb = comb_dict[g.idx]
                if not comb:
                    continue
                comb = np.vstack(comb)
                comb = self.to_sq(comb)
                self.save(
                    comb,
                    self.comb_dir.relative_to(
                        self.out_root
                    ) / f'{g.name}'
                )
        pred = mapping[pred]
        self.save(
            self.get_arr(Colorspace.rgb),
            self.cls_dir.relative_to(self.out_root) / 'source'
        )
        self.save(
            pred,
            self.cls_dir.relative_to(self.out_root) / res_name
        )
        return pred

    gauss_r = 5

    def get_gauss_kernel(self, r=None):
        r = self.gauss_r if r is None else r
        k_shape = r * 2
        k_sigma = r / 3
        k_x, k_y = cp.meshgrid(
            cp.arange(k_shape), cp.arange(k_shape)
        )
        k_dist = cp.sqrt(
            (k_x - r) ** 2 + (k_y - r) ** 2
        )
        k = (
            1 / cp.sqrt(2 * cp.pi) / r *
            cp.exp(-k_dist ** 2 / 2 / k_sigma ** 2)
        )
        k = k / cp.sum(k)
        k = k * 1000000000
        k = cp.round_(k).astype(cp.int_)
        return k

    def conv(self, src=None, r=None):
        r = self.gauss_r if r is None else r
        src = self.km_eval() if src is None else src
        k = self.get_gauss_kernel(r)
        max_idx = cp.zeros_like(src, dtype=cp.uint8)
        max_val = cp.zeros_like(src, dtype=cp.float64)
        r_m1 = r - 1
        for g in self.groups:
            layer = cp.equal(src, g.idx).astype(cp.float64)
            layer = sp.signal.convolve2d(
                layer, k, 'full'
            )[r_m1:-r_m1, r_m1:-r_m1]
            layer = (
                layer[:-1, :-1] + layer[1:, :-1] +
                layer[:-1, 1:] + layer[1:, 1:]
            )
            sel = layer >= max_val
            max_idx[sel] = g.idx
            max_val[sel] = layer[sel]
        return max_idx

    @classmethod
    def idx_to_contours(cls, img):
        if isinstance(img, cp.ndarray):
            img = img.get()
        all_conts = []
        all_meta = np.zeros((0, 6), dtype=np.int_)
        for c_idx in np.unique(img):
            conts, layer_meta = cls.bit_to_contours(
                img == c_idx, mode=cv2.RETR_CCOMP
            )
            layer_meta = layer_meta.reshape((-1, 4))
            parsed_conts, parsed_meta = [], []
            for cont, cont_meta in zip(conts, layer_meta):
                [
                    (parsed_conts.append(c),
                     parsed_meta.append(cont_meta))
                    for c in cls.__split_cont(cont)
                ]
            conts, layer_meta = (
                [np.array(c) for c in parsed_conts],
                np.array(parsed_meta)
            )
            mapping = np.arange(
                (row := all_meta.shape[0]),
                row + layer_meta.shape[0]
            )
            layer_meta = np.where(
                layer_meta == -1, -1, mapping[layer_meta]
            )
            is_outer = layer_meta[:, -1] == -1
            layer_meta = layer_meta[is_outer, :]
            conts = [
                c for i, c in zip(is_outer, conts) if i
            ]
            area = np.array(
                [cls.get_area(c) for c in conts]
            ).reshape((-1, 1))
            layer_meta = np.hstack(
                (layer_meta, np.zeros_like(area) + c_idx, area)
            )
            all_conts.extend(conts)
            all_meta = np.vstack((all_meta, layer_meta))
        idxs = np.argsort(all_meta[:, -1])[::-1]
        all_meta = all_meta[idxs, :]
        all_meta = all_meta.reshape((1, -1, 6))
        all_conts = [all_conts[i] for i in idxs]
        return all_conts, all_meta.reshape((1, -1, 6))

    @classmethod
    def bit_to_contours(cls, img, mode=cv2.RETR_TREE):
        img = img.astype(np.uint8)
        conts, hier = cv2.findContours(
            img, mode, cv2.CHAIN_APPROX_SIMPLE
        )
        return conts, hier

    @classmethod
    def get_area(cls, cont):
        cont = cont.copy().reshape((-1, 2))
        cont -= np.min(cont, 0)
        shape = tuple(
            int(i) for i in (np.max(cont, 0) + 1)
        )[::-1]
        arr = np.zeros(shape, dtype=np.int_)
        arr = cv2.fillPoly(arr, [cont], 1)
        return int(np.sum(arr))

    @classmethod
    def __split_cont(cls, cont):
        cont = [(x, y) for x, y in cont[:, 0, :]]
        if len(set(cont)) == len(cont):
            return [cont]
        else:
            repeated = [
                p for p, cnt in Counter(cont).items()
                if cnt == 2
            ]
            split = [cont]
            for rep in repeated:
                temp = []
                for c in split:
                    if c.count(rep) != 2:
                        temp.append(c)
                        continue
                    start = c.index(rep)
                    end = c.index(rep, start + 1)
                    temp.append([*c[0:start], *c[end:]])
                    temp.append(c[start:end])
                split = temp
        return split

    @classmethod
    def cont_to_img(cls, conts, hier, shape, fill=0):
        res = np.full(shape, fill_value=fill, dtype=np.int_)
        for cont, c_idx in zip(
                conts, hier[0, :, -2]
        ):
            if cont.shape[0] == 0:
                continue
            cv2.fillPoly(res, [cont], int(c_idx))
        return np.array(res)

    @staticmethod
    @numba.njit()
    def _numba_idx_to_bound(out):
        pairs = (
            (
                [[0, 1, 1, 0], [0, 1, 1, 0]],
                [[0, 1, 0, 0], [0, 1, 0, 0]]
            ), (
                [[2, 1, 2], [0, 1, 0], [0, 0, 0]],
                [[2, 1, 2], [0, 0, 0], [0, 0, 0]]
            ), (
                [[0, 2, 2], [2, 1, 1], [2, 1, 2]],
                [[0, 2, 2], [2, 0, 1], [2, 1, 2]],
            )
        )
        pairs = [(np.array(a), np.array(b)) for a, b in pairs]
        for prev_tpl, rep_tpl in pairs:
            w, h = prev_tpl.shape
            sel = prev_tpl != 2
            cnt = w * h - np.sum(prev_tpl == 2)
            for i in range(4):
                for x in range(out.shape[0] - w + 1):
                    for y in range(out.shape[1] - h + 1):
                        sub = out[x:x + w, y:y + h]
                        if np.sum(sub == prev_tpl) == cnt:
                            sub = np.where(sel, rep_tpl, sub)
                            out[x:x + w, y:y + h] = sub
                out = np.rot90(out)
        return out

    def idx_to_bound(self, img):
        img = utils.to_np(img)
        out = np.zeros_like(img)
        conts, meta = self.idx_to_contours(img)
        cv2.polylines(out, conts, True, 1)
        out = self._numba_idx_to_bound(out)
        return out

    def _fix_noise_conv(self, img, r):
        img = self.conv(img, r)
        return img

    def _fix_noise_area(self, img, n_pix, max_iter):
        fill = -99
        for idx in range(max_iter):
            conts, meta = self.idx_to_contours(img.get())
            v = np.where(meta[0, :, -1] < n_pix)[0]
            if v.shape[0] == 0:
                continue
            cnt = np.min(v)
            new_img = cp.array(
                self.cont_to_img(
                    conts[:cnt], meta[:, :cnt, :],
                    img.shape, fill=fill
                )
            )
            conved = self.conv(new_img)
            new_img = cp.where(
                cp.abs(new_img - fill) < 1E-3,
                conved, new_img
            )
            if cp.array_equal(img, new_img):
                break
            img = new_img
        else:
            pass
        return img

    fix_noise_r = 5

    def fix_noise(self, *,
                  conv_r=None,
                  img=None,
                  n_pix=None,
                  max_iter=None):
        conv_r = (
            self.fix_noise_r
            if conv_r is None else conv_r
        )
        img = self.km_eval() if img is None else img
        n_pix = int(
            np.ceil(img.size / 10000)
        ) if n_pix is None else n_pix
        max_iter = int(
            np.ceil(np.sqrt(n_pix))
        ) if max_iter is None else max_iter
        img = self._fix_noise_conv(img, conv_r)
        img = self._fix_noise_area(img, n_pix, max_iter)
        img = self._fix_noise_conv(img, conv_r)
        img = self._fix_noise_area(img, n_pix, max_iter)
        return img
