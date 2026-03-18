# https://github.com/HaoyuPan/EKRM
import re
from collections import Counter
from functools import cached_property
from pickle import dumps, loads
import cupy as cp
import cupyx.scipy as sp
import cupyx.scipy.signal
import numpy as np
from PIL import ImageCms as IC
from cv2 import CHAIN_APPROX_SIMPLE, RETR_CCOMP, polylines, \
    fillPoly, RETR_TREE, findContours
from .cupy.PIL import Image
from .cupy.sklearn.cluster import KMeans
class EKRM:
    groups = None
    km_n = 100
    gauss_r = 5
    def __init__(self, path):
        self.raw_path = path
        self.km_dir = path.parent / 'output'
        self.col_dir = self.km_dir / 'colors'
        self.cls_dir = self.km_dir / 'current'
        self.km_cache = self.km_dir / 'result.pkl'
        self.km_dir.mkdir(parents=True, exist_ok=True)
        self.cls_dir.mkdir(parents=True, exist_ok=True)
        self.col_dir.mkdir(parents=True, exist_ok=True)
    @cached_property
    def rgb(self):
        with Image.open(self.raw_path, 'r') as img:
            return cp.asarray(img)
    @cached_property
    def lab(self):
        img = Image.fromarray(self.rgb.get())
        i, o = IC.createProfile("sRGB"), IC.createProfile("LAB")
        trans = IC.buildTransformFromOpenProfiles(i, o, "RGB", "LAB")
        img = IC.applyTransform(img, trans)
        img = cp.asarray(img)
        return img
    # 基于K-Means机器学习算法的无监督色彩聚类方法
    def c2i(self, img):
        n_ch = img.shape[-1]
        conv = 256 ** cp.arange(n_ch - 1, -1, -1)
        return cp.sum(img * conv, axis=-1)
    def i2c(self, ints, n_ch=3):
        fwd = 256 ** cp.arange(n_ch - 1, -1, -1)
        bwd = 1 / cp.atleast_2d(fwd)
        ints_2d = cp.atleast_2d(ints).T
        return (ints_2d * bwd).astype(cp.uint8)
    def get_uniq(self, img):
        ints = self.c2i(img).reshape(-1)
        ints, cnt = cp.unique(ints, return_counts=True)
        cols = self.i2c(ints, n_ch=img.shape[-1])
        return cols, cnt
    def km_fit(self):
        if self.km_cache.exists():
            return loads(self.km_cache.read_bytes())
        model = KMeans(self.km_n, max_iter=1000, tol=1E-10)
        cols, cnt = self.get_uniq(self.lab)
        model.fit(cols, sample_weight=cnt)
        self.km_cache.write_bytes(dumps(model))
        return model
    def pred(self):
        arr = self.lab
        n_ch = arr.shape[-1]
        to_pred = arr.reshape((-1, n_ch))
        pred = self.km_fit().predict(to_pred)
        return pred.reshape(arr.shape[:-1])
    # 基于专家知识的专家系统二次映射关系的建立方法源码
    def gen_pred_res(self):
        pred, rgb, out = self.pred(), self.rgb, self.col_dir
        for i in range(self.km_n):
            sel = pred == i
            data = rgb[sel]
            idxs = cp.argsort(data, axis=0)
            data = cp.take_along_axis(data, idxs, axis=0)
            n, C = data.shape
            s = cp.ceil(cp.sqrt(n)).astype(cp.int_)
            shape = (int(s ** 2 - n), C)
            data = cp.vstack((data, cp.ones(shape) * 255))
            data = data.reshape((int(s), int(s), C)).astype(cp.uint8)
            Image.fromarray(data.get()).save(out / f'color{i}')
    def km_eval(self):
        fs = self.cls_dir.glob(r'[0-9]*-*/color[0-9]*.png')
        fs = (f'{f.parent.name}-{f.stem}' for f in fs)
        fs = (re.compile(r'^color(\d+)$').match(f) for f in fs)
        fs = (map(int, f.groups()) for f in fs if f)
        mapp = {c: g for g, c in fs}
        unk = list(self.groups)[0].idx
        mapp = cp.array(
            tuple(mapp.get(i, unk) for i in range(self.km_n)),
            dtype=cp.int_)
        pred = mapp[self.pred()]
        return pred
    # 基于卷积滤波算法的矿物晶粒过渡区分界线识别方法源码
    def get_gauss_kernel(self):
        r = self.gauss_r
        k_shape = r * 2
        k_sigma = r / 3
        k_x, k_y = cp.meshgrid(cp.arange(k_shape), cp.arange(k_shape))
        k_dist = cp.sqrt((k_x - r) ** 2 + (k_y - r) ** 2)
        k = (1 / cp.sqrt(2 * cp.pi) / r *
             cp.exp(-k_dist ** 2 / 2 / k_sigma ** 2))
        return cp.round(k / cp.sum(k) * 1E9).astype(cp.int_)
    def conv(self, src=None):
        src = self.km_eval() if src is None else src
        K = self.get_gauss_kernel()
        idx = cp.zeros_like(src, dtype=cp.uint8)
        val = cp.zeros_like(src, dtype=cp.float64)
        r_m1 = self.gauss_r - 1
        for g in self.groups:
            l = cp.equal(src, g.idx).astype(cp.float64)
            l = sp.signal.convolve2d(l, K, 'full')
            l = l[r_m1:-r_m1, r_m1:-r_m1]
            l = (l[:-1, :-1] + l[1:, :-1] + l[:-1, 1:] + l[1:, 1:])
            sel = l >= val
            idx[sel] = g.idx
            val[sel] = l[sel]
        return idx
    # 基于连通域分析的脉冲噪声的滤除方法源码
    @classmethod
    def get_A(cls, cont):
        cont = cont.copy().reshape((-1, 2))
        cont -= np.min(cont, 0)
        shape = tuple(int(i) for i in (np.max(cont, 0) + 1))
        shape = shape[::-1]
        arr = np.zeros(shape, dtype=np.int_)
        arr = fillPoly(arr, [cont], 1)
        return int(np.sum(arr))
    @classmethod
    def b2cont(cls, img, mode=RETR_TREE):
        img = img.astype(np.uint8)
        conts, hier = findContours(img, mode, CHAIN_APPROX_SIMPLE)
        return conts, hier
    @classmethod
    def split_cont(cls, cont):
        cont = [(x, y) for x, y in cont[:, 0, :]]
        if len(set(cont)) == len(cont):
            return [cont]
        repeated = [p for p, cnt in Counter(cont).items() if cnt == 2]
        split = [cont]
        for rep in repeated:
            tmp = []
            for c in split:
                if c.count(rep) != 2:
                    tmp.append(c)
                    continue
                s, e = c.index(rep), c.index(rep, s + 1)
                tmp.extend([[*c[0:s], *c[e:]], c[s:e]])
            split = tmp
        return split
    @classmethod
    def idx_to_cont(cls, im):
        if isinstance(im, cp.ndarray):
            im = im.get()
        CC = []
        MM = np.zeros((0, 6), dtype=np.int_)
        for c_idx in np.unique(im):
            C, M = cls.b2cont(im == c_idx, mode=RETR_CCOMP)
            M = M.reshape((-1, 4))
            C2, M2 = [], []
            for cs, m in zip(C, M):
                for c in cls.split_cont(cs):
                    C2.append(c), M2.append(m)
            C, M = [np.array(c) for c in C2], np.array(M2)
            row = MM.shape[0]
            mapp = np.arange(row, row + M.shape[0])
            M = np.where(M == -1, -1, mapp[M])
            is_outer = M[:, -1] == -1
            M = M[is_outer, :]
            C = [c for i, c in zip(is_outer, C) if i]
            A = np.array([cls.get_A(c) for c in C]).reshape((-1, 1))
            M = np.hstack((M, np.zeros_like(A) + c_idx, A))
            CC.extend(C)
            MM = np.vstack((MM, M))
        idxs = np.argsort(MM[:, -1])[::-1]
        MM = MM[idxs, :]
        MM = MM.reshape((1, -1, 6))
        CC = [CC[i] for i in idxs]
        return CC, MM.reshape((1, -1, 6))
    @classmethod
    def cont2img(cls, conts, hier, shape, fill=0):
        res = np.full(shape, fill_value=fill, dtype=np.int_)
        for cont, c_idx in zip(conts, hier[0, :, -2]):
            if cont.shape[0] == 0:
                continue
            fillPoly(res, [cont], int(c_idx))
        return np.array(res)
    def fix_impulse(self, img):
        F = -99
        n_pix = int(np.ceil(img.size / 10000))
        for idx in range(int(np.ceil(np.sqrt(n_pix)))):
            cont, M = self.idx_to_cont(img.get())
            v = np.where(M[0, :, -1] < n_pix)[0]
            if v.shape[0] == 0:
                continue
            N = np.min(v)
            new = self.cont2img(cont[:N], M[:, :N, :], img.shape, F)
            new = cp.array(new)
            conv = self.conv(new)
            new = cp.where(cp.abs(new - F) < 1E-3, conv, new)
            if cp.array_equal(img, new):
                break
            img = new
        return img
