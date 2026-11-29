// Per-frame preparation helpers in C++, bit-identical to the NumPy code they replace:
//   vertex_normal_maps  (tracking._vertex_normal_maps: float32 arithmetic, same operation order)
//   downsample_depth    (preprocess._downsample_depth: 2x2 valid-only mean, float32 sums, float64 mean)
// NumPy evaluates float32 arrays with Python-float scalars in float32 (NEP 50), so the scalars
// are rounded to float here too. Compiled with -ffp-contract=off (no fused multiply-add).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cfloat>
#include <cmath>

#include "prep.hpp"

namespace py = pybind11;

namespace {

inline double jump_threshold(double z) {   // preprocess.depth_jump_threshold(z), k = 8, floor = 0.04
    double s = 0.0012 + 0.0019 * ((z - 0.4) * (z - 0.4));
    return std::max(0.04, 8.0 * s);
}

}  // namespace

void bind_prep(py::module_& m) {
    // motion_check.predicted_depth after the point transform: Pc (n x 3, reference points in the
    // current camera) -> float32 h x w z-buffer (nearest wins), 1-px cracks filled from the 3x3
    // neighbourhood (cv2.erode on the z-buffer), 0 where nothing projects.
    m.def("forward_zbuffer", [](py::array_t<double, py::array::c_style | py::array::forcecast> Pc,
                                double fx, double fy, double cx, double cy, int h, int w) {
        py::array_t<float> out({h, w});
        const double* P = Pc.data();
        const py::ssize_t n = Pc.shape(0);
        float* o = out.mutable_data();
        {
            py::gil_scoped_release nogil;
            const float inf = INFINITY;
            std::vector<float> z((size_t)h * w, inf);
            for (py::ssize_t i = 0; i < n; ++i) {
                double zc = P[3 * i + 2];
                if (!(zc > 0.1)) continue;
                double uu = std::nearbyint(fx * P[3 * i] / zc + cx);
                double vv = std::nearbyint(fy * P[3 * i + 1] / zc + cy);
                if (!(uu >= 0 && vv >= 0 && uu < w && vv < h)) continue;
                float zf = (float)zc;
                float& cell = z[(size_t)vv * w + (size_t)uu];
                if (zf < cell) cell = zf;
            }
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    float v = z[(size_t)y * w + x];
                    if (!std::isfinite(v)) {
                        float mn = inf;
                        // cv2.erode's border value is FLT_MAX (finite): a border pixel with no
                        // projected neighbour gets FLT_MAX, not 0 - kept for identical results
                        for (int dy = -1; dy <= 1; ++dy) {
                            int yy = y + dy;
                            for (int dx = -1; dx <= 1; ++dx) {
                                int xx = x + dx;
                                if (yy < 0 || yy >= h || xx < 0 || xx >= w) {
                                    mn = std::min(mn, FLT_MAX);
                                    continue;
                                }
                                mn = std::min(mn, z[(size_t)yy * w + xx]);
                            }
                        }
                        v = mn;
                    }
                    o[(size_t)y * w + x] = std::isfinite(v) ? v : 0.0f;
                }
            }
        }
        return out;
    });

    // depth float32 h x w (0 = invalid), valid uint8 h x w, fx, fy, cx, cy -> (V h x w x 3, N h x w x 3)
    m.def("vertex_normal_maps", [](py::array_t<float, py::array::c_style | py::array::forcecast> depth,
                                   py::array_t<uint8_t, py::array::c_style | py::array::forcecast> valid,
                                   double fx, double fy, double cx, double cy) {
        const int h = (int)depth.shape(0), w = (int)depth.shape(1);
        py::array_t<float> V({h, w, 3}), N({h, w, 3});
        const float* dz = depth.data();
        const uint8_t* vl = valid.data();
        float* Vp = V.mutable_data();
        float* Np = N.mutable_data();
        {
            py::gil_scoped_release nogil;
            const float fxf = (float)fx, fyf = (float)fy, cxf = (float)cx, cyf = (float)cy;
            std::vector<float> X((size_t)h * w), Y((size_t)h * w), Z((size_t)h * w);
            for (int v = 0; v < h; ++v) {
                for (int u = 0; u < w; ++u) {
                    size_t i = (size_t)v * w + u;
                    float z = vl[i] ? dz[i] : 0.0f;
                    Z[i] = z;
                    X[i] = ((float)u - cxf) / fxf * z;
                    Y[i] = ((float)v - cyf) / fyf * z;
                    Vp[3 * i] = X[i];
                    Vp[3 * i + 1] = Y[i];
                    Vp[3 * i + 2] = z;
                }
            }
            std::fill(Np, Np + (size_t)h * w * 3, 0.0f);
            const float c01 = 0.1f, eps9 = 1e-9f, eps12 = 1e-12f;
            for (int v = 1; v < h - 1; ++v) {
                for (int u = 1; u < w - 1; ++u) {
                    size_t i = (size_t)v * w + u, r = i + 1, l = i - 1, dn = i + w, up = i - w;
                    float a0 = X[r] - X[l], a1 = Y[r] - Y[l], a2 = Z[r] - Z[l];
                    float b0 = X[dn] - X[up], b1 = Y[dn] - Y[up], b2 = Z[dn] - Z[up];
                    float n0 = a1 * b2 - a2 * b1;
                    float n1 = a2 * b0 - a0 * b2;
                    float n2 = a0 * b1 - a1 * b0;
                    float ln = std::sqrt(n0 * n0 + n1 * n1 + n2 * n2);
                    float zc = Z[i];
                    bool ok = (Z[r] > 0) && (Z[l] > 0) && (Z[dn] > 0) && (Z[up] > 0) && (zc > 0) &&
                              (std::fabs(a2) < c01 * zc) && (std::fabs(b2) < c01 * zc) && (ln > eps9);
                    if (!ok) continue;
                    float lm = std::max(ln, eps12);
                    float m0 = n0 / lm, m1 = n1 / lm, m2 = n2 / lm;
                    if (m2 > 0) {
                        m0 = -m0; m1 = -m1; m2 = -m2;
                    }
                    Np[3 * i] = m0;
                    Np[3 * i + 1] = m1;
                    Np[3 * i + 2] = m2;
                }
            }
        }
        return py::make_tuple(V, N);
    });

    // depth float32 h x w, valid uint8 h x w -> (depth float32 h/2 x w/2, valid bool)
    m.def("downsample_depth", [](py::array_t<float, py::array::c_style | py::array::forcecast> depth,
                                 py::array_t<uint8_t, py::array::c_style | py::array::forcecast> valid) {
        const int H = (int)depth.shape(0) / 2 * 2, W = (int)depth.shape(1) / 2 * 2;
        const int sw = (int)depth.shape(1);
        const int h = H / 2, w = W / 2;
        py::array_t<float> out({h, w});
        py::array_t<bool> ok({h, w});
        const float* d = depth.data();
        const uint8_t* vl = valid.data();
        float* o = out.mutable_data();
        bool* k = ok.mutable_data();
        {
            py::gil_scoped_release nogil;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    size_t p00 = (size_t)(2 * y) * sw + 2 * x, p01 = p00 + 1, p10 = p00 + sw, p11 = p10 + 1;
                    float s = (d[p00] + d[p01]) + (d[p10] + d[p11]);
                    int n = (vl[p00] != 0) + (vl[p01] != 0) + (vl[p10] != 0) + (vl[p11] != 0);
                    double mean = n > 0 ? (double)s / (double)std::max(n, 1) : 0.0;
                    float dmax = -INFINITY, dmin = INFINITY;
                    size_t ps[4] = {p00, p01, p10, p11};
                    for (size_t p : ps) {
                        if (!vl[p]) continue;
                        dmax = std::max(dmax, d[p]);
                        dmin = std::min(dmin, d[p]);
                    }
                    bool good = (n > 0) && ((double)(dmax - dmin) <= jump_threshold(mean));
                    o[(size_t)y * w + x] = good ? (float)mean : 0.0f;
                    k[(size_t)y * w + x] = good;
                }
            }
        }
        return py::make_tuple(out, ok);
    });
}
