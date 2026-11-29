// Distance-transform maps of a frame in C++ (tracking.build_dt_pyramid's maps): for every pyramid
// level the DT of all edges and, with A1a, of each direction bin (+ its two neighbours), with
// their np.gradient. All maps of a frame are computed on worker threads, without the GIL.
//
// The DT is the exact Euclidean one (Felzenszwalb & Huttenlocher): squared distances are exact
// integers, returned as sqrtf - which is bit-identical to OpenCV's DIST_L2 / DIST_MASK_PRECISE
// (checked), including its value 2^64 when an image has no edge at all. The gradient follows
// np.gradient on float32: central differences / 2 inside, one-sided at the borders.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <functional>
#include <thread>
#include <vector>

#include "dtmaps.hpp"
#include "pool.hpp"

namespace py = pybind11;

namespace {

constexpr double INF = 1e20;
constexpr float NO_EDGE = 18446744073709551616.0f;   // 2^64, OpenCV's value without any zero pixel

// 1-D squared distance transform of f (Felzenszwalb & Huttenlocher), into d.
// v, z: work arrays of n and n + 1 entries.
void edt1d(const double* f, int n, double* d, int* v, double* z) {
    int k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (int q = 1; q < n; ++q) {
        double s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
        while (s <= z[k]) {
            --k;
            s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        double dq = (double)q - v[k];
        d[q] = dq * dq + f[v[k]];
    }
}

// 1-D squared distance transform with integer arithmetic: the parabola intersections
// s = num / den are compared by cross-multiplication (den > 0), so there are no divisions and
// every comparison is exact. zd == 0 marks +infinity. Same result as edt1d (exact minimum).
inline void edt1d_int(const int32_t* f, int n, int32_t* d, int* v, int64_t* zn, int64_t* zd) {
    int k = 0;
    v[0] = 0;
    zd[1] = 0;   // z[1] = +inf ; z[0] = -inf is never compared (k > 0 below)
    for (int q = 1; q < n; ++q) {
        int64_t num, den;
        while (true) {
            int p = v[k];
            num = ((int64_t)f[q] + (int64_t)q * q) - ((int64_t)f[p] + (int64_t)p * p);
            den = 2 * (int64_t)(q - p);
            if (k > 0 && num * zd[k] <= zn[k] * den) {   // s <= z[k]
                --k;
                continue;
            }
            break;
        }
        ++k;
        v[k] = q;
        zn[k] = num;
        zd[k] = den;
        zd[k + 1] = 0;   // +inf
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (zd[k + 1] != 0 && zn[k + 1] < (int64_t)q * zd[k + 1]) ++k;   // z[k+1] < q
        int64_t dq = q - v[k];
        d[q] = (int32_t)(dq * dq + f[v[k]]);
    }
}

constexpr int32_t NONE = INT32_MAX;      // "no edge at all" marker in a squared-distance map
constexpr int32_t BIG = 1 << 29;         // column without edges (never the minimum of a row that has one)

// edt1d_int over the finite entries only (f < BIG = columns without edges): when the image has an
// edge, every row has a finite entry (its column is finite in every row), and a BIG parabola
// (>= 2^29) is never below a finite one (<= 640^2 + 480^2), so the lower envelope of the finite
// parabolas gives the same minimum at every q - with fewer parabolas.
inline void edt1d_int_finite(const int32_t* f, int n, int32_t* d, int* v, int64_t* zn, int64_t* zd) {
    int k = -1;
    for (int q = 0; q < n; ++q) {
        if (f[q] >= BIG) continue;
        if (k < 0) {
            k = 0;
            v[0] = q;
            zd[1] = 0;
            continue;
        }
        int64_t num, den;
        while (true) {
            int p = v[k];
            num = ((int64_t)f[q] + (int64_t)q * q) - ((int64_t)f[p] + (int64_t)p * p);
            den = 2 * (int64_t)(q - p);
            if (k > 0 && num * zd[k] <= zn[k] * den) {   // s <= z[k]
                --k;
                continue;
            }
            break;
        }
        ++k;
        v[k] = q;
        zn[k] = num;
        zd[k] = den;
        zd[k + 1] = 0;
    }
    if (k < 0) {   // no edge in the image (handled by the caller)
        std::fill(d, d + n, NONE);
        return;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (zd[k + 1] != 0 && zn[k + 1] < (int64_t)q * zd[k + 1]) ++k;
        int64_t dq = q - v[k];
        d[q] = (int32_t)(dq * dq + f[v[k]]);
    }
}

// Column pass of edt_sq for columns [x0, x1): squared distance to the nearest flagged pixel in the
// same column (BIG if the column has none). flag(i) tells whether pixel i is one. Returns whether
// any pixel of these columns is flagged.
template <class Flag>
bool column_pass(Flag flag, int h, int w, int x0, int x1, int32_t* sq) {
    std::vector<int> last(x1 - x0, -1);
    for (int y = 0; y < h; ++y) {
        size_t row = (size_t)y * w;
        int32_t* g = sq + row;
        for (int x = x0; x < x1; ++x) {
            int& l = last[x - x0];
            if (flag(row + x)) l = y;
            int d = y - l;
            g[x] = l < 0 ? BIG : d * d;
        }
    }
    bool any = false;
    for (int l : last) any |= l >= 0;
    if (!any) return false;
    std::fill(last.begin(), last.end(), -1);
    for (int y = h - 1; y >= 0; --y) {
        size_t row = (size_t)y * w;
        int32_t* g = sq + row;
        for (int x = x0; x < x1; ++x) {
            int& l = last[x - x0];
            if (flag(row + x)) l = y;
            if (l >= 0) {
                int d = l - y;
                if (d * d < g[x]) g[x] = d * d;
            }
        }
    }
    return true;
}

// Row pass of edt_sq for rows [y0, y1) (in place); fills NONE if the image has no edge.
void row_pass(int32_t* sq, int w, int y0, int y1, bool any) {
    if (!any) {
        std::fill(sq + (size_t)y0 * w, sq + (size_t)y1 * w, NONE);
        return;
    }
    std::vector<int32_t> f(w);
    std::vector<int> v(w);
    std::vector<int64_t> zn(w + 1), zd(w + 1);
    for (int y = y0; y < y1; ++y) {
        int32_t* g = sq + (size_t)y * w;
        std::copy(g, g + w, f.begin());
        edt1d_int_finite(f.data(), w, g, v.data(), zn.data(), zd.data());
    }
}

// Exact squared EDT (integers) of the pixels flagged in zero[h*w]; all NONE if there is none.
// Column pass row by row (contiguous), then the lower envelope of parabolas per row.
void edt_sq(const uint8_t* zero, int h, int w, int32_t* sq) {
    std::vector<int> last(w, -1);
    bool any = false;
    for (int y = 0; y < h; ++y) {
        const uint8_t* zr = zero + (size_t)y * w;
        int32_t* g = sq + (size_t)y * w;
        for (int x = 0; x < w; ++x) {
            if (zr[x]) last[x] = y;
            int d = y - last[x];
            g[x] = last[x] < 0 ? BIG : d * d;
        }
    }
    for (int x = 0; x < w; ++x) any |= last[x] >= 0;
    if (!any) {
        std::fill(sq, sq + (size_t)h * w, NONE);
        return;
    }
    std::fill(last.begin(), last.end(), -1);
    for (int y = h - 1; y >= 0; --y) {
        const uint8_t* zr = zero + (size_t)y * w;
        int32_t* g = sq + (size_t)y * w;
        for (int x = 0; x < w; ++x) {
            if (zr[x]) last[x] = y;
            if (last[x] >= 0) {
                int d = last[x] - y;
                if (d * d < g[x]) g[x] = d * d;
            }
        }
    }
    std::vector<int32_t> f(w);
    std::vector<int> v(w);
    std::vector<int64_t> zn(w + 1), zd(w + 1);
    for (int y = 0; y < h; ++y) {
        int32_t* g = sq + (size_t)y * w;
        std::copy(g, g + w, f.begin());
        edt1d_int(f.data(), w, g, v.data(), zn.data(), zd.data());
    }
}

// out = sqrtf of the element-wise minimum of the given squared maps (NO_EDGE where all NONE)
void sqrt_min(const std::vector<const int32_t*>& maps, size_t n, float* out) {
    for (size_t i = 0; i < n; ++i) {
        int32_t m = NONE;
        for (const int32_t* s : maps) m = std::min(m, s[i]);
        out[i] = m == NONE ? NO_EDGE : std::sqrt((float)m);
    }
}

// np.gradient(d) -> (gy, gx), float32
void gradient(const float* d, int h, int w, float* gy, float* gx) {
    for (int y = 0; y < h; ++y) {
        const float* r = d + (size_t)y * w;
        float* ox = gx + (size_t)y * w;
        if (w >= 2) {
            ox[0] = (r[1] - r[0]) / 1.0f;
            ox[w - 1] = (r[w - 1] - r[w - 2]) / 1.0f;
            for (int x = 1; x < w - 1; ++x) ox[x] = (r[x + 1] - r[x - 1]) / 2.0f;
        } else {
            ox[0] = 0.0f;
        }
    }
    for (int x = 0; x < w; ++x) {
        if (h >= 2) {
            gy[x] = (d[(size_t)w + x] - d[x]) / 1.0f;
            gy[(size_t)(h - 1) * w + x] = (d[(size_t)(h - 1) * w + x] - d[(size_t)(h - 2) * w + x]) / 1.0f;
        } else {
            gy[x] = 0.0f;
        }
    }
    for (int y = 1; y < h - 1; ++y)
        for (int x = 0; x < w; ++x)
            gy[(size_t)y * w + x] = (d[(size_t)(y + 1) * w + x] - d[(size_t)(y - 1) * w + x]) / 2.0f;
}

void run_parallel(std::vector<std::function<void()>>& jobs, int threads) {
    std::atomic<size_t> next{0};
    auto worker = [&] {
        for (size_t i; (i = next++) < jobs.size();) jobs[i]();
    };
    std::vector<std::thread> pool;
    int n = std::max(1, std::min<int>(threads, (int)jobs.size()));
    for (int t = 1; t < n; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
}

}  // namespace

void bind_dtmaps(py::module_& m) {
    // levels: list of (edge_mask uint8 h x w, uv int32 n x 2, bin int64 n | None, bins)
    // -> list of (dist, odist | None); gradients are computed where sampled (core.hpp sample_grad)
    m.def("dt_pyramid", [](const py::list& levels, int threads) {
        struct Level {
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask;
            py::array_t<int32_t, py::array::c_style | py::array::forcecast> uv;
            py::array_t<int64_t, py::array::c_style | py::array::forcecast> bin;
            int bins = 0, h = 0, w = 0;
            py::array_t<float> dist, gx, gy, od, ogx, ogy;
            std::vector<uint8_t> zeros;   // per bin: h*w flags
        };
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto t0 = now();
        std::vector<Level> L;
        for (auto item : levels) {
            auto t = item.cast<py::tuple>();
            Level l;
            l.mask = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(t[0]);
            l.h = (int)l.mask.shape(0);
            l.w = (int)l.mask.shape(1);
            l.uv = py::array_t<int32_t, py::array::c_style | py::array::forcecast>::ensure(t[1]);
            l.bins = t[3].cast<int>();
            if (l.bins > 0) l.bin = py::array_t<int64_t, py::array::c_style | py::array::forcecast>::ensure(t[2]);
            l.dist = py::array_t<float>({l.h, l.w});
            if (l.bins > 0) l.od = py::array_t<float>({l.bins, l.h, l.w});
            L.push_back(std::move(l));
        }
        auto t1 = now();
        decltype(t1) t2, t3;
        {
            py::gil_scoped_release nogil;
            // squared-distance maps of all levels, (level, bin) after each other; reused between
            // calls (fully overwritten), like the per-level bin images (bin + 1 per edge pixel)
            thread_local std::vector<int32_t> store;
            thread_local std::vector<uint8_t> binimg;
            std::vector<size_t> off(L.size() + 1, 0), boff(L.size() + 1, 0);
            for (size_t li = 0; li < L.size(); ++li) {
                if (L[li].bins > 8) throw std::runtime_error("at most 8 direction bins");
                size_t hw = (size_t)L[li].h * L[li].w;
                off[li + 1] = off[li] + hw * std::max(1, L[li].bins);
                boff[li + 1] = boff[li] + (L[li].bins > 0 ? hw : 0);
            }
            if (store.size() < off.back()) store.resize(off.back());
            if (binimg.size() < boff.back()) binimg.resize(boff.back());
            auto chunks = [](int n) { return n >= 400 ? 4 : n >= 200 ? 2 : 1; };   // per level, by size
            std::vector<std::function<void()>> jobs;
            auto run = [&] {
                if (threads <= 1) {
                    for (auto& j : jobs) j();
                } else {
                    dtvo::Pool::dt().run((int)jobs.size(), [&](int c) { jobs[c](); });
                }
                jobs.clear();
            };
            // phase 0: bin images
            for (size_t li = 0; li < L.size(); ++li) {
                Level* lp = &L[li];
                if (lp->bins == 0) continue;
                uint8_t* bi = binimg.data() + boff[li];
                jobs.emplace_back([lp, bi] {
                    std::fill(bi, bi + (size_t)lp->h * lp->w, 0);
                    const int32_t* uv = lp->uv.data();
                    const int64_t* b = lp->bin.data();
                    size_t n = (size_t)lp->uv.shape(0);
                    for (size_t i = 0; i < n; ++i) bi[(size_t)uv[2 * i + 1] * lp->w + uv[2 * i]] = (uint8_t)(b[i] + 1);
                });
            }
            run();
            // phase 1a: column passes, per (level, bin, column chunk)
            std::vector<std::vector<uint8_t>> any(L.size());
            for (size_t li = 0; li < L.size(); ++li) {
                Level* lp = &L[li];
                int nb = std::max(1, lp->bins), nc = chunks(lp->w);
                any[li].assign((size_t)nb * nc, 0);
                size_t hw = (size_t)lp->h * lp->w;
                for (int k = 0; k < nb; ++k)
                    for (int c = 0; c < nc; ++c) {
                        int x0 = lp->w * c / nc, x1 = lp->w * (c + 1) / nc;
                        int32_t* sq = store.data() + off[li] + k * hw;
                        uint8_t* a = &any[li][(size_t)k * nc + c];
                        if (lp->bins == 0) {
                            const uint8_t* m = lp->mask.data();
                            jobs.emplace_back([=] { *a = column_pass([m](size_t i) { return m[i] != 0; }, lp->h, lp->w, x0, x1, sq); });
                        } else {
                            const uint8_t* bi = binimg.data() + boff[li];
                            uint8_t want = (uint8_t)(k + 1);
                            jobs.emplace_back([=] { *a = column_pass([bi, want](size_t i) { return bi[i] == want; }, lp->h, lp->w, x0, x1, sq); });
                        }
                    }
            }
            run();
            // phase 1b: row passes, per (level, bin, row chunk)
            for (size_t li = 0; li < L.size(); ++li) {
                Level* lp = &L[li];
                int nb = std::max(1, lp->bins), nc = chunks(lp->w), nr = chunks(lp->h);
                size_t hw = (size_t)lp->h * lp->w;
                for (int k = 0; k < nb; ++k) {
                    bool a = false;
                    for (int c = 0; c < nc; ++c) a |= any[li][(size_t)k * nc + c] != 0;
                    int32_t* sq = store.data() + off[li] + k * hw;
                    for (int r = 0; r < nr; ++r) {
                        int y0 = lp->h * r / nr, y1 = lp->h * (r + 1) / nr;
                        jobs.emplace_back([=] { row_pass(sq, lp->w, y0, y1, a); });
                    }
                }
            }
            run();
            t2 = now();
            // phase 2: per (level, row chunk) - DT of all edges = minimum over the bins, oriented
            // map of bin k = minimum over bins k - 1, k, k + 1 (exact: DT of a union of edge sets)
            for (size_t li = 0; li < L.size(); ++li) {
                Level* lp = &L[li];
                size_t hw = (size_t)lp->h * lp->w;
                int nr = 2 * chunks(lp->h);
                const int32_t* base = store.data() + off[li];
                for (int r = 0; r < nr; ++r) {
                    size_t i0 = hw * r / nr, i1 = hw * (r + 1) / nr;
                    jobs.emplace_back([=] {
                        float* dist = lp->dist.mutable_data();
                        auto root = [](int32_t m) { return m == NONE ? NO_EDGE : std::sqrt((float)m); };
                        if (lp->bins == 0) {
                            for (size_t i = i0; i < i1; ++i) dist[i] = root(base[i]);
                            return;
                        }
                        const int B = lp->bins;
                        float* od = lp->od.mutable_data();
                        constexpr size_t BLK = 512;   // pixels per block (vectorisable loops)
                        int32_t mn[BLK];
                        for (size_t i = i0; i < i1; i += BLK) {
                            size_t n = std::min(BLK, i1 - i);
                            std::fill(mn, mn + n, NONE);
                            for (int k = 0; k < B; ++k) {
                                const int32_t* a = base + k * hw + i;
                                for (size_t j = 0; j < n; ++j) mn[j] = std::min(mn[j], a[j]);
                            }
                            for (size_t j = 0; j < n; ++j) dist[i + j] = root(mn[j]);
                            for (int k = 0; k < B; ++k) {
                                const int32_t* a = base + ((k + B - 1) % B) * hw + i;
                                const int32_t* b = base + k * hw + i;
                                const int32_t* c = base + ((k + 1) % B) * hw + i;
                                float* o = od + k * hw + i;
                                for (size_t j = 0; j < n; ++j) o[j] = root(std::min(std::min(a[j], b[j]), c[j]));
                            }
                        }
                    });
                }
            }
            run();
            t3 = now();
        }
        if (std::getenv("DTVO_TIMING"))
            std::fprintf(stderr, "dt_pyramid: alloc %.2f  edt %.2f  combine+grad %.2f ms\n", ms(t0, t1), ms(t1, t2), ms(t2, t3));
        py::list out;
        for (auto& l : L) {
            out.append(py::make_tuple(l.dist, l.bins > 0 ? py::object(l.od) : py::object(py::none())));
        }
        return out;
    }, py::arg("levels"), py::arg("threads") = 8);
}
