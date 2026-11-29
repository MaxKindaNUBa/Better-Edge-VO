// object_mask.cut_out (box 3: cut the object out with depth) in C++, without the GIL.
// Same steps and arithmetic as the Python version (checked on real detections):
//   morphology / connected components: OpenCV (integer operations, same kernels via
//   getStructuringElement); object distance: NumPy's float64 arange edges + searchsorted
//   histogram + float32 median; depth band test in float32 (NumPy evaluates float32 arrays with
//   Python floats in float32).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "masks.hpp"

namespace py = pybind11;

namespace {

enum Source { SRC_DEPTH = 0, SRC_LOW_DEPTH = 1, SRC_SMALL = 2, SRC_NETWORK = 3, SRC_BOX = 4 };

cv::Mat disk(int r) { return cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1)); }

// object_mask._morph_local: dilation / erosion of the set pixels' bounding box grown by r + 1
cv::Mat morph_local(const cv::Mat& mask, int r, const cv::Rect& box, bool erode) {
    cv::Mat out = cv::Mat::zeros(mask.size(), CV_8U);
    if (box.area() == 0) return out;
    int y0 = std::max(0, box.y - r - 1), y1 = std::min(mask.rows, box.y + box.height + r + 1);
    int x0 = std::max(0, box.x - r - 1), x1 = std::min(mask.cols, box.x + box.width + r + 1);
    cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    cv::Mat crop = mask(roi), res;
    if (r > 0) {
        if (erode)
            cv::erode(crop, res, disk(r));
        else
            cv::dilate(crop, res, disk(r));
    } else {
        res = crop;
    }
    cv::Mat dst = out(roi);
    cv::compare(res, 0, dst, cv::CMP_GT);
    out.setTo(1, out);   // 255 -> 1
    return out;
}

// object_mask.object_distance with NumPy's semantics
double object_distance(std::vector<float>& z, double bin_m) {
    if (z.empty()) return 0.0;
    float zmin = *std::min_element(z.begin(), z.end()), zmax = *std::max_element(z.begin(), z.end());
    // np.arange(z.min(), z.max() + 2 * bin, bin) with float32 scalars (NEP 50): the stop, the
    // length and the second edge are computed in float32, the rest (DOUBLE_fill) in float64
    const float binf = (float)bin_m;
    float stopf = zmax + (float)(2 * bin_m);
    float lenf = (stopf - zmin) / binf;
    long n_edges = (long)std::ceil((double)lenf);
    if (n_edges < 2) return (double)z[0];
    std::vector<double> e(n_edges);
    double start = zmin;
    e[0] = start;
    e[1] = (double)(zmin + binf);
    double delta = e[1] - e[0];
    for (long i = 2; i < n_edges; ++i) e[i] = start + (double)i * delta;
    long nb = n_edges - 1;
    std::vector<long> hist(nb, 0);
    for (float zf : z) {
        double x = zf;
        // bin k: e[k] <= x < e[k+1]; the last bin also takes x == e[last]
        long k = (long)(std::upper_bound(e.begin(), e.end(), x) - e.begin()) - 1;
        if (k == nb && x == e[nb]) k = nb - 1;
        if (k >= 0 && k < nb) ++hist[k];
    }
    long arg = (long)(std::max_element(hist.begin(), hist.end()) - hist.begin());   // first maximum
    double peak = e[arg] + bin_m / 2;
    std::vector<float> near;
    for (float zf : z)
        if (std::fabs((double)zf - peak) <= 3 * bin_m) near.push_back(zf);
    if (near.empty()) return peak;
    size_t m = near.size();
    std::nth_element(near.begin(), near.begin() + m / 2, near.end());
    float hi = near[m / 2];
    if (m % 2) return (double)hi;
    float lo = *std::max_element(near.begin(), near.begin() + m / 2);
    return (double)((lo + hi) / 2.0f);   // np.median of float32: float32 mean of the two middle values
}

inline double kinect_sigma(double z) { return 0.0012 + 0.0019 * ((z - 0.4) * (z - 0.4)); }

}  // namespace

void bind_masks(py::module_& m) {
    // net: uint8 h x w (rough network mask), depth float32, valid uint8, disc uint8 (depth jumps),
    // roi (y1, y2, x1, x2) = widened box, has_net (False: box-only detector), refine, config values
    // -> (mask uint8 h x w, source code, z0, coverage)
    m.def("cut_out", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> net_a,
                        py::array_t<float, py::array::c_style | py::array::forcecast> depth_a,
                        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> valid_a,
                        py::object disc_obj, py::tuple roi_t, bool has_net, bool refine,
                        double min_depth_coverage, double bin_m, double extent_m, double extent_sigma,
                        int core_erode_px, int leash_px, double min_keep_ratio, int close_px, int margin_px) {
        const int h = (int)net_a.shape(0), w = (int)net_a.shape(1);
        int ry1 = roi_t[0].cast<int>(), ry2 = roi_t[1].cast<int>(), rx1 = roi_t[2].cast<int>(), rx2 = roi_t[3].cast<int>();
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> disc_a;
        if (!disc_obj.is_none()) disc_a = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(disc_obj);
        py::array_t<uint8_t> out_a({h, w});
        int source = SRC_DEPTH;
        double z0 = 0.0, coverage = 0.0;
        {
            py::gil_scoped_release nogil;
            cv::Mat net(h, w, CV_8U, (void*)net_a.data());
            cv::Mat depth(h, w, CV_32F, (void*)depth_a.data());
            cv::Mat valid(h, w, CV_8U, (void*)valid_a.data());
            cv::Mat out(h, w, CV_8U, out_a.mutable_data());
            cv::Rect nbox = cv::boundingRect(net);
            cv::Mat fallback = morph_local(net, margin_px, nbox, false);
            long n_net = cv::countNonZero(net);
            long n_cov = 0;
            if (n_net) {
                for (int y = nbox.y; y < nbox.y + nbox.height; ++y)
                    for (int x = nbox.x; x < nbox.x + nbox.width; ++x)
                        if (net.at<uint8_t>(y, x) && valid.at<uint8_t>(y, x)) ++n_cov;
                coverage = (double)n_cov / (double)n_net;
            }
            auto finish = [&](const cv::Mat& m, int src) {
                m.copyTo(out);
                source = src;
            };
            if (!refine) {
                finish(fallback, has_net ? SRC_NETWORK : SRC_BOX);
            } else if (n_net == 0 || coverage < min_depth_coverage) {
                finish(fallback, SRC_LOW_DEPTH);
            } else {
                cv::Mat core = morph_local(net, core_erode_px, nbox, true);
                cv::Mat netv;
                cv::bitwise_and(net, valid, netv);
                cv::bitwise_and(core, valid, core);
                if (cv::countNonZero(core) < 20) core = netv;
                std::vector<float> zs;
                for (int y = 0; y < h; ++y) {
                    const uint8_t* c = core.ptr<uint8_t>(y);
                    const float* d = depth.ptr<float>(y);
                    for (int x = 0; x < w; ++x)
                        if (c[x]) zs.push_back(d[x]);
                }
                z0 = object_distance(zs, bin_m);
                double extent = std::max(extent_m, extent_sigma * kinect_sigma(z0));
                const float z0f = (float)z0, extf = (float)extent;
                cv::Rect roi(rx1, ry1, rx2 - rx1, ry2 - ry1);
                cv::Mat band = cv::Mat::zeros(roi.size(), CV_8U);
                for (int y = 0; y < roi.height; ++y) {
                    const float* d = depth.ptr<float>(ry1 + y) + rx1;
                    const uint8_t* v = valid.ptr<uint8_t>(ry1 + y) + rx1;
                    const uint8_t* dc = disc_a ? disc_a.data() + (size_t)(ry1 + y) * w + rx1 : nullptr;
                    uint8_t* b = band.ptr<uint8_t>(y);
                    for (int x = 0; x < roi.width; ++x)
                        b[x] = v[x] && !(dc && dc[x]) && (std::fabs(d[x] - z0f) <= extf);
                }
                cv::Mat lab;
                int nlab = cv::connectedComponents(band, lab, 8, CV_32S);
                std::vector<long> hits(nlab, 0), sizes(nlab, 0);
                cv::Mat seed = core(roi);
                for (int y = 0; y < roi.height; ++y) {
                    const int* l = lab.ptr<int>(y);
                    const uint8_t* s = seed.ptr<uint8_t>(y);
                    for (int x = 0; x < roi.width; ++x) {
                        ++sizes[l[x]];
                        if (s[x]) ++hits[l[x]];
                    }
                }
                std::vector<uint8_t> keep(nlab, 0);
                for (int k = 1; k < nlab; ++k) keep[k] = (double)hits[k] >= std::max(30.0, 0.05 * (double)sizes[k]);
                cv::Mat leash = morph_local(net, leash_px, nbox, false)(roi);
                cv::Mat grown = cv::Mat::zeros(roi.size(), CV_8U);
                long n_grown = 0;
                for (int y = 0; y < roi.height; ++y) {
                    const int* l = lab.ptr<int>(y);
                    const uint8_t* le = leash.ptr<uint8_t>(y);
                    uint8_t* g = grown.ptr<uint8_t>(y);
                    for (int x = 0; x < roi.width; ++x) {
                        g[x] = keep[l[x]] && le[x];
                        n_grown += g[x];
                    }
                }
                if ((double)n_grown < min_keep_ratio * (double)n_net) {
                    finish(fallback, SRC_SMALL);
                } else {
                    for (int y = 0; y < roi.height; ++y) {   // g. depth holes inside the object
                        const uint8_t* nr = net.ptr<uint8_t>(ry1 + y) + rx1;
                        const uint8_t* v = valid.ptr<uint8_t>(ry1 + y) + rx1;
                        uint8_t* g = grown.ptr<uint8_t>(y);
                        for (int x = 0; x < roi.width; ++x) g[x] = g[x] || (nr[x] && !v[x]);
                    }
                    cv::Mat closed;
                    cv::morphologyEx(grown, closed, cv::MORPH_CLOSE, disk(close_px));
                    cv::Mat full = cv::Mat::zeros(h, w, CV_8U);
                    cv::Mat fr = full(roi);
                    cv::compare(closed, 0, fr, cv::CMP_GT);
                    full.setTo(1, full);
                    finish(morph_local(full, margin_px, roi, false), SRC_DEPTH);
                }
            }
        }
        return py::make_tuple(out_a, source, z0, coverage);
    });
}
