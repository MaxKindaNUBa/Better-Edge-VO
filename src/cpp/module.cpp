// Python bindings of the DTVO C++ core (module src.dtvo._core). NumPy arrays are viewed, not
// copied (converted only if their dtype / layout differs); the GIL is released while C++ runs,
// so other Python threads (frame prefetch, mapping) work at the same time.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <xmmintrin.h>

#include <chrono>
#include <mutex>
#include <set>
#include <thread>

#include "pool.hpp"

#include <Eigen/Core>

#include "bind_util.hpp"
#include "core.hpp"
#include "mapping.hpp"
#include "dtmaps.hpp"
#include "prep.hpp"
#include "masks.hpp"

namespace py = pybind11;
using namespace dtvo;

using namespace dtvo_py;

namespace {

TrackCfg track_cfg(const py::dict& c) {
    TrackCfg k;
    k.huber_px = c["huber_px"].cast<double>();
    auto op = c["outlier_px"].cast<std::vector<double>>();
    auto it = c["iterations"].cast<std::vector<int>>();
    for (int i = 0; i < 3; ++i) {
        k.outlier_px[i] = op.at(i);
        k.iterations[i] = it.at(i);
    }
    k.inlier_px = c["inlier_px"].cast<double>();
    k.min_inlier_ratio = c["min_inlier_ratio"].cast<double>();
    k.retry_inlier_ratio = c["retry_inlier_ratio"].cast<double>();
    k.icp_weight = c["icp_weight"].cast<double>();
    k.icp_huber = c["icp_huber"].cast<double>();
    k.icp_cap = c["icp_cap"].cast<double>();
    return k;
}

py::dict track_out(const TrackOut& o) {
    py::dict d;
    d["T_cr"] = from_mat4(o.T_cr);
    d["inlier_ratio"] = o.inlier_ratio;
    d["type_inliers"] = py::array_t<int64_t>((py::ssize_t)o.type_inliers.size(), o.type_inliers.data());
    d["energy"] = o.energy;
    d["hypothesis"] = o.hypothesis;
    d["lost"] = o.lost;
    return d;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "DTVO C++ core: tracking, window optimisation, distance maps";

    // Eigen blocks its matrix products by the CPU cache sizes it reads (CPUID) on first use, from
    // whichever core that runs on. Hybrid CPUs report different caches per core type (i7-13650HX:
    // P-core L1 48 KB / L2 1.25 MB, E-core 32 KB / 2 MB), and a different blocking changes the
    // summation order, i.e. the rounding of the window optimisation - results depended on where
    // the scheduler put the first product (e.g. on an E-core while YOLO kept the P-cores busy).
    // Fixed sizes (this machine's P-core values) make the products the same everywhere.
    Eigen::setCpuCacheSizes(48 * 1024, 1280 * 1024, 24 * 1024 * 1024);

    m.def("track", [](const py::list& refs, const py::list& dts, const py::list& hyps, const py::dict& cfg) {
        Holder H;
        std::vector<RefView> R;
        std::vector<DTView> D;
        for (auto r : refs) R.push_back(ref_view(H, r.cast<py::tuple>()));
        for (auto d : dts) D.push_back(dt_view(H, d.cast<py::tuple>()));
        std::vector<std::pair<std::string, Mat4>> hy;
        for (auto h : hyps) {
            auto t = h.cast<py::tuple>();
            hy.emplace_back(t[0].cast<std::string>(), to_mat4(t[1]));
        }
        TrackCfg c = track_cfg(cfg);
        TrackOut out;
        {
            py::gil_scoped_release nogil;
            out = track(R, D, hy, c);
        }
        return track_out(out);
    });

    m.def("evaluate_pose", [](const py::tuple& ref, const py::tuple& dt, const py::handle& T, const std::string& name,
                              const py::dict& cfg) {
        Holder H;
        RefView r = ref_view(H, ref);
        DTView d = dt_view(H, dt);
        Mat4 TT = to_mat4(T);
        TrackCfg c = track_cfg(cfg);
        TrackOut out;
        {
            py::gil_scoped_release nogil;
            out = evaluate_pose(r, d, TT, name, c);
        }
        return track_out(out);
    });

    m.def("level_energy", [](const py::tuple& ref, const py::tuple& dt, const py::handle& T, const py::dict& cfg,
                             int level) {
        Holder H;
        RefView r = ref_view(H, ref);
        DTView d = dt_view(H, dt);
        Mat4 TT = to_mat4(T);
        TrackCfg c = track_cfg(cfg);
        py::gil_scoped_release nogil;
        return level_energy(r, d, TT, c, level, nullptr);
    });

    // diagnostic: SSE control/status register (bit 15 FTZ, bit 6 DAZ) of the calling thread and of
    // the threads of both worker pools
    m.def("fp_state", [] {
        py::gil_scoped_release nogil;
        std::mutex mu;
        std::set<unsigned> pool_csr, dt_csr;
        auto probe = [&](std::set<unsigned>& out) {
            return [&](int) {
                unsigned c = _mm_getcsr() & 0xFFC0;   // control bits only
                std::lock_guard<std::mutex> lk(mu);
                out.insert(c);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            };
        };
        dtvo::Pool::get().run(64, probe(pool_csr));
        dtvo::Pool::dt().run(64, probe(dt_csr));
        unsigned main_csr = _mm_getcsr() & 0xFFC0;
        py::gil_scoped_acquire g;
        return py::make_tuple(main_csr, std::vector<unsigned>(pool_csr.begin(), pool_csr.end()),
                              std::vector<unsigned>(dt_csr.begin(), dt_csr.end()));
    });

    // diagnostic: the CPU cache sizes Eigen blocks its matrix products with
    m.def("eigen_cache_sizes", [] {
        return py::make_tuple(Eigen::l1CacheSize(), Eigen::l2CacheSize(), Eigen::l3CacheSize());
    });

    bind_mapping(m);
    bind_dtmaps(m);
    bind_prep(m);
    bind_masks(m);
}
