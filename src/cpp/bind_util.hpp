// Helpers shared by the Python bindings: NumPy views, 4x4 matrices, DT map views.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "core.hpp"

namespace dtvo_py {
namespace py = pybind11;
using namespace dtvo;
// Keeps converted arrays alive while C++ reads them.
struct Holder {
    std::vector<py::object> keep;

    template <typename T>
    const T* ptr(const py::handle& obj) {
        if (obj.is_none()) return nullptr;
        auto a = py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(obj);
        if (!a) throw std::runtime_error("cannot convert array");
        keep.push_back(a);
        return a.data();
    }
    template <typename T>
    py::array_t<T, py::array::c_style | py::array::forcecast> arr(const py::handle& obj) {
        auto a = py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(obj);
        if (!a) throw std::runtime_error("cannot convert array");
        keep.push_back(a);
        return a;
    }
};

inline Mat4 to_mat4(const py::handle& obj) {
    auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!a || a.size() != 16) throw std::runtime_error("expected a 4x4 matrix");
    Mat4 T;
    const double* d = a.data();
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) T(r, c) = d[r * 4 + c];
    return T;
}

inline py::array_t<double> from_mat4(const Mat4& T) {
    py::array_t<double> a({4, 4});
    auto m = a.mutable_unchecked<2>();
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = T(r, c);
    return a;
}

// dt: (dist, gx, gy, inside_u8, blocked_u8|None, odist|None, ogx|None, ogy|None, vtx|None, nrm|None,
//      fx, fy, cx, cy)
inline DTView dt_view(Holder& H, const py::tuple& t) {
    DTView d;
    auto dist = H.arr<float>(t[0]);
    d.h = (int)dist.shape(0);
    d.w = (int)dist.shape(1);
    d.dist = dist.data();
    d.gx = H.ptr<float>(t[1]);
    d.gy = H.ptr<float>(t[2]);
    d.inside = H.ptr<uint8_t>(t[3]);
    d.blocked = H.ptr<uint8_t>(t[4]);
    if (!t[5].is_none()) {
        auto od = H.arr<float>(t[5]);
        d.bins = (int)od.shape(0);
        d.odist = od.data();
        d.ogx = H.ptr<float>(t[6]);
        d.ogy = H.ptr<float>(t[7]);
    }
    d.vtx = H.ptr<float>(t[8]);
    d.nrm = H.ptr<float>(t[9]);
    d.cam = Cam{t[10].cast<double>(), t[11].cast<double>(), t[12].cast<double>(), t[13].cast<double>()};
    return d;
}

// ref: (P n x 3, types n, weights n, theta n | None, icpP m x 3 | None)
inline RefView ref_view(Holder& H, const py::tuple& t) {
    RefView r;
    auto P = H.arr<double>(t[0]);
    r.n = (int)P.shape(0);
    r.P = P.data();
    r.types = H.ptr<int64_t>(t[1]);
    r.weights = H.ptr<double>(t[2]);
    r.theta = H.ptr<double>(t[3]);
    if (!t[4].is_none()) {
        auto Q = H.arr<double>(t[4]);
        r.m = (int)Q.shape(0);
        r.icpP = Q.data();
    }
    return r;
}

}  // namespace dtvo_py
