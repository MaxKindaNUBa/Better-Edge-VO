// DTVO C++ core: shared types and the per-point math of the edge alignment.
// Every function mirrors its Python counterpart in src/dtvo (tracking.py, se3.py,
// local_mapping.py); comments name it. Maps are float32, all arithmetic double.
#pragma once

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace dtvo {

using Mat4 = Eigen::Matrix4d;
using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

constexpr int N_TYPES = 5;

struct Cam {
    double fx, fy, cx, cy;
};

// One DT map (tracking.DTMap): views into NumPy arrays owned by Python.
struct DTView {
    int h = 0, w = 0, bins = 0;
    Cam cam{};
    const float* dist = nullptr;    // h*w
    const float* gx = nullptr;
    const float* gy = nullptr;
    const float* odist = nullptr;   // bins*h*w (A1a), null = plain DT
    const float* ogx = nullptr;
    const float* ogy = nullptr;
    const uint8_t* inside = nullptr;
    const uint8_t* blocked = nullptr;   // null = nothing blocked
    const float* vtx = nullptr;     // h*w*3 (A3), null = no depth term
    const float* nrm = nullptr;
};

// One reference level (tracking.RefLevel).
struct RefView {
    int n = 0;
    const double* P = nullptr;       // n*3
    const int64_t* types = nullptr;  // n
    const double* weights = nullptr; // n
    const double* theta = nullptr;   // n or null
    int m = 0;
    const double* icpP = nullptr;    // m*3 or null
};

struct TrackCfg {
    double huber_px = 1.5;
    double outlier_px[3] = {6, 8, 10};
    int iterations[3] = {10, 15, 25};
    double inlier_px = 2.0;
    double min_inlier_ratio = 0.25;
    double retry_inlier_ratio = 0.7;
    double icp_weight = 0.0, icp_huber = 1.5, icp_cap = 8.0;
};

// ------------------------------------------------------------------ se3.py
inline Mat3 hat(const Vec3& w) {
    Mat3 W;
    W << 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0;
    return W;
}

inline Mat3 so3_exp(const Vec3& w) {
    double th = w.norm();
    Mat3 W = hat(w);
    if (th < 1e-10) return Mat3::Identity() + W;
    return Mat3::Identity() + std::sin(th) / th * W + (1 - std::cos(th)) / (th * th) * (W * W);
}

inline Mat3 V_of(const Vec3& w) {
    double th = w.norm();
    Mat3 W = hat(w);
    if (th < 1e-10) return Mat3::Identity() + 0.5 * W;
    return Mat3::Identity() + (1 - std::cos(th)) / (th * th) * W + (th - std::sin(th)) / (th * th * th) * (W * W);
}

inline Mat4 se3_exp(const Vec6& xi) {
    Mat4 T = Mat4::Identity();
    Vec3 v = xi.head<3>(), w = xi.tail<3>();
    T.block<3, 3>(0, 0) = so3_exp(w);
    T.block<3, 1>(0, 3) = V_of(w) * v;
    return T;
}

inline Vec3 so3_log(const Mat3& R) {
    double c = std::clamp((R.trace() - 1) / 2, -1.0, 1.0);
    double th = std::acos(c);
    Vec3 v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (th < 1e-8) return 0.5 * v;
    if (M_PI - th < 1e-5) {
        Mat3 A = (R + Mat3::Identity()) / 2;
        int k;
        A.diagonal().maxCoeff(&k);
        Vec3 axis = A.col(k);
        return th * axis / axis.norm();
    }
    return th / (2 * std::sin(th)) * v;
}

inline Vec6 se3_log(const Mat4& T) {
    Vec3 w = so3_log(T.block<3, 3>(0, 0));
    Vec6 out;
    out.head<3>() = V_of(w).partialPivLu().solve(Vec3(T.block<3, 1>(0, 3)));
    out.tail<3>() = w;
    return out;
}

inline Mat4 inv(const Mat4& T) {
    Mat4 Ti = Mat4::Identity();
    Mat3 Rt = T.block<3, 3>(0, 0).transpose();
    Ti.block<3, 3>(0, 0) = Rt;
    Ti.block<3, 1>(0, 3) = -Rt * T.block<3, 1>(0, 3);
    return Ti;
}

inline Mat4 orthonormalize(const Mat4& T) {
    Eigen::JacobiSVD<Mat3> svd(T.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
    Mat3 U = svd.matrixU(), V = svd.matrixV();
    double s = (U * V.transpose()).determinant() < 0 ? -1.0 : 1.0;
    Mat4 out = T;
    out.block<3, 3>(0, 0) = U * Eigen::Vector3d(1, 1, s).asDiagonal() * V.transpose();
    return out;
}

// ------------------------------------------------------------------ preprocess.py
inline double kinect_sigma(double z) { return 0.0012 + 0.0019 * (z - 0.4) * (z - 0.4); }

// ------------------------------------------------------------------ robust loss (Huber)
inline double huber_w(double r, double k) {
    double a = std::fabs(r);
    return a <= k ? 1.0 : k / std::max(a, 1e-12);
}
inline double huber_c(double r, double k) {
    double a = std::fabs(r);
    return a <= k ? 0.5 * a * a : k * (a - 0.5 * k);
}

// ------------------------------------------------------------------ projection / sampling
struct Proj {
    double Pc[3];
    double u, v;
    bool valid;
    int b;   // direction bin (-1 = plain DT)
};

inline int orientation_bin(double theta, double roll, int bins) {
    double x = theta + roll;
    double m = std::fmod(x, M_PI);
    if (m != 0.0) {
        if (m < 0.0) m += M_PI;
    } else {
        m = 0.0;
    }
    int64_t b = (int64_t)std::floor(m / (M_PI / bins));
    return (int)(((b % bins) + bins) % bins);
}

inline void transform(const Mat4& T, const double* P, double* out) {
    out[0] = T(0, 0) * P[0] + T(0, 1) * P[1] + T(0, 2) * P[2] + T(0, 3);
    out[1] = T(1, 0) * P[0] + T(1, 1) * P[1] + T(1, 2) * P[2] + T(1, 3);
    out[2] = T(2, 0) * P[0] + T(2, 1) * P[1] + T(2, 2) * P[2] + T(2, 3);
}

// tracking.project for one point
inline Proj project_point(const DTView& dt, const Mat4& T, const double* P, const double* theta_i, double roll) {
    Proj p;
    transform(T, P, p.Pc);
    double z = p.Pc[2];
    p.u = dt.cam.fx * p.Pc[0] / z + dt.cam.cx;
    p.v = dt.cam.fy * p.Pc[1] / z + dt.cam.cy;
    bool ok = (z > 0.05) && (p.u >= 0) && (p.v >= 0) && (p.u < dt.w - 1.001) && (p.v < dt.h - 1.001);
    if (ok) ok = dt.inside[(int)std::nearbyint(p.v) * dt.w + (int)std::nearbyint(p.u)] != 0;
    p.valid = ok;
    p.b = (dt.odist && theta_i) ? orientation_bin(*theta_i, roll, dt.bins) : -1;
    return p;
}

inline double bilin(const float* img, int w, double u, double v) {
    int u0 = (int)std::floor(u), v0 = (int)std::floor(v);
    double a = u - u0, b = v - v0;
    const float* r0 = img + (size_t)v0 * w + u0;
    const float* r1 = r0 + w;
    return (1 - a) * (1 - b) * r0[0] + a * (1 - b) * r0[1] + (1 - a) * b * r1[0] + a * b * r1[1];
}

inline const float* layer(const float* stack, const DTView& dt, int b) {
    return stack + (size_t)b * dt.h * dt.w;
}

inline double sample_dist(const DTView& dt, const Proj& p) {
    if (!p.valid) return 0.0;
    return p.b < 0 ? bilin(dt.dist, dt.w, p.u, p.v) : bilin(layer(dt.odist, dt, p.b), dt.w, p.u, p.v);
}

// np.gradient of a float32 map at one pixel: central difference / 2, one-sided at the border
inline float grad_x_at(const float* d, int w, int x, int y) {
    const float* r = d + (size_t)y * w;
    if (x == 0) return (r[1] - r[0]) / 1.0f;
    if (x == w - 1) return (r[w - 1] - r[w - 2]) / 1.0f;
    return (r[x + 1] - r[x - 1]) / 2.0f;
}
inline float grad_y_at(const float* d, int w, int h, int x, int y) {
    if (y == 0) return (d[(size_t)w + x] - d[x]) / 1.0f;
    if (y == h - 1) return (d[(size_t)(h - 1) * w + x] - d[(size_t)(h - 2) * w + x]) / 1.0f;
    return (d[(size_t)(y + 1) * w + x] - d[(size_t)(y - 1) * w + x]) / 2.0f;
}

// bilinear sample of the gradient of map d, gradient computed on the fly: identical to sampling
// precomputed np.gradient maps (same float32 values at the four corners, same weights)
inline void bilin_grad(const float* d, int w, int h, double u, double v, double& gx, double& gy) {
    int u0 = (int)std::floor(u), v0 = (int)std::floor(v);
    double a = u - u0, b = v - v0;
    gx = (1 - a) * (1 - b) * grad_x_at(d, w, u0, v0) + a * (1 - b) * grad_x_at(d, w, u0 + 1, v0)
         + (1 - a) * b * grad_x_at(d, w, u0, v0 + 1) + a * b * grad_x_at(d, w, u0 + 1, v0 + 1);
    gy = (1 - a) * (1 - b) * grad_y_at(d, w, h, u0, v0) + a * (1 - b) * grad_y_at(d, w, h, u0 + 1, v0)
         + (1 - a) * b * grad_y_at(d, w, h, u0, v0 + 1) + a * b * grad_y_at(d, w, h, u0 + 1, v0 + 1);
}

inline void sample_grad(const DTView& dt, const Proj& p, double& gx, double& gy) {
    if (!p.valid) { gx = gy = 0.0; return; }
    if (p.b < 0 && !dt.gx) {
        bilin_grad(dt.dist, dt.w, dt.h, p.u, p.v, gx, gy);
        return;
    }
    if (p.b >= 0 && !dt.ogx) {
        bilin_grad(layer(dt.odist, dt, p.b), dt.w, dt.h, p.u, p.v, gx, gy);
        return;
    }
    if (p.b < 0) {
        gx = bilin(dt.gx, dt.w, p.u, p.v);
        gy = bilin(dt.gy, dt.w, p.u, p.v);
    } else {
        gx = bilin(layer(dt.ogx, dt, p.b), dt.w, p.u, p.v);
        gy = bilin(layer(dt.ogy, dt, p.b), dt.w, p.u, p.v);
    }
}

// tracking.blocked_points for one point (rounded projection into the blocked region)
inline bool blocked_point(const DTView& dt, const Mat4& T, const double* P) {
    if (!dt.blocked) return false;
    double Pc[3];
    transform(T, P, Pc);
    double z = Pc[2];
    double u = std::nearbyint(dt.cam.fx * Pc[0] / z + dt.cam.cx);
    double v = std::nearbyint(dt.cam.fy * Pc[1] / z + dt.cam.cy);
    if (!((z > 0.05) && (u >= 0) && (v >= 0) && (u < dt.w) && (v < dt.h))) return false;
    return dt.blocked[(int)v * dt.w + (int)u] != 0;
}

// d DT / d left twist of a point (dt_point_jacobian + pose_jacobian)
inline void pose_row(const double* Pc, double gx, double gy, const Cam& c, double* J) {
    double x = Pc[0], y = Pc[1], z = Pc[2], iz = 1.0 / z;
    double j0 = gx * c.fx * iz, j1 = gy * c.fy * iz, j2 = -(gx * c.fx * x + gy * c.fy * y) * iz * iz;
    J[0] = j0; J[1] = j1; J[2] = j2;
    J[3] = y * j2 - z * j1;   // Pc x j3
    J[4] = z * j0 - x * j2;
    J[5] = x * j1 - y * j0;
}

// ------------------------------------------------------------------ tracking API
struct TrackOut {
    Mat4 T_cr;
    double inlier_ratio = 0, energy = 0;
    std::vector<int64_t> type_inliers = std::vector<int64_t>(N_TYPES, 0);
    std::string hypothesis;
    bool lost = true;
};

TrackOut track(const std::vector<RefView>& refs, const std::vector<DTView>& dts,
               const std::vector<std::pair<std::string, Mat4>>& hyps, const TrackCfg& cfg);
TrackOut evaluate_pose(const RefView& ref, const DTView& dt0, const Mat4& T, const std::string& name,
                       const TrackCfg& cfg);
double level_energy(const RefView& ref, const DTView& dt, const Mat4& T, const TrackCfg& cfg, int level,
                    const std::vector<char>* keep);

}  // namespace dtvo
