// Tracking (tracking.py: level_energy, optimise_level, _align, evaluate_pose, track) in C++.
// Point loops run on the worker pool in a fixed number of chunks; partial sums are combined in
// chunk order, so results are repeatable and independent of the number of threads.
#include "core.hpp"
#include "pool.hpp"

#include <algorithm>
#include <numeric>

namespace dtvo {

namespace {

// keep = reference points not hidden behind a removed object at pose T (visible_points)
std::vector<char> visible(const RefView& ref, const DTView& dt, const Mat4& T) {
    std::vector<char> keep(ref.n, 1);
    if (!dt.blocked) return keep;
    parallel_chunks(ref.n, [&](int b, int e, int) {
        for (int i = b; i < e; ++i) keep[i] = !blocked_point(dt, T, ref.P + 3 * i);
    });
    return keep;
}

bool icp_active(const RefView& ref, const DTView& dt, const TrackCfg& cfg) {
    return cfg.icp_weight > 0 && ref.icpP && ref.m > 0 && dt.nrm;
}

// A3: point-to-plane residuals (Kinect sigmas) of the keyframe depth points (tracking._icp_core),
// optionally with their Jacobian rows.
struct IcpTerms {
    std::vector<double> r;
    std::vector<char> ok;
    std::vector<double> J;   // m*6, only where ok
};

IcpTerms icp_terms(const RefView& ref, const DTView& dt, const Mat4& T, const TrackCfg& cfg, bool with_jac) {
    IcpTerms out;
    out.r.assign(ref.m, cfg.icp_cap);
    out.ok.assign(ref.m, 0);
    if (with_jac) out.J.assign((size_t)ref.m * 6, 0.0);
    parallel_chunks(ref.m, [&](int jb, int je, int) {
    for (int j = jb; j < je; ++j) {
        double Pc[3];
        transform(T, ref.icpP + 3 * j, Pc);
        double z = Pc[2];
        double u = std::nearbyint(dt.cam.fx * Pc[0] / z + dt.cam.cx);
        double v = std::nearbyint(dt.cam.fy * Pc[1] / z + dt.cam.cy);
        if (!((z > 0.1) && (u >= 0) && (v >= 0) && (u < dt.w) && (v < dt.h))) continue;
        size_t px = (size_t)v * dt.w + (size_t)u;
        const float* n = dt.nrm + 3 * px;
        const float* q = dt.vtx + 3 * px;
        double n0 = n[0], n1 = n[1], n2 = n[2];
        if (!(std::sqrt(n0 * n0 + n1 * n1 + n2 * n2) > 0.5)) continue;
        if (dt.blocked && dt.blocked[px]) continue;
        double sig = kinect_sigma(std::max((double)q[2], 0.3));
        double rr = (n0 * (Pc[0] - q[0]) + n1 * (Pc[1] - q[1]) + n2 * (Pc[2] - q[2])) / sig;
        double sgn = (rr > 0) - (rr < 0);
        out.r[j] = std::min(std::fabs(rr), cfg.icp_cap) * sgn;
        out.ok[j] = std::fabs(rr) < cfg.icp_cap;
        if (with_jac) {
            double a = n0 / sig, b = n1 / sig, c = n2 / sig;
            double* Jr = &out.J[(size_t)j * 6];
            Jr[0] = a; Jr[1] = b; Jr[2] = c;
            Jr[3] = Pc[1] * c - Pc[2] * b;
            Jr[4] = Pc[2] * a - Pc[0] * c;
            Jr[5] = Pc[0] * b - Pc[1] * a;
        }
    }
    });
    return out;
}

double icp_energy(const IcpTerms& t, const TrackCfg& cfg) {
    double part[CHUNKS] = {};
    int m = (int)t.r.size();
    parallel_chunks(m, [&](int b, int e, int c) {
        double s = 0;
        for (int j = b; j < e; ++j) s += huber_c(t.r[j], cfg.icp_huber);
        part[c] = s;
    });
    double s = 0;
    for (double v : part) s += v;
    return cfg.icp_weight * (s / m);
}

// Everything optimise_level knows about one pose (tracking._LevelState)
struct LevelState {
    double E = 0;
    std::vector<Proj> pr;
    std::vector<double> r;
    IcpTerms icp;
    bool has_icp = false;
};

LevelState level_state(const RefView& ref, const DTView& dt, const Mat4& T, const TrackCfg& cfg, int level,
                       const std::vector<char>& keep, bool use_icp, bool icp_jac) {
    LevelState st;
    st.pr.resize(ref.n);
    st.r.resize(ref.n);
    double roll = std::atan2(T(1, 0), T(0, 0));
    double cap = cfg.outlier_px[level];
    double part[CHUNKS] = {};
    int cnt[CHUNKS] = {};
    parallel_chunks(ref.n, [&](int b, int e, int c) {
        double sum = 0;
        int nk = 0;
        for (int i = b; i < e; ++i) {
            st.pr[i] = project_point(dt, T, ref.P + 3 * i, ref.theta ? ref.theta + i : nullptr, roll);
            st.r[i] = sample_dist(dt, st.pr[i]);
            if (!keep[i]) continue;
            double rc = st.pr[i].valid ? std::min(st.r[i], cap) : cap;
            sum += ref.weights[i] * huber_c(rc, cfg.huber_px);
            ++nk;
        }
        part[c] = sum;
        cnt[c] = nk;
    });
    double sum = 0;
    int nk = 0;
    for (int c = 0; c < CHUNKS; ++c) {
        sum += part[c];
        nk += cnt[c];
    }
    st.E = sum / std::max(nk, 1);
    if (cfg.icp_weight > 0 && use_icp) {
        st.icp = icp_terms(ref, dt, T, cfg, icp_jac);
        st.has_icp = true;
        st.E += icp_energy(st.icp, cfg);
    }
    return st;
}

Mat4 optimise_level(const RefView& ref, const DTView& dt, Mat4 T, const TrackCfg& cfg, int level) {
    double lam = 1e-4;
    std::vector<char> keep = visible(ref, dt, T);   // fixed for this level
    int n_keep = (int)std::count(keep.begin(), keep.end(), 1);
    double cap = cfg.outlier_px[level];
    bool use_icp = icp_active(ref, dt, cfg);
    LevelState st = level_state(ref, dt, T, cfg, level, keep, use_icp, true);
    double E = st.E;
    for (int it = 0; it < cfg.iterations[level]; ++it) {
        Mat6 Hc[CHUNKS];
        Vec6 bc[CHUNKS];
        int nc[CHUNKS] = {};
        parallel_chunks(ref.n, [&](int ib, int ie, int c) {
            Mat6 H = Mat6::Zero();
            Vec6 b = Vec6::Zero();
            int n_use = 0;
            double J[6];
            for (int i = ib; i < ie; ++i) {
                const Proj& p = st.pr[i];
                if (!(p.valid && st.r[i] < cap && keep[i])) continue;
                double gx, gy;
                sample_grad(dt, p, gx, gy);
                pose_row(p.Pc, gx, gy, dt.cam, J);
                double w = ref.weights[i] * huber_w(st.r[i], cfg.huber_px);
                Eigen::Map<const Vec6> Jv(J);
                H.noalias() += (w * Jv) * Jv.transpose();
                b.noalias() += (w * st.r[i]) * Jv;
                ++n_use;
            }
            Hc[c] = H;
            bc[c] = b;
            nc[c] = n_use;
        });
        Mat6 H = Mat6::Zero();
        Vec6 b = Vec6::Zero();
        int n_use = 0;
        for (int c = 0; c < CHUNKS; ++c) {
            H += Hc[c];
            b += bc[c];
            n_use += nc[c];
        }
        if (n_use < 12) break;
        if (use_icp) {
            double s = cfg.icp_weight * std::max(n_keep, 1) / (double)ref.m;
            parallel_chunks(ref.m, [&](int jb, int je, int c) {
                Mat6 Hi = Mat6::Zero();
                Vec6 bi = Vec6::Zero();
                for (int j = jb; j < je; ++j) {
                    if (!st.icp.ok[j]) continue;
                    double wi = huber_w(st.icp.r[j], cfg.icp_huber) * s;
                    Eigen::Map<const Vec6> Jv(&st.icp.J[(size_t)j * 6]);
                    Hi.noalias() += (wi * Jv) * Jv.transpose();
                    bi.noalias() += (wi * st.icp.r[j]) * Jv;
                }
                Hc[c] = Hi;
                bc[c] = bi;
            });
            for (int c = 0; c < CHUNKS; ++c) {
                H += Hc[c];
                b += bc[c];
            }
        }
        bool improved = false;
        Vec6 delta = Vec6::Zero();
        for (int t = 0; t < 5; ++t) {
            Mat6 A = H;
            for (int k = 0; k < 6; ++k) A(k, k) += lam * (H(k, k) + 1e-9);
            delta = -A.partialPivLu().solve(b);
            if (!delta.allFinite()) break;   // singular system (numpy: LinAlgError)
            Mat4 T_new = se3_exp(delta) * T;
            LevelState st_new = level_state(ref, dt, T_new, cfg, level, keep, use_icp, true);
            if (st_new.E < E) {
                T = T_new;
                E = st_new.E;
                lam = std::max(lam / 4, 1e-7);
                st = std::move(st_new);
                improved = true;
                break;
            }
            lam *= 10;
        }
        if (!improved || delta.norm() < 1e-6) break;
    }
    return T;
}

TrackOut align(const std::vector<RefView>& refs, const std::vector<DTView>& dts, Mat4 T, const std::string& name,
               const TrackCfg& cfg) {
    int top = (int)refs.size() - 1;
    for (int lvl = top; lvl >= 0; --lvl) T = optimise_level(refs[lvl], dts[lvl], T, cfg, lvl);
    return evaluate_pose(refs[0], dts[0], orthonormalize(T), name, cfg);
}

}  // namespace

double level_energy(const RefView& ref, const DTView& dt, const Mat4& T, const TrackCfg& cfg, int level,
                    const std::vector<char>* keep) {
    std::vector<char> k = keep ? *keep : visible(ref, dt, T);
    return level_state(ref, dt, T, cfg, level, k, icp_active(ref, dt, cfg), false).E;
}

TrackOut evaluate_pose(const RefView& ref, const DTView& dt0, const Mat4& T, const std::string& name,
                       const TrackCfg& cfg) {
    TrackOut out;
    out.T_cr = T;
    out.hypothesis = name;
    std::vector<char> keep = visible(ref, dt0, T);
    double roll = std::atan2(T(1, 0), T(0, 0));
    int n_keep = 0, n_inl = 0;
    for (int i = 0; i < ref.n; ++i) {
        if (!keep[i]) continue;
        ++n_keep;
        Proj p = project_point(dt0, T, ref.P + 3 * i, ref.theta ? ref.theta + i : nullptr, roll);
        if (p.valid && sample_dist(dt0, p) < cfg.inlier_px) {
            ++n_inl;
            out.type_inliers[ref.types[i]] += 1;
        }
    }
    out.inlier_ratio = n_keep >= 12 ? (double)n_inl / n_keep : 0.0;
    out.energy = level_energy(ref, dt0, T, cfg, 0, &keep);
    out.lost = out.inlier_ratio < cfg.min_inlier_ratio;
    return out;
}

TrackOut track(const std::vector<RefView>& refs, const std::vector<DTView>& dts,
               const std::vector<std::pair<std::string, Mat4>>& hyps, const TrackCfg& cfg) {
    int top = (int)refs.size() - 1;
    std::vector<double> E(hyps.size());
    for (size_t k = 0; k < hyps.size(); ++k) E[k] = level_energy(refs[top], dts[top], hyps[k].second, cfg, top, nullptr);
    std::vector<size_t> order(hyps.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return E[a] < E[b]; });
    TrackOut best;
    bool have = false;
    for (size_t k : order) {
        TrackOut res = align(refs, dts, hyps[k].second, hyps[k].first, cfg);
        if (!have || res.energy < best.energy) {
            best = res;
            have = true;
        }
        // Safety net: a poor match usually means a wrong basin; try the other hypotheses
        if (best.inlier_ratio >= cfg.retry_inlier_ratio) break;
    }
    return best;
}

}  // namespace dtvo
