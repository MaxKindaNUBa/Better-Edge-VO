// Window optimisation of the local mapper in C++ (local_mapping.py: LocalMapper._pair_state,
// _pair_terms, _energy, _build_system, _add_prior, optimise, marginalise_oldest).
// One call = what add_keyframe does after depth propagation: optimise the window, accept or
// undo the step (max keyframe shift), then marginalise the oldest keyframe if asked - with the
// same hidden-point sets (fixed at the first evaluation of each keyframe pair).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>

#include "bind_util.hpp"
#include "core.hpp"
#include "mapping.hpp"
#include "pool.hpp"

namespace py = pybind11;
using namespace dtvo;
using namespace dtvo_py;

namespace {

using Clock = std::chrono::steady_clock;
double T_energy = 0, T_build = 0, T_schur = 0;
inline double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct KF {
    int64_t id;
    Mat4 T_wk;
    int n = 0;                 // window points (ba_idx)
    const double* rays;        // n*3
    const double* theta;       // n
    const double* stat;        // n (B6 static weights, 1 without B6)
    const double* prior_d;     // n
    const double* prior_s;     // n (inf = no prior)
    std::vector<double> d;     // inverse depths (current estimate)
    DTView dt;                 // the keyframe's level-0 DT map
};

struct Prior {
    std::vector<int64_t> ids;
    Eigen::MatrixXd H;
    Eigen::VectorXd b;
    std::vector<Mat4> T0;
};

struct MapCfg {
    double huber_px, outlier_px;
    int iterations;
    double max_shift_m, max_shift_deg;
};

double rot_angle_deg(const Mat3& R) {
    return std::acos(std::clamp((R.trace() - 1) / 2, -1.0, 1.0)) * 180.0 / M_PI;
}

class Window {
public:
    std::vector<KF>& kfs;
    const MapCfg& cfg;
    Prior* prior;
    size_t K;
    // hidden points per (host, target) pair, fixed at the pair's first evaluation (per window step)
    std::vector<std::vector<char>> hidden;
    std::vector<char> has_hidden;

    Window(std::vector<KF>& k, const MapCfg& c, Prior* p)
        : kfs(k), cfg(c), prior(p), K(k.size()), hidden(K * K), has_hidden(K * K, 0) {}

    // m's window points in n's DT map: projections + DT values
    struct PairState {
        bool set = false;
        std::vector<Proj> pr;
        std::vector<double> r;
        Mat4 T_nm;
    };
    using States = std::vector<PairState>;   // index a * K + b

    std::vector<std::pair<size_t, size_t>> pairs() const {
        std::vector<std::pair<size_t, size_t>> out;
        for (size_t a = 0; a < K; ++a)
            for (size_t b = 0; b < K; ++b)
                if (a != b) out.emplace_back(a, b);
        return out;
    }

    // thread-safe for distinct pairs (each writes only its own hidden slot)
    PairState pair_state(size_t a, size_t bidx, const std::vector<Mat4>& poses, const std::vector<std::vector<double>>& depths) {
        const KF& m = kfs[a];
        const KF& n = kfs[bidx];
        PairState st;
        st.set = true;
        st.T_nm = inv(poses[bidx]) * poses[a];
        const std::vector<double>& d = depths[a];
        st.pr.resize(m.n);
        st.r.resize(m.n);
        double roll = std::atan2(st.T_nm(1, 0), st.T_nm(0, 0));
        size_t key = a * K + bidx;
        bool fresh = !has_hidden[key];
        if (fresh) hidden[key].assign(m.n, 0);
        double Pm[3];
        for (int i = 0; i < m.n; ++i) {
            const double* x = m.rays + 3 * i;
            Pm[0] = x[0] / d[i]; Pm[1] = x[1] / d[i]; Pm[2] = x[2] / d[i];
            st.pr[i] = project_point(n.dt, st.T_nm, Pm, m.theta + i, roll);
            st.r[i] = sample_dist(n.dt, st.pr[i]);
            if (fresh) hidden[key][i] = blocked_point(n.dt, st.T_nm, Pm);
        }
        if (fresh) has_hidden[key] = 1;
        return st;
    }

    double residual(size_t a, size_t b, const PairState& st, int i) const {
        if (hidden[a * K + b][i]) return 0.0;
        return st.pr[i].valid ? std::min(st.r[i], cfg.outlier_px) : cfg.outlier_px;
    }

    Eigen::VectorXd prior_delta(const std::vector<Mat4>& poses) const {
        Eigen::VectorXd dlt(6 * prior->ids.size());
        for (size_t k = 0; k < prior->ids.size(); ++k) {
            size_t idx = index_of(prior->ids[k]);
            dlt.segment<6>(6 * k) = se3_log(poses[idx] * inv(prior->T0[k]));
        }
        return dlt;
    }

    size_t index_of(int64_t id) const {
        for (size_t k = 0; k < K; ++k)
            if (kfs[k].id == id) return k;
        throw std::runtime_error("prior keyframe not in window");
    }

    // _energy (pairs in parallel, summed in pair order); states receives every pair's state
    double energy(const std::vector<Mat4>& poses, const std::vector<std::vector<double>>& depths, States* states) {
        auto P = pairs();
        std::vector<double> part(P.size());
        States local;
        States& st = states ? *states : local;
        st.assign(K * K, PairState());
        Pool::get().run((int)P.size(), [&](int p) {
            auto [a, b] = P[p];
            const KF& m = kfs[a];
            PairState s = pair_state(a, b, poses, depths);
            double e = 0;
            for (int i = 0; i < m.n; ++i) e += huber_c(residual(a, b, s, i), cfg.huber_px) * m.stat[i];
            part[p] = e;
            st[a * K + b] = std::move(s);
        });
        double E = 0;
        size_t p = 0;
        for (size_t a = 0; a < K; ++a) {
            const KF& m = kfs[a];
            for (size_t b = 0; b < K; ++b)
                if (b != a) E += part[p++];
            double s = 0;
            for (int i = 0; i < m.n; ++i) {
                if (!std::isfinite(m.prior_s[i])) continue;
                double e = (depths[a][i] - m.prior_d[i]) / m.prior_s[i];
                s += e * e;
            }
            E += 0.5 * s;
        }
        if (prior) {
            Eigen::VectorXd dlt = prior_delta(poses);
            E += prior->b.dot(dlt) + 0.5 * dlt.dot(prior->H * dlt);
        }
        return E;
    }

    struct System {
        Eigen::MatrixXd H_pp, H_pd;
        Eigen::VectorXd b_p, H_dd, b_d;
        std::vector<int> offs;
    };

    struct Contrib {   // one pair's share of the normal equations
        bool any = false;
        Mat6 pp = Mat6::Zero();
        Vec6 bp = Vec6::Zero();
        std::vector<int> g;
        std::vector<double> hdd, bd;
        std::vector<Vec6> pd;
    };

    Contrib contrib(size_t a, size_t bi, const PairState& st, const std::vector<Mat4>& poses,
                    const std::vector<std::vector<double>>& depths, int off) const {
        const KF& m = kfs[a];
        const KF& n = kfs[bi];
        Contrib c;
        const Mat3 R_wn = poses[bi].block<3, 3>(0, 0);
        const Mat3 R_nm = st.T_nm.block<3, 3>(0, 0);
        const Mat4& Tm = poses[a];
        const std::vector<char>& hid = hidden[a * K + bi];
        for (int i = 0; i < m.n; ++i) {
            const Proj& p = st.pr[i];
            double r = st.r[i];
            if (!(p.valid && r < cfg.outlier_px && !hid[i])) continue;
            c.any = true;
            double gx, gy;
            sample_grad(n.dt, p, gx, gy);
            const double* Pn = p.Pc;
            double iz = 1.0 / Pn[2];
            Vec3 j3(gx * n.dt.cam.fx * iz, gy * n.dt.cam.fy * iz,
                    -(gx * n.dt.cam.fx * Pn[0] + gy * n.dt.cam.fy * Pn[1]) * iz * iz);
            const double* x = m.rays + 3 * i;
            double dd = depths[a][i];
            Vec3 Pm(x[0] / dd, x[1] / dd, x[2] / dd);
            Vec3 Pw = Tm.block<3, 3>(0, 0) * Pm + Tm.block<3, 1>(0, 3);
            Vec3 jw = R_wn * j3;
            Vec6 Jh;
            Jh.head<3>() = jw;
            Jh.tail<3>() = Pw.cross(jw);
            Vec3 xr = R_nm * Vec3(x[0], x[1], x[2]);
            double Jd = -j3.dot(xr) / (dd * dd);
            double w = huber_w(r, cfg.huber_px) * m.stat[i];
            c.g.push_back(off + i);
            c.hdd.push_back(w * Jd * Jd);
            c.bd.push_back(w * Jd * r);
            c.bp.noalias() += (w * r) * Jh;
            c.pp.noalias() += (w * Jh) * Jh.transpose();
            c.pd.push_back(Jh * (w * Jd));
        }
        return c;
    }

    // _build_system (+ depth priors): pairs in parallel, accumulated in pair order
    System build(const std::vector<Mat4>& poses, const std::vector<std::vector<double>>& depths,
                 States* states, int host_only) {
        int F = (int)K - 1;
        System S;
        S.offs.assign(K + 1, 0);
        for (size_t a = 0; a < K; ++a) S.offs[a + 1] = S.offs[a] + (int)depths[a].size();
        int Np = S.offs[K];
        S.H_pp = Eigen::MatrixXd::Zero(6 * F, 6 * F);
        S.b_p = Eigen::VectorXd::Zero(6 * F);
        S.H_pd = Eigen::MatrixXd::Zero(6 * F, Np);
        S.H_dd = Eigen::VectorXd::Zero(Np);
        S.b_d = Eigen::VectorXd::Zero(Np);
        auto P = pairs();
        std::vector<Contrib> C(P.size());
        Pool::get().run((int)P.size(), [&](int p) {
            auto [a, b] = P[p];
            if (host_only >= 0 && (int)a != host_only) return;
            const PairState* st = (states && (*states)[a * K + b].set) ? &(*states)[a * K + b] : nullptr;
            PairState local;
            if (!st) {
                local = pair_state(a, b, poses, depths);
                st = &local;
            }
            C[p] = contrib(a, b, *st, poses, depths, S.offs[a]);
        });
        auto col = [&](size_t idx) { return (int)idx - 1; };   // window index -> free column (-1 = fixed)
        size_t p = 0;
        for (size_t a = 0; a < K; ++a) {
            for (size_t bi = 0; bi < K; ++bi) {
                if (bi == a) continue;
                const Contrib& c = C[p++];
                if (host_only >= 0 && (int)a != host_only) continue;
                for (size_t k = 0; k < c.g.size(); ++k) {
                    S.H_dd[c.g[k]] += c.hdd[k];
                    S.b_d[c.g[k]] += c.bd[k];
                }
                if (!c.any) continue;
                std::pair<int, double> hp[2] = {{col(a), 1.0}, {col(bi), -1.0}};
                for (auto [ci, sgn] : hp) {
                    if (ci < 0) continue;
                    S.b_p.segment<6>(6 * ci) += sgn * c.bp;
                    for (size_t k = 0; k < c.g.size(); ++k) S.H_pd.block<6, 1>(6 * ci, c.g[k]) += sgn * c.pd[k];
                    for (auto [cj, sgn2] : hp) {
                        if (cj < 0) continue;
                        S.H_pp.block<6, 6>(6 * ci, 6 * cj) += (sgn * sgn2) * c.pp;
                    }
                }
            }
            if (host_only >= 0 && (int)a != host_only) continue;
            const KF& m = kfs[a];
            for (int i = 0; i < m.n; ++i) {
                if (!std::isfinite(m.prior_s[i])) continue;
                double s2 = m.prior_s[i] * m.prior_s[i];
                S.H_dd[S.offs[a] + i] += 1.0 / s2;
                S.b_d[S.offs[a] + i] += (depths[a][i] - m.prior_d[i]) / s2;
            }
        }
        return S;
    }

    // Hpp - H_pd diag(1/Hdd) H_pd^T, the point dimension cut into chunks (parallel, summed in order)
    static Eigen::MatrixXd schur(const Eigen::MatrixXd& Hpp, const Eigen::MatrixXd& H_pd, const Eigen::VectorXd& Hdd) {
        int Np = (int)H_pd.cols();
        std::vector<Eigen::MatrixXd> part(CHUNKS);
        Pool::get().run(CHUNKS, [&](int c) {
            int b = chunk_begin(Np, c), e = chunk_begin(Np, c + 1);
            Eigen::MatrixXd Hs = H_pd.middleCols(b, e - b) * Hdd.segment(b, e - b).cwiseInverse().asDiagonal();
            part[c] = Hs * H_pd.middleCols(b, e - b).transpose();
        });
        Eigen::MatrixXd S = Hpp;
        for (auto& p : part) S -= p;
        return S;
    }

    void add_prior(Eigen::MatrixXd& H_pp, Eigen::VectorXd& b_p, const std::vector<Mat4>& poses) {
        if (!prior) return;
        Eigen::VectorXd dlt = prior_delta(poses);
        Eigen::VectorXd g = prior->b + prior->H * dlt;
        std::vector<int> sel;
        for (int64_t id : prior->ids) {
            int c = (int)index_of(id) - 1;
            for (int k = 0; k < 6; ++k) sel.push_back(6 * c + k);
        }
        for (size_t i = 0; i < sel.size(); ++i) {
            b_p[sel[i]] += g[i];
            for (size_t j = 0; j < sel.size(); ++j) H_pp(sel[i], sel[j]) += prior->H(i, j);
        }
    }
};

}  // namespace

void bind_mapping(py::module_& m) {
    // kfs: list of (id, T_wk, rays n x 3, theta n, static n, idepth n, prior_idepth n, prior_sigma n, dt)
    // prior: None | (ids, H, b, [T0...]); cfg: dict; marginalise: bool
    m.def("window_step", [](const py::list& kf_list, const py::object& prior_obj, const py::dict& c, bool marginalise) {
        Holder H;
        std::vector<KF> kfs;
        for (auto item : kf_list) {
            auto t = item.cast<py::tuple>();
            KF k;
            k.id = t[0].cast<int64_t>();
            k.T_wk = to_mat4(t[1]);
            auto rays = H.arr<double>(t[2]);
            k.n = (int)rays.shape(0);
            k.rays = rays.data();
            k.theta = H.ptr<double>(t[3]);
            k.stat = H.ptr<double>(t[4]);
            const double* d0 = H.ptr<double>(t[5]);
            k.d.assign(d0, d0 + k.n);
            k.prior_d = H.ptr<double>(t[6]);
            k.prior_s = H.ptr<double>(t[7]);
            k.dt = dt_view(H, t[8].cast<py::tuple>());
            kfs.push_back(std::move(k));
        }
        Prior prior;
        bool has_prior = !prior_obj.is_none();
        if (has_prior) {
            auto t = prior_obj.cast<py::tuple>();
            prior.ids = t[0].cast<std::vector<int64_t>>();
            auto Hm = H.arr<double>(t[1]);
            auto bm = H.arr<double>(t[2]);
            int nH = (int)bm.shape(0);
            prior.H = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(Hm.data(), nH, nH);
            prior.b = Eigen::Map<const Eigen::VectorXd>(bm.data(), nH);
            for (auto T0 : t[3].cast<py::list>()) prior.T0.push_back(to_mat4(T0));
        }
        MapCfg cfg{c["huber_px"].cast<double>(), c["outlier_px"].cast<double>(), c["iterations"].cast<int>(),
                   c["max_kf_shift_m"].cast<double>(), c["max_kf_shift_deg"].cast<double>()};

        bool rejected = false;
        double E0 = 0, E = 0, shift_m = 0;
        bool has_new_prior = false;
        Prior new_prior;
        {
            py::gil_scoped_release nogil;
            Window W(kfs, cfg, has_prior ? &prior : nullptr);
            size_t K = kfs.size();
            std::vector<Mat4> poses(K);
            std::vector<std::vector<double>> depths(K);
            for (size_t a = 0; a < K; ++a) {
                poses[a] = kfs[a].T_wk;
                depths[a] = kfs[a].d;
            }
            // ---- optimise
            Window::States states;
            T_energy = T_build = T_schur = 0;
            auto tw = Clock::now();
            E = W.energy(poses, depths, &states);
            T_energy += since(tw);
            E0 = E;
            double lam = 1e-3;
            int F = (int)K - 1;
            for (int it = 0; it < cfg.iterations; ++it) {
                auto tb = Clock::now();
                Window::System S = W.build(poses, depths, &states, -1);
                W.add_prior(S.H_pp, S.b_p, poses);
                T_build += since(tb);
                bool accepted = false;
                for (int t = 0; t < 4; ++t) {
                    auto ts = Clock::now();
                    Eigen::VectorXd Hdd = S.H_dd * (1 + lam);
                    Hdd.array() += 1e-9;
                    Eigen::MatrixXd Hpp = S.H_pp;
                    for (int k = 0; k < 6 * F; ++k) Hpp(k, k) += lam * S.H_pp(k, k) + 1e-9;
                    Eigen::MatrixXd Sc = Window::schur(Hpp, S.H_pd, Hdd);
                    Eigen::VectorXd rhs = S.b_p - S.H_pd * S.b_d.cwiseQuotient(Hdd);
                    Eigen::VectorXd dp = -Sc.partialPivLu().solve(rhs);
                    if (!dp.allFinite()) {
                        lam *= 10;
                        continue;
                    }
                    Eigen::VectorXd dd = -(S.b_d + S.H_pd.transpose() * dp).cwiseQuotient(Hdd);
                    std::vector<Mat4> np = poses;
                    for (int i = 0; i < F; ++i) np[i + 1] = se3_exp(dp.segment<6>(6 * i)) * poses[i + 1];
                    std::vector<std::vector<double>> nd(K);
                    for (size_t a = 0; a < K; ++a) {
                        nd[a].resize(depths[a].size());
                        for (size_t i = 0; i < depths[a].size(); ++i)
                            nd[a][i] = std::max(depths[a][i] + dd[S.offs[a] + (int)i], 1e-3);
                    }
                    T_schur += since(ts);
                    Window::States ns;
                    auto te = Clock::now();
                    double E_new = W.energy(np, nd, &ns);
                    T_energy += since(te);
                    if (E_new < E) {
                        poses = std::move(np);
                        depths = std::move(nd);
                        E = E_new;
                        states = std::move(ns);
                        lam = std::max(lam / 3, 1e-6);
                        accepted = true;
                        break;
                    }
                    lam *= 8;
                }
                if (!accepted) break;
            }
            if (std::getenv("DTVO_TIMING"))
                std::fprintf(stderr, "window_step: energy %.1f  build %.1f  schur %.1f ms (window %zu, points %d)\n",
                             T_energy, T_build, T_schur, K, (int)depths[0].size() * (int)K);
            double shift_deg = 0;
            for (size_t a = 0; a < K; ++a) {
                shift_m = std::max(shift_m, (poses[a].block<3, 1>(0, 3) - kfs[a].T_wk.block<3, 1>(0, 3)).norm());
                shift_deg = std::max(shift_deg, rot_angle_deg(poses[a].block<3, 3>(0, 0).transpose() * kfs[a].T_wk.block<3, 3>(0, 0)));
            }
            if (shift_m > cfg.max_shift_m || shift_deg > cfg.max_shift_deg) {
                rejected = true;
            } else {
                for (size_t a = 0; a < K; ++a) {
                    kfs[a].T_wk = orthonormalize(poses[a]);
                    kfs[a].d = depths[a];
                }
            }
            // ---- marginalise the oldest keyframe (its points -> prior on the other poses)
            if (marginalise) {
                std::vector<Mat4> P(K);
                std::vector<std::vector<double>> D(K);
                for (size_t a = 0; a < K; ++a) {
                    P[a] = kfs[a].T_wk;
                    D[a] = kfs[a].d;
                }
                Window::System S = W.build(P, D, nullptr, 0);
                int n0 = S.offs[1];
                Eigen::VectorXd Hd = S.H_dd.head(n0).array() + 1e-9;
                Eigen::MatrixXd Hpd0 = S.H_pd.leftCols(n0);
                Eigen::MatrixXd Hm = Window::schur(S.H_pp, Hpd0, Hd);
                Eigen::VectorXd bm = S.b_p - Hpd0 * S.b_d.head(n0).cwiseQuotient(Hd);
                W.add_prior(Hm, bm, P);
                if (F > 1) {
                    int nk = 6 * (F - 1);
                    Eigen::MatrixXd Hk = Hm.bottomRightCorner(nk, nk);
                    new_prior.H = 0.5 * (Hk + Hk.transpose());
                    new_prior.b = bm.tail(nk);
                    for (size_t a = 2; a < K; ++a) {
                        new_prior.ids.push_back(kfs[a].id);
                        new_prior.T0.push_back(P[a]);
                    }
                    has_new_prior = true;
                }
            }
        }
        py::dict out;
        out["rejected"] = rejected;
        out["E0"] = E0;
        out["E"] = E;
        out["shift_m"] = shift_m;
        py::list poses_out, depths_out;
        for (auto& k : kfs) {
            poses_out.append(from_mat4(k.T_wk));
            depths_out.append(py::array_t<double>((py::ssize_t)k.d.size(), k.d.data()));
        }
        out["poses"] = poses_out;
        out["depths"] = depths_out;
        if (marginalise && has_new_prior) {
            py::list T0;
            for (auto& T : new_prior.T0) T0.append(from_mat4(T));
            int nk = (int)new_prior.b.size();
            py::array_t<double> Hm({nk, nk});
            auto hm = Hm.mutable_unchecked<2>();
            for (int i = 0; i < nk; ++i)
                for (int j = 0; j < nk; ++j) hm(i, j) = new_prior.H(i, j);
            out["prior"] = py::make_tuple(new_prior.ids, Hm,
                                          py::array_t<double>((py::ssize_t)nk, new_prior.b.data()), T0);
        } else {
            out["prior"] = py::none();
        }
        return out;
    });
}
