// notedream/interp_lab.cpp - Native mechanistic interpretability engine (InterpLab).

#include "notedream/interp_lab.hpp"
#include "notedream/steering_engine.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-model.h"
#endif

namespace notedream {
namespace {

using json = nlohmann::json;

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    using namespace std::chrono;
    return static_cast<double>(duration_cast<microseconds>(steady_clock::now() - t0).count()) / 1000.0;
}

inline double dot_f32_d(const float* a, const float* b, std::size_t n) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

inline double norm2_f32_d(const float* a, std::size_t n) {
    return std::sqrt(dot_f32_d(a, a, n));
}

inline float cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0f;
    const double na = norm2_f32_d(a.data(), n);
    const double nb = norm2_f32_d(b.data(), n);
    if (na <= 1e-12 || nb <= 1e-12) return 0.0f;
    const double c = dot_f32_d(a.data(), b.data(), n) / (na * nb);
    if (!std::isfinite(c)) return 0.0f;
    return static_cast<float>(std::clamp(c, -1.0, 1.0));
}

inline std::vector<float> unit_copy(const std::vector<float>& v) {
    std::vector<float> out = v;
    const double n = norm2_f32_d(out.data(), out.size());
    if (n > 1e-12 && std::isfinite(n)) {
        const float inv = static_cast<float>(1.0 / n);
        for (float& x : out) {
            x = std::isfinite(x) ? x * inv : 0.0f;
        }
    } else {
        std::fill(out.begin(), out.end(), 0.0f);
    }
    return out;
}

std::string sanitize_utf8_bytes(const char* data, std::size_t len) {
    std::string out;
    out.reserve(len);
    std::size_t i = 0;
    while (i < len) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        std::size_t seq = 0;
        if (c <= 0x7F) {
            seq = 1;
        } else if ((c & 0xE0) == 0xC0 && c >= 0xC2 && i + 1 < len &&
                   (static_cast<unsigned char>(data[i + 1]) & 0xC0) == 0x80) {
            seq = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < len &&
                   (static_cast<unsigned char>(data[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(data[i + 2]) & 0xC0) == 0x80) {
            const unsigned int cp = ((c & 0x0Fu) << 12) |
                                    ((static_cast<unsigned char>(data[i + 1]) & 0x3Fu) << 6) |
                                    (static_cast<unsigned char>(data[i + 2]) & 0x3Fu);
            if (cp >= 0x0800 && !(cp >= 0xD800 && cp <= 0xDFFF)) seq = 3;
        } else if ((c & 0xF8) == 0xF0 && c <= 0xF4 && i + 3 < len &&
                   (static_cast<unsigned char>(data[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(data[i + 2]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(data[i + 3]) & 0xC0) == 0x80) {
            const unsigned int cp = ((c & 0x07u) << 18) |
                                    ((static_cast<unsigned char>(data[i + 1]) & 0x3Fu) << 12) |
                                    ((static_cast<unsigned char>(data[i + 2]) & 0x3Fu) << 6) |
                                    (static_cast<unsigned char>(data[i + 3]) & 0x3Fu);
            if (cp >= 0x10000 && cp <= 0x10FFFF) seq = 4;
        }
        if (seq > 0) {
            out.append(data + i, seq);
            i += seq;
        } else {
            char hex[8];
            std::snprintf(hex, sizeof(hex), "<0x%02X>", static_cast<unsigned int>(c));
            out += hex;
            ++i;
        }
    }
    return out;
}

std::string safe_dump(const json& j, int indent = -1) {
    return j.dump(indent, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string make_error_json(const std::string& msg) {
    json j;
    j["ok"] = false;
    j["error"] = msg;
    return safe_dump(j);
}

} // namespace

// ===========================================================================
// 3.1 Reusable Math & Statistics Helpers
// ===========================================================================

bool jacobi_symmetric_eigen(const std::vector<double>& sym_mat,
                            int n,
                            std::vector<double>& eigenvalues,
                            std::vector<double>& eigenvectors) {
    if (n <= 0 || sym_mat.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(n)) {
        return false;
    }

    std::vector<double> a = sym_mat;
    // Symmetrize defensively.
    double max_diag = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(a[i * n + i])) a[i * n + i] = 0.0;
        max_diag = std::max(max_diag, std::fabs(a[i * n + i]));
        for (int j = i + 1; j < n; ++j) {
            const double avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = std::isfinite(avg) ? avg : 0.0;
            a[j * n + i] = a[i * n + j];
        }
    }

    std::vector<double> v(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        v[i * n + i] = 1.0;
    }

    const double tol = 1e-13 * std::max(1.0, max_diag);
    constexpr int kMaxSweeps = 100;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                max_off = std::max(max_off, std::fabs(apq));
                if (std::fabs(apq) <= tol) continue;

                const double app = a[p * n + p];
                const double aqq = a[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = a[r * n + p];
                    const double arq = a[r * n + q];
                    a[r * n + p] = c * arp - s * arq;
                    a[p * n + r] = a[r * n + p];
                    a[r * n + q] = s * arp + c * arq;
                    a[q * n + r] = a[r * n + q];
                }

                for (int r = 0; r < n; ++r) {
                    const double vrp = v[r * n + p];
                    const double vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off <= tol) break;
    }

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return a[i * n + i] > a[j * n + j];
    });

    eigenvalues.resize(n);
    eigenvectors.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        const int col = order[i];
        eigenvalues[i] = a[col * n + col];
        double nsq = 0.0;
        for (int r = 0; r < n; ++r) {
            const double val = v[r * n + col];
            eigenvectors[static_cast<std::size_t>(i) * n + r] = val;
            nsq += val * val;
        }
        const double inv = nsq > 1e-24 ? (1.0 / std::sqrt(nsq)) : 0.0;
        for (int r = 0; r < n; ++r) {
            eigenvectors[static_cast<std::size_t>(i) * n + r] *= inv;
        }
    }
    return true;
}

bool compute_neutral_pca_basis(const std::vector<std::vector<float>>& neutral_vecs,
                               int k,
                               std::vector<std::vector<float>>& basis_out,
                               float& explained_var_ratio_out) {
    basis_out.clear();
    explained_var_ratio_out = 0.0f;
    if (neutral_vecs.empty()) return false;
    const std::size_t dim = neutral_vecs[0].size();
    if (dim == 0) return false;
    for (const auto& v : neutral_vecs) {
        if (v.size() != dim) return false;
    }
    const int n0 = static_cast<int>(neutral_vecs.size());
    if (n0 < 2 || k <= 0) {
        return true;
    }

    std::vector<double> mean(dim, 0.0);
    for (const auto& v : neutral_vecs) {
        for (std::size_t d = 0; d < dim; ++d) {
            mean[d] += static_cast<double>(v[d]);
        }
    }
    const double inv_n0 = 1.0 / static_cast<double>(n0);
    for (std::size_t d = 0; d < dim; ++d) {
        mean[d] *= inv_n0;
    }

    std::vector<double> centered(static_cast<std::size_t>(n0) * dim, 0.0);
    for (int i = 0; i < n0; ++i) {
        for (std::size_t d = 0; d < dim; ++d) {
            const double val = static_cast<double>(neutral_vecs[i][d]) - mean[d];
            centered[static_cast<std::size_t>(i) * dim + d] = std::isfinite(val) ? val : 0.0;
        }
    }

    // Build N0 x N0 Gram matrix G = X * X^T.
    std::vector<double> gram(static_cast<std::size_t>(n0) * n0, 0.0);
    double total_var = 0.0;
    for (int i = 0; i < n0; ++i) {
        const double* xi = &centered[static_cast<std::size_t>(i) * dim];
        for (int j = i; j < n0; ++j) {
            const double* xj = &centered[static_cast<std::size_t>(j) * dim];
            double dot = 0.0;
            for (std::size_t d = 0; d < dim; ++d) {
                dot += xi[d] * xj[d];
            }
            gram[static_cast<std::size_t>(i) * n0 + j] = dot;
            gram[static_cast<std::size_t>(j) * n0 + i] = dot;
        }
        total_var += std::max(0.0, gram[static_cast<std::size_t>(i) * n0 + i]);
    }

    std::vector<double> evals, evecs;
    if (!jacobi_symmetric_eigen(gram, n0, evals, evecs)) {
        return false;
    }

    const int k_max = std::min({k, n0 - 1, static_cast<int>(dim)});
    double kept_var = 0.0;
    std::vector<std::vector<double>> basis_d;
    basis_d.reserve(static_cast<std::size_t>(k_max));

    for (int m = 0; m < k_max; ++m) {
        if (evals[m] <= 1e-12) break;
        const double* cm = &evecs[static_cast<std::size_t>(m) * n0];
        std::vector<double> u(dim, 0.0);
        for (int i = 0; i < n0; ++i) {
            const double weight = cm[i];
            const double* xi = &centered[static_cast<std::size_t>(i) * dim];
            for (std::size_t d = 0; d < dim; ++d) {
                u[d] += weight * xi[d];
            }
        }
        // Two-pass Modified Gram-Schmidt re-orthonormalization.
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& prev : basis_d) {
                double proj = 0.0;
                for (std::size_t d = 0; d < dim; ++d) proj += u[d] * prev[d];
                for (std::size_t d = 0; d < dim; ++d) u[d] -= proj * prev[d];
            }
        }
        double nsq = 0.0;
        for (double x : u) nsq += x * x;
        const double nrm = std::sqrt(nsq);
        if (nrm <= 1e-8 || !std::isfinite(nrm)) continue;
        const double inv = 1.0 / nrm;
        for (double& x : u) x *= inv;
        basis_d.push_back(std::move(u));
        kept_var += evals[m];
    }

    basis_out.reserve(basis_d.size());
    for (const auto& bd : basis_d) {
        std::vector<float> bf(dim);
        for (std::size_t d = 0; d < dim; ++d) bf[d] = static_cast<float>(bd[d]);
        basis_out.push_back(std::move(bf));
    }

    explained_var_ratio_out = (total_var > 1e-12)
        ? static_cast<float>(std::clamp(kept_var / total_var, 0.0, 1.0))
        : 0.0f;
    return true;
}

std::vector<float> project_out_basis(const std::vector<float>& v,
                                     const std::vector<std::vector<float>>& orthonormal_basis) {
    if (v.empty()) return {};
    std::vector<double> res(v.size());
    for (std::size_t d = 0; d < v.size(); ++d) {
        res[d] = std::isfinite(v[d]) ? static_cast<double>(v[d]) : 0.0;
    }
    for (const auto& u : orthonormal_basis) {
        if (u.size() != v.size()) continue;
        double dot = 0.0;
        for (std::size_t d = 0; d < v.size(); ++d) {
            dot += res[d] * static_cast<double>(u[d]);
        }
        for (std::size_t d = 0; d < v.size(); ++d) {
            res[d] -= dot * static_cast<double>(u[d]);
        }
    }
    std::vector<float> out(v.size());
    for (std::size_t d = 0; d < v.size(); ++d) {
        out[d] = static_cast<float>(res[d]);
    }
    return out;
}

std::vector<std::vector<float>> generate_ortho_random_controls(int n_controls,
                                                               int dim,
                                                               const std::vector<float>& avoid_dir,
                                                               std::uint64_t seed) {
    std::vector<std::vector<float>> out;
    if (n_controls <= 0 || dim <= 0) return out;

    std::vector<std::vector<double>> ortho;
    if (avoid_dir.size() == static_cast<std::size_t>(dim)) {
        double nsq = 0.0;
        std::vector<double> av(dim);
        for (int d = 0; d < dim; ++d) {
            av[d] = std::isfinite(avoid_dir[d]) ? static_cast<double>(avoid_dir[d]) : 0.0;
            nsq += av[d] * av[d];
        }
        const double nrm = std::sqrt(nsq);
        if (nrm > 1e-12) {
            const double inv = 1.0 / nrm;
            for (double& x : av) x *= inv;
            ortho.push_back(std::move(av));
        }
    }
    const std::size_t avoid_offset = ortho.size();

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> ndist(0.0, 1.0);

    for (int m = 0; m < n_controls; ++m) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::vector<double> c(dim);
            for (int d = 0; d < dim; ++d) c[d] = ndist(rng);
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& u : ortho) {
                    double dot = 0.0;
                    for (int d = 0; d < dim; ++d) dot += c[d] * u[d];
                    for (int d = 0; d < dim; ++d) c[d] -= dot * u[d];
                }
            }
            double nsq = 0.0;
            for (double x : c) nsq += x * x;
            const double nrm = std::sqrt(nsq);
            if (nrm > 1e-8) {
                const double inv = 1.0 / nrm;
                for (double& x : c) x *= inv;
                ortho.push_back(std::move(c));
                break;
            }
        }
    }

    for (std::size_t i = avoid_offset; i < ortho.size(); ++i) {
        std::vector<float> cf(dim);
        for (int d = 0; d < dim; ++d) cf[d] = static_cast<float>(ortho[i][d]);
        out.push_back(std::move(cf));
    }
    return out;
}

float compute_auroc(const std::vector<float>& pos_scores,
                    const std::vector<float>& neg_scores) {
    if (pos_scores.empty() || neg_scores.empty()) return 0.5f;

    struct Item {
        double score;
        bool is_pos;
    };
    std::vector<Item> items;
    items.reserve(pos_scores.size() + neg_scores.size());
    for (float s : pos_scores) items.push_back({std::isfinite(s) ? static_cast<double>(s) : 0.0, true});
    for (float s : neg_scores) items.push_back({std::isfinite(s) ? static_cast<double>(s) : 0.0, false});

    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return a.score < b.score;
    });

    double rank_sum_pos = 0.0;
    std::size_t i = 0;
    while (i < items.size()) {
        std::size_t j = i + 1;
        while (j < items.size() && items[j].score == items[i].score) {
            ++j;
        }
        const double avg_rank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
        for (std::size_t k = i; k < j; ++k) {
            if (items[k].is_pos) rank_sum_pos += avg_rank;
        }
        i = j;
    }

    const double n_pos = static_cast<double>(pos_scores.size());
    const double n_neg = static_cast<double>(neg_scores.size());
    const double u = rank_sum_pos - 0.5 * n_pos * (n_pos + 1.0);
    const double auroc = u / (n_pos * n_neg);
    return static_cast<float>(std::clamp(auroc, 0.0, 1.0));
}

float compute_cohens_d(const std::vector<float>& pos_scores,
                       const std::vector<float>& neg_scores) {
    if (pos_scores.empty() || neg_scores.empty()) return 0.0f;
    auto mean_and_ss = [](const std::vector<float>& xs) {
        double m = 0.0;
        for (float x : xs) m += static_cast<double>(x);
        m /= static_cast<double>(xs.size());
        double ss = 0.0;
        for (float x : xs) {
            const double d = static_cast<double>(x) - m;
            ss += d * d;
        }
        return std::make_pair(m, ss);
    };
    const auto [mp, ssp] = mean_and_ss(pos_scores);
    const auto [mn, ssn] = mean_and_ss(neg_scores);
    const double denom_df = static_cast<double>(pos_scores.size() + neg_scores.size()) - 2.0;
    if (denom_df <= 0.0) {
        return (mp > mn) ? 1.0f : ((mp < mn) ? -1.0f : 0.0f);
    }
    const double pooled_var = (ssp + ssn) / denom_df;
    const double sp = std::sqrt(std::max(0.0, pooled_var));
    if (sp <= 1e-12) {
        if (std::fabs(mp - mn) <= 1e-12) return 0.0f;
        return (mp > mn) ? 1e6f : -1e6f;
    }
    return static_cast<float>((mp - mn) / sp);
}

OlsResult compute_ols_slope(const std::vector<float>& xs,
                            const std::vector<float>& ys) {
    OlsResult res;
    const std::size_t n = std::min(xs.size(), ys.size());
    if (n < 2) return res;

    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mx += static_cast<double>(xs[i]);
        my += static_cast<double>(ys[i]);
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);

    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = static_cast<double>(xs[i]) - mx;
        const double dy = static_cast<double>(ys[i]) - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if (sxx <= 1e-12) return res;

    const double slope = sxy / sxx;
    const double intercept = my - slope * mx;
    double r2 = 0.0;
    if (syy > 1e-12) {
        r2 = (sxy * sxy) / (sxx * syy);
        r2 = std::clamp(r2, 0.0, 1.0);
    }
    res.slope = static_cast<float>(slope);
    res.intercept = static_cast<float>(intercept);
    res.r2 = static_cast<float>(r2);
    return res;
}

QuadraticFitResult compute_quadratic_fit(const std::vector<float>& xs,
                                         const std::vector<float>& ys) {
    QuadraticFitResult res;
    const std::size_t n = std::min(xs.size(), ys.size());
    if (n < 3) return res;

    std::vector<double> distinct_xs;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(xs[i]);
        bool seen = false;
        for (double dx : distinct_xs) {
            if (std::fabs(dx - x) <= 1e-5) {
                seen = true;
                break;
            }
        }
        if (!seen) distinct_xs.push_back(x);
    }
    if (distinct_xs.size() < 3) return res;

    double s[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double t[3] = {0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(xs[i]);
        const double y = static_cast<double>(ys[i]);
        const double x2 = x * x;
        s[0] += 1.0;
        s[1] += x;
        s[2] += x2;
        s[3] += x2 * x;
        s[4] += x2 * x2;
        t[0] += y;
        t[1] += x * y;
        t[2] += x2 * y;
    }

    double m[3][4] = {
        {s[0], s[1], s[2], t[0]},
        {s[1], s[2], s[3], t[1]},
        {s[2], s[3], s[4], t[2]},
    };

    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best_abs = std::fabs(m[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double cand = std::fabs(m[r][col]);
            if (cand > best_abs) {
                best_abs = cand;
                piv = r;
            }
        }
        if (best_abs <= 1e-12) return res;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(m[col][c], m[piv][c]);
        }
        const double diag = m[col][col];
        for (int c = col; c < 4; ++c) m[col][c] /= diag;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double factor = m[r][col];
            for (int c = col; c < 4; ++c) {
                m[r][c] -= factor * m[col][c];
            }
        }
    }

    const double c0 = m[0][3];
    const double c1 = m[1][3];
    const double c2 = m[2][3];
    if (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2)) return res;

    const double my = t[0] / static_cast<double>(n);
    double ss_tot = 0.0;
    double ss_res = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(xs[i]);
        const double y = static_cast<double>(ys[i]);
        const double yhat = c0 + c1 * x + c2 * x * x;
        const double dt = y - my;
        const double dr = y - yhat;
        ss_tot += dt * dt;
        ss_res += dr * dr;
    }

    double r2 = 0.0;
    if (ss_tot > 1e-12) {
        r2 = std::clamp(1.0 - (ss_res / ss_tot), 0.0, 1.0);
    }

    res.valid = true;
    res.c0 = static_cast<float>(c0);
    res.c1 = static_cast<float>(c1);
    res.c2 = static_cast<float>(c2);
    res.r2 = static_cast<float>(r2);
    return res;
}

DoseDecompositionResult compute_dose_decomposition(const std::vector<float>& doses,
                                                   const std::vector<float>& deltas) {
    DoseDecompositionResult res;
    const std::size_t n = std::min(doses.size(), deltas.size());
    if (n < 2) return res;

    struct SymPair {
        float d = 0.0f;
        float y_pos = 0.0f;
        float y_neg = 0.0f;
    };
    std::vector<SymPair> pairs;

    for (std::size_t i = 0; i < n; ++i) {
        if (doses[i] <= 1e-6f) continue;
        bool already = false;
        for (const auto& sp : pairs) {
            if (std::fabs(sp.d - doses[i]) <= 1e-5f) {
                already = true;
                break;
            }
        }
        if (already) continue;

        for (std::size_t j = 0; j < n; ++j) {
            if (std::fabs(doses[j] + doses[i]) <= 1e-5f) {
                pairs.push_back(SymPair{doses[i], deltas[i], deltas[j]});
                break;
            }
        }
    }

    if (pairs.empty()) return res;
    std::sort(pairs.begin(), pairs.end(), [](const SymPair& a, const SymPair& b) {
        return a.d < b.d;
    });

    const SymPair& pmax = pairs.back();
    res.has_max = true;
    res.max_dose = pmax.d;
    res.asymmetry_max_dose = 0.5f * (pmax.y_pos - pmax.y_neg);
    res.symmetric_disruption_max_dose = 0.5f * (pmax.y_pos + pmax.y_neg);

    if (pairs.size() >= 2) {
        const SymPair& pmid = pairs.front();
        res.has_mid = true;
        res.mid_dose = pmid.d;
        res.asymmetry_mid_dose = 0.5f * (pmid.y_pos - pmid.y_neg);
        res.symmetric_disruption_mid_dose = 0.5f * (pmid.y_pos + pmid.y_neg);
    }
    return res;
}

RandomControlStats compute_random_control_stats(float target_slope,
                                                const std::vector<float>& rand_slopes,
                                                bool has_asym_max,
                                                float target_asym_max,
                                                const std::vector<float>& rand_asym_max) {
    RandomControlStats stats;
    const int n = static_cast<int>(rand_slopes.size());
    stats.n_controls = n;
    if (n <= 0) return stats;

    int count_ge_signed = 0;
    int count_ge_abs = 0;
    const float target_abs = std::fabs(target_slope);
    for (float rs : rand_slopes) {
        if (rs >= target_slope) ++count_ge_signed;
        if (std::fabs(rs) >= target_abs) ++count_ge_abs;
    }

    stats.p_val_signed_greater = (static_cast<double>(count_ge_signed) + 1.0) / (static_cast<double>(n) + 1.0);
    stats.p_val_two_sided = (static_cast<double>(count_ge_abs) + 1.0) / (static_cast<double>(n) + 1.0);
    stats.exceeds_all_random_signed = (count_ge_signed == 0);
    stats.exceeds_all_random_abs = (count_ge_abs == 0);

    if (has_asym_max && static_cast<int>(rand_asym_max.size()) == n) {
        int count_asym_ge = 0;
        for (float ra : rand_asym_max) {
            if (ra >= target_asym_max) ++count_asym_ge;
        }
        stats.has_asym_p_val = true;
        stats.p_val_asym_signed_greater = (static_cast<double>(count_asym_ge) + 1.0) / (static_cast<double>(n) + 1.0);
    }
    return stats;
}

CoherenceMetrics compute_coherence_metrics(const std::string& text) {
    CoherenceMetrics m;
    std::vector<std::string> words;
    std::istringstream iss(text);
    std::string raw;
    while (iss >> raw) {
        std::string cleaned;
        cleaned.reserve(raw.size());
        for (char ch : raw) {
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (std::isalnum(uch) || ch == '\'') {
                cleaned.push_back(static_cast<char>(std::tolower(uch)));
            }
        }
        if (!cleaned.empty()) {
            words.push_back(std::move(cleaned));
        } else {
            words.push_back(raw);
        }
    }

    m.word_count = static_cast<int>(words.size());
    if (m.word_count == 0) {
        return m;
    }

    std::set<std::string> uniq_words(words.begin(), words.end());
    m.type_token_ratio = static_cast<float>(uniq_words.size()) / static_cast<float>(m.word_count);

    int max_repeat = 1;
    int cur_repeat = 1;
    for (std::size_t i = 1; i < words.size(); ++i) {
        if (words[i] == words[i - 1]) {
            ++cur_repeat;
            max_repeat = std::max(max_repeat, cur_repeat);
        } else {
            cur_repeat = 1;
        }
    }

    if (m.word_count >= 3) {
        const std::size_t n_tri = words.size() - 2;
        std::set<std::string> uniq_tri;
        for (std::size_t i = 0; i < n_tri; ++i) {
            uniq_tri.insert(words[i] + "\x1f" + words[i + 1] + "\x1f" + words[i + 2]);
        }
        m.unique_trigram_ratio = static_cast<float>(uniq_tri.size()) / static_cast<float>(n_tri);
    } else {
        m.unique_trigram_ratio = 1.0f;
    }

    m.passed = (m.word_count >= 5) &&
               (m.unique_trigram_ratio >= 0.75f) &&
               (m.type_token_ratio >= 0.40f) &&
               (max_repeat <= 3);
    return m;
}

float compute_welch_t(const std::vector<float>& a,
                      const std::vector<float>& b) {
    if (a.size() < 2 || b.size() < 2) return 0.0f;
    auto stats = [](const std::vector<float>& xs) {
        double m = 0.0;
        for (float x : xs) m += static_cast<double>(x);
        m /= static_cast<double>(xs.size());
        double ss = 0.0;
        for (float x : xs) {
            const double d = static_cast<double>(x) - m;
            ss += d * d;
        }
        const double var = ss / static_cast<double>(xs.size() - 1);
        return std::make_pair(m, var);
    };
    const auto [ma, va] = stats(a);
    const auto [mb, vb] = stats(b);
    const double se = std::sqrt(va / static_cast<double>(a.size()) + vb / static_cast<double>(b.size()));
    if (se <= 1e-12) {
        if (std::fabs(ma - mb) <= 1e-12) return 0.0f;
        return (ma > mb) ? 1e6f : -1e6f;
    }
    return static_cast<float>((ma - mb) / se);
}

// ===========================================================================
// 3.2 Zero-Copy LmHeadProjector
// ===========================================================================

LmHeadProjector::~LmHeadProjector() {
    reset();
}

void LmHeadProjector::reset() {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (buf_) {
        ggml_backend_buffer_free(buf_);
        buf_ = nullptr;
    }
    if (gctx_) {
        ggml_free(gctx_);
        gctx_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
#endif
    model_ = nullptr;
    x_ = nullptr;
    logits_ = nullptr;
    gf_ = nullptr;
    output_norm_w_.clear();
    output_norm_b_.clear();
    output_b_.clear();
    n_embd_ = 0;
    n_vocab_ = 0;
}

bool LmHeadProjector::is_ready() const {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    return model_ != nullptr && backend_ != nullptr && gf_ != nullptr && x_ != nullptr && logits_ != nullptr;
#else
    return false;
#endif
}

bool LmHeadProjector::init(const llama_model* model, std::uint32_t n_threads, std::string* err) {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (is_ready() && model_ == model) {
        return true;
    }
    reset();
    if (!model || !model->output) {
        if (err) *err = "model or model->output is null";
        return false;
    }

    const std::int32_t ne = llama_model_n_embd(model);
    const std::int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (ne <= 0 || nv <= 0 || model->output->ne[0] != ne) {
        if (err) *err = "incompatible model->output shape for LmHeadProjector";
        return false;
    }

    model_ = model;
    n_embd_ = static_cast<std::uint32_t>(ne);
    n_vocab_ = static_cast<std::uint32_t>(nv);
    rms_eps_ = model->hparams.f_norm_rms_eps > 0.0f ? model->hparams.f_norm_rms_eps : 1e-6f;

    auto read_1d_f32 = [](const ggml_tensor* t, std::vector<float>& dst) {
        if (!t || !t->buffer) return;
        const std::size_t n = static_cast<std::size_t>(t->ne[0]);
        if (n == 0) return;
        dst.resize(n);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, dst.data(), 0, n * sizeof(float));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(n);
            ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(tmp.data(), dst.data(), static_cast<int64_t>(n));
        } else {
            dst.clear();
        }
    };

    read_1d_f32(model->output_norm, output_norm_w_);
    read_1d_f32(model->output_norm_b, output_norm_b_);
    read_1d_f32(model->output_b, output_b_);

    ggml_backend_buffer* wbuf = model->output->buffer;
    ggml_backend_buffer_type_t buft = wbuf ? ggml_backend_buffer_get_type(wbuf) : nullptr;
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;

    if (dev) {
        backend_ = ggml_backend_dev_init(dev, nullptr);
    }
    if (!backend_ || (buft && !ggml_backend_supports_buft(backend_, buft))) {
        if (backend_) {
            ggml_backend_free(backend_);
            backend_ = nullptr;
        }
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev) {
            backend_ = ggml_backend_dev_init(cpu_dev, nullptr);
        }
        if (!backend_) {
            backend_ = ggml_backend_cpu_init();
        }
    }
    if (!backend_) {
        if (err) *err = "failed to initialize backend for LmHeadProjector";
        reset();
        return false;
    }

    ggml_backend_dev_t active_dev = ggml_backend_get_device(backend_);
    if (active_dev && ggml_backend_dev_type(active_dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto set_threads_fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(active_dev),
                                              "ggml_backend_set_n_threads"));
        if (set_threads_fn) {
            set_threads_fn(backend_, static_cast<int>(std::max<std::uint32_t>(1u, n_threads)));
        }
    }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    gctx_ = ggml_init(ip);
    if (!gctx_) {
        if (err) *err = "ggml_init failed for LmHeadProjector";
        reset();
        return false;
    }

    x_ = ggml_new_tensor_2d(gctx_, GGML_TYPE_F32, static_cast<int64_t>(n_embd_), 1);
    logits_ = ggml_mul_mat(gctx_, const_cast<ggml_tensor*>(model->output), x_);

    buf_ = ggml_backend_alloc_ctx_tensors(gctx_, backend_);
    if (!buf_) {
        if (err) *err = "ggml_backend_alloc_ctx_tensors failed for LmHeadProjector";
        reset();
        return false;
    }

    gf_ = ggml_new_graph(gctx_);
    if (!gf_) {
        if (err) *err = "ggml_new_graph failed for LmHeadProjector";
        reset();
        return false;
    }
    ggml_build_forward_expand(gf_, logits_);
    return true;
#else
    (void)model; (void)n_threads;
    if (err) *err = "LmHeadProjector requires llama.cpp build";
    return false;
#endif
}

bool LmHeadProjector::project_to_logits(const std::vector<float>& h,
                                        bool apply_rms_norm,
                                        std::vector<float>& logits_out,
                                        std::string* err) {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!is_ready()) {
        if (err) *err = "LmHeadProjector not initialized";
        return false;
    }
    if (h.size() != n_embd_) {
        if (err) *err = "activation dimension mismatch in LmHeadProjector";
        return false;
    }

    std::vector<float> tmp(n_embd_, 0.0f);
    for (std::size_t i = 0; i < n_embd_; ++i) {
        tmp[i] = std::isfinite(h[i]) ? h[i] : 0.0f;
    }

    if (apply_rms_norm) {
        double sq = 0.0;
        for (float v : tmp) sq += static_cast<double>(v) * static_cast<double>(v);
        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(n_embd_) + static_cast<double>(rms_eps_));
        for (std::size_t i = 0; i < n_embd_; ++i) {
            double val = static_cast<double>(tmp[i]) * inv_rms;
            if (i < output_norm_w_.size()) val *= static_cast<double>(output_norm_w_[i]);
            if (i < output_norm_b_.size()) val += static_cast<double>(output_norm_b_[i]);
            tmp[i] = std::isfinite(val) ? static_cast<float>(val) : 0.0f;
        }
    }

    try {
        ggml_backend_tensor_set(x_, tmp.data(), 0, n_embd_ * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(backend_, gf_);
        ggml_backend_synchronize(backend_);
        if (st != GGML_STATUS_SUCCESS) {
            if (err) *err = "ggml_backend_graph_compute failed in LmHeadProjector";
            return false;
        }
        const std::size_t n_out = static_cast<std::size_t>(logits_->ne[0]);
        logits_out.resize(n_out);
        ggml_backend_tensor_get(logits_, logits_out.data(), 0, n_out * sizeof(float));
    } catch (const std::exception& ex) {
        if (err) *err = std::string("LmHeadProjector compute exception: ") + ex.what();
        return false;
    } catch (...) {
        if (err) *err = "LmHeadProjector compute unknown exception";
        return false;
    }

    if (logits_out.size() > n_vocab_) {
        logits_out.resize(n_vocab_);
    }
    for (std::size_t i = 0; i < logits_out.size(); ++i) {
        float v = logits_out[i];
        if (i < output_b_.size()) v += output_b_[i];
        logits_out[i] = std::isfinite(v) ? v : -1e9f;
    }
    return true;
#else
    (void)h; (void)apply_rms_norm; (void)logits_out;
    if (err) *err = "LmHeadProjector requires llama.cpp build";
    return false;
#endif
}

void LmHeadProjector::top_k_tokens(const std::vector<float>& logits,
                                   const llama_vocab* vocab,
                                   int k,
                                   bool include_bottom_k,
                                   std::vector<TokenLogitEntry>& promoted_out,
                                   std::vector<TokenLogitEntry>& suppressed_out) {
    promoted_out.clear();
    suppressed_out.clear();
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (logits.empty() || !vocab || k <= 0) return;

    const std::size_t n = logits.size();
    const std::size_t kk = std::min<std::size_t>(static_cast<std::size_t>(k), n);

    float max_l = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (std::isfinite(v) && v > max_l) max_l = v;
    }
    if (!std::isfinite(max_l)) max_l = 0.0f;

    double sum_exp = 0.0;
    for (float v : logits) {
        if (std::isfinite(v)) sum_exp += std::exp(static_cast<double>(v - max_l));
    }
    sum_exp = std::max(sum_exp, 1e-12);

    auto make_entry = [&](std::size_t idx) {
        TokenLogitEntry e;
        e.token_id = static_cast<std::int32_t>(idx);
        e.logit = logits[idx];
        e.prob = static_cast<float>(std::exp(static_cast<double>(e.logit - max_l)) / sum_exp);
        char buf[128] = {};
        const int32_t len = llama_token_to_piece(vocab, e.token_id, buf, sizeof(buf), 0, true);
        if (len > 0) e.token = sanitize_utf8_bytes(buf, static_cast<std::size_t>(len));
        return e;
    };

    std::vector<std::size_t> idxs(n);
    std::iota(idxs.begin(), idxs.end(), 0);
    std::partial_sort(idxs.begin(), idxs.begin() + kk, idxs.end(), [&](std::size_t a, std::size_t b) {
        return logits[a] > logits[b];
    });
    promoted_out.reserve(kk);
    for (std::size_t i = 0; i < kk; ++i) {
        promoted_out.push_back(make_entry(idxs[i]));
    }

    if (include_bottom_k) {
        std::partial_sort(idxs.begin(), idxs.begin() + kk, idxs.end(), [&](std::size_t a, std::size_t b) {
            return logits[a] < logits[b];
        });
        suppressed_out.reserve(kk);
        for (std::size_t i = 0; i < kk; ++i) {
            suppressed_out.push_back(make_entry(idxs[i]));
        }
    }
#else
    (void)logits; (void)vocab; (void)k; (void)include_bottom_k;
#endif
}

// ===========================================================================
// Internal llama.cpp helpers for InterpLab
// ===========================================================================
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
namespace {

struct DispatchGuard {
    InterpEvalDispatch* d = nullptr;
    explicit DispatchGuard(InterpEvalDispatch* disp, InterpEvalFn fn, void* ud) : d(disp) {
        if (d) {
            d->fn = fn;
            d->user_data = ud;
        }
    }
    ~DispatchGuard() {
        if (d) {
            d->fn = nullptr;
            d->user_data = nullptr;
        }
    }
    DispatchGuard(const DispatchGuard&) = delete;
    DispatchGuard& operator=(const DispatchGuard&) = delete;
};

struct BatchGuard {
    llama_batch batch{};
    explicit BatchGuard(std::int32_t n_tokens, std::int32_t n_seq_max = 1) {
        batch = llama_batch_init(n_tokens, 0, n_seq_max);
    }
    ~BatchGuard() {
        llama_batch_free(batch);
    }
    BatchGuard(const BatchGuard&) = delete;
    BatchGuard& operator=(const BatchGuard&) = delete;
};

std::vector<llama_token> tokenize_text(const llama_vocab* vocab,
                                       const std::string& text,
                                       bool add_bos,
                                       bool parse_special = true) {
    if (!vocab) return {};
    std::vector<llama_token> toks(text.size() + 16);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               toks.data(), static_cast<int32_t>(toks.size()),
                               add_bos, parse_special);
    if (n < 0) {
        toks.resize(static_cast<std::size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()),
                           add_bos, parse_special);
    }
    if (n <= 0) return {};
    toks.resize(static_cast<std::size_t>(n));
    return toks;
}

std::string token_piece_str(const llama_vocab* vocab, llama_token tok) {
    char buf[128] = {};
    const int32_t len = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    return len > 0 ? sanitize_utf8_bytes(buf, static_cast<std::size_t>(len)) : std::string();
}

bool decode_tokens_seq(llama_context* ctx,
                       const std::vector<llama_token>& tokens,
                       llama_seq_id seq_id,
                       llama_pos pos_start,
                       bool all_logits,
                       std::int32_t chunk_limit = 256) {
    if (!ctx || tokens.empty()) return false;
    const std::size_t max_chunk = static_cast<std::size_t>(std::max<std::int32_t>(1, chunk_limit));
    std::size_t done = 0;
    while (done < tokens.size()) {
        const std::size_t chunk = std::min(max_chunk, tokens.size() - done);
        BatchGuard bg(static_cast<std::int32_t>(chunk), 1);
        bg.batch.n_tokens = static_cast<std::int32_t>(chunk);
        for (std::size_t i = 0; i < chunk; ++i) {
            bg.batch.token[i] = tokens[done + i];
            bg.batch.pos[i] = pos_start + static_cast<llama_pos>(done + i);
            bg.batch.n_seq_id[i] = 1;
            bg.batch.seq_id[i][0] = seq_id;
            const bool is_very_last = (done + i + 1 == tokens.size());
            bg.batch.logits[i] = (all_logits || is_very_last) ? 1 : 0;
        }
        try {
            if (llama_decode(ctx, bg.batch) != 0) return false;
        } catch (...) {
            return false;
        }
        done += chunk;
    }
    return true;
}

bool parse_layer_idx(const char* suffix, std::int32_t& out_il) {
    if (!suffix || !std::isdigit(static_cast<unsigned char>(*suffix))) return false;
    char* endp = nullptr;
    const long v = std::strtol(suffix, &endp, 10);
    if (endp == suffix || *endp != '\0' || v < 0) return false;
    out_il = static_cast<std::int32_t>(v);
    return true;
}

void read_tensor_f32_contiguous(const ggml_tensor* t, std::vector<float>& out) {
    const std::size_t ne0 = static_cast<std::size_t>(t->ne[0]);
    const std::size_t ne1 = static_cast<std::size_t>(t->ne[1]);
    const std::size_t ne2 = static_cast<std::size_t>(t->ne[2]);
    const std::size_t total = ne0 * ne1 * ne2;
    out.resize(total);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, out.data(), 0, total * sizeof(float));
    } else {
        const std::size_t slice_elems = ne0 * ne1;
        const std::size_t slice_bytes = slice_elems * sizeof(float);
        for (std::size_t k = 0; k < ne2; ++k) {
            ggml_backend_tensor_get(t, out.data() + k * slice_elems, k * t->nb[2], slice_bytes);
        }
    }
}

void write_tensor_f32_contiguous(ggml_tensor* t, const std::vector<float>& src) {
    const std::size_t ne0 = static_cast<std::size_t>(t->ne[0]);
    const std::size_t ne1 = static_cast<std::size_t>(t->ne[1]);
    const std::size_t ne2 = static_cast<std::size_t>(t->ne[2]);
    const std::size_t total = ne0 * ne1 * ne2;
    if (src.size() != total) return;
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_set(t, src.data(), 0, total * sizeof(float));
    } else {
        const std::size_t slice_elems = ne0 * ne1;
        const std::size_t slice_bytes = slice_elems * sizeof(float);
        for (std::size_t k = 0; k < ne2; ++k) {
            ggml_backend_tensor_set(t, src.data() + k * slice_elems, k * t->nb[2], slice_bytes);
        }
    }
}

double log_softmax_for_token(const float* logits, std::size_t n_vocab, llama_token target) {
    if (!logits || n_vocab == 0 || target < 0 || static_cast<std::size_t>(target) >= n_vocab) {
        return -100.0;
    }
    float max_l = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < n_vocab; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > max_l) max_l = logits[i];
    }
    if (!std::isfinite(max_l)) return -100.0;
    double sum_exp = 0.0;
    for (std::size_t i = 0; i < n_vocab; ++i) {
        if (std::isfinite(logits[i])) sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
    }
    const double lse = static_cast<double>(max_l) + std::log(std::max(1e-12, sum_exp));
    const double tl = std::isfinite(logits[target]) ? static_cast<double>(logits[target]) : -100.0;
    return tl - lse;
}

// Generic cb_eval steering/ablation applicator on l_out-<il>
struct SteeringHookPlan {
    bool active = false;
    bool ablate_mode = false;
    std::int32_t n_embd = 0;
    std::int32_t layer_start = 0;
    std::int32_t layer_end = -1;
    // Keyed by layer il: delta vector already scaled for addition, or unit vector for ablation.
    std::map<std::int32_t, std::vector<float>> layer_vecs;
};

SteeringHookPlan build_hook_plan(const SteeringVectorData& vec,
                                 std::int32_t n_embd,
                                 std::int32_t n_layers,
                                 std::int32_t layer_start,
                                 std::int32_t layer_end,
                                 float dose,
                                 bool use_rms_scaling,
                                 float rho,
                                 bool ablate_mode) {
    SteeringHookPlan plan;
    plan.n_embd = n_embd;
    plan.ablate_mode = ablate_mode;
    plan.layer_start = std::max<std::int32_t>(0, layer_start);
    plan.layer_end = (layer_end >= 0) ? std::min<std::int32_t>(n_layers - 1, layer_end) : (n_layers - 1);
    if (plan.layer_start > plan.layer_end) return plan;
    if (!ablate_mode && (!std::isfinite(dose) || std::fabs(dose) < 1e-8f)) return plan;

    for (std::int32_t il = plan.layer_start; il <= plan.layer_end; ++il) {
        auto it = vec.directions.find(il);
        if (it == vec.directions.end() || static_cast<std::int32_t>(it->second.size()) != n_embd) continue;
        std::vector<float> u = unit_copy(it->second);
        if (norm2_f32_d(u.data(), u.size()) <= 1e-8) continue;

        if (ablate_mode) {
            plan.layer_vecs[il] = std::move(u);
            plan.active = true;
        } else {
            float scale = dose;
            if (use_rms_scaling) {
                auto rit = vec.neutral_rms.find(il);
                if (rit != vec.neutral_rms.end() && std::isfinite(rit->second) && rit->second > 0.0f) {
                    scale = dose * rho * rit->second;
                } else {
                    scale = dose * rho;
                }
            } else {
                const float orig_norm = static_cast<float>(norm2_f32_d(it->second.data(), it->second.size()));
                scale = dose * orig_norm;
            }
            if (!std::isfinite(scale)) continue;
            for (float& x : u) x *= scale;
            plan.layer_vecs[il] = std::move(u);
            plan.active = true;
        }
    }
    return plan;
}

void apply_hook_to_tensor(ggml_tensor* t, const SteeringHookPlan& plan, std::int32_t il) {
    if (!plan.active || !t || t->type != GGML_TYPE_F32 || t->ne[0] != plan.n_embd || t->ne[1] < 1) return;
    auto it = plan.layer_vecs.find(il);
    if (it == plan.layer_vecs.end()) return;
    const std::vector<float>& v = it->second;
    const std::size_t n_embd = static_cast<std::size_t>(plan.n_embd);
    const std::size_t n_tok = static_cast<std::size_t>(t->ne[1]);
    std::vector<float> buf(n_embd * n_tok);
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
    for (std::size_t tok = 0; tok < n_tok; ++tok) {
        float* row = buf.data() + tok * n_embd;
        if (plan.ablate_mode) {
            const double proj = dot_f32_d(row, v.data(), n_embd);
            for (std::size_t d = 0; d < n_embd; ++d) {
                row[d] = static_cast<float>(static_cast<double>(row[d]) - proj * static_cast<double>(v[d]));
            }
        } else {
            for (std::size_t d = 0; d < n_embd; ++d) {
                row[d] += v[d];
            }
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
}

} // namespace
#endif // NOTEDREAM_ENABLE_LLAMA_CPP

// ===========================================================================
// 3.3 extract_contrastive_valence
// ===========================================================================

std::string InterpLab::extract_contrastive_valence(llama_context* ctx,
                                                   InterpEvalDispatch* dispatch,
                                                   const llama_model* model,
                                                   SteeringEngine& steering_engine,
                                                   const std::string& req_json) {
    const auto t0 = std::chrono::steady_clock::now();
    const json req = json::parse(req_json, nullptr, false);
    if (req.is_discarded() || !req.is_object()) {
        return make_error_json("invalid JSON request");
    }

#ifndef NOTEDREAM_ENABLE_LLAMA_CPP
    (void)ctx; (void)dispatch; (void)model; (void)steering_engine;
    return make_error_json("llama.cpp backend not enabled in host build");
#else
    if (!ctx || !model || !dispatch) {
        return make_error_json("no primary model or interpretability context loaded");
    }

    const std::int32_t n_embd = llama_model_n_embd(model);
    const std::int32_t n_layers = llama_model_n_layer(model);
    const std::int32_t n_ctx = static_cast<std::int32_t>(llama_n_ctx(ctx));
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (n_embd <= 0 || n_layers <= 0 || !vocab) {
        return make_error_json("invalid model dimensions");
    }

    const std::string name = req.value("name", std::string("valence"));
    const std::string output_path = req.value("output_path", std::string());
    const std::string raw_output_path = req.value("raw_output_path", std::string());
    const std::string pos_vs_neu_path = req.value("pos_vs_neu_output_path", std::string());
    const std::string neg_vs_neu_path = req.value("neg_vs_neu_output_path", std::string());
    const std::string raw_act_dir = req.value("raw_activations_dir", std::string());
    const std::string pooling = req.value("pooling", std::string("mean"));
    const int neutral_pca_k = req.value("neutral_pca_k", 10);
    std::int32_t layer_start = std::max<std::int32_t>(0, req.value("layer_start", 0));
    std::int32_t layer_end = req.value("layer_end", -1);
    if (layer_end < 0 || layer_end >= n_layers) layer_end = n_layers - 1;
    if (layer_start > layer_end) {
        return make_error_json("invalid layer_start / layer_end range");
    }
    const int cv_folds_req = std::max(2, req.value("cv_folds", 5));
    const bool normalize_output = req.value("normalize_output", true);
    const bool auto_load = req.value("auto_load", true);
    const std::uint64_t seed = req.value("seed", static_cast<std::uint64_t>(42));
    const float default_rho = req.value("rho", 0.30f);

    struct PassageItem {
        std::string text;
        std::string facet;
    };
    auto parse_passages = [&](const char* key) -> std::vector<PassageItem> {
        std::vector<PassageItem> out;
        if (!req.contains(key) || !req[key].is_array()) return out;
        for (const auto& item : req[key]) {
            if (item.is_string()) {
                out.push_back({item.get<std::string>(), ""});
            } else if (item.is_object()) {
                PassageItem p;
                p.text = item.value("text", std::string());
                p.facet = item.value("facet", std::string());
                if (!p.text.empty()) out.push_back(std::move(p));
            }
        }
        return out;
    };

    const auto pos_items = parse_passages("positive_passages");
    const auto neg_items = parse_passages("negative_passages");
    const auto neu_items = parse_passages("neutral_passages");
    if (pos_items.empty() || neg_items.empty()) {
        return make_error_json("positive_passages and negative_passages must be non-empty");
    }

    const std::int32_t n_sel_layers = layer_end - layer_start + 1;

    struct ExtractCapture {
        std::int32_t n_embd = 0;
        std::int32_t layer_start = 0;
        std::int32_t layer_end = 0;
        bool mean_pool = true;
        bool capture_rms = false;
        std::vector<std::vector<double>> layer_sum;
        std::vector<std::size_t> layer_tok_count;
        std::vector<double> rms_sq_sum;
        std::vector<std::size_t> rms_tok_count;
    };

    auto extract_cb = [](ggml_tensor* t, bool ask, void* ud) -> bool {
        auto* cap = static_cast<ExtractCapture*>(ud);
        if (!t || !cap) return !ask;
        const char* tname = ggml_get_name(t);
        if (!tname || std::strncmp(tname, "l_out-", 6) != 0) return !ask;
        std::int32_t il = -1;
        if (!parse_layer_idx(tname + 6, il) || il < cap->layer_start || il > cap->layer_end) {
            return !ask;
        }
        if (ask) return true;

        if (t->type != GGML_TYPE_F32 || t->ne[0] != cap->n_embd || t->ne[1] < 1) return true;
        const std::size_t n_embd_sz = static_cast<std::size_t>(cap->n_embd);
        const std::size_t n_tok = static_cast<std::size_t>(t->ne[1]);
        const std::size_t li = static_cast<std::size_t>(il - cap->layer_start);
        std::vector<float> buf(n_embd_sz * n_tok);
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));

        if (cap->mean_pool) {
            auto& dst = cap->layer_sum[li];
            for (std::size_t tok = 0; tok < n_tok; ++tok) {
                const float* row = buf.data() + tok * n_embd_sz;
                for (std::size_t d = 0; d < n_embd_sz; ++d) {
                    const float x = std::isfinite(row[d]) ? row[d] : 0.0f;
                    dst[d] += static_cast<double>(x);
                }
            }
            cap->layer_tok_count[li] += n_tok;
        } else {
            const float* row = buf.data() + (n_tok - 1) * n_embd_sz;
            auto& dst = cap->layer_sum[li];
            for (std::size_t d = 0; d < n_embd_sz; ++d) {
                dst[d] = std::isfinite(row[d]) ? static_cast<double>(row[d]) : 0.0;
            }
            cap->layer_tok_count[li] = 1;
        }

        if (cap->capture_rms) {
            double sq = 0.0;
            for (float v : buf) {
                const double dv = std::isfinite(v) ? static_cast<double>(v) : 0.0;
                sq += dv * dv;
            }
            cap->rms_sq_sum[li] += sq;
            cap->rms_tok_count[li] += n_tok;
        }
        return true;
    };

    ExtractCapture cap;
    cap.n_embd = n_embd;
    cap.layer_start = layer_start;
    cap.layer_end = layer_end;
    cap.mean_pool = (pooling != "last");
    cap.layer_sum.assign(static_cast<std::size_t>(n_sel_layers), std::vector<double>(n_embd, 0.0));
    cap.layer_tok_count.assign(static_cast<std::size_t>(n_sel_layers), 0);
    cap.rms_sq_sum.assign(static_cast<std::size_t>(n_sel_layers), 0.0);
    cap.rms_tok_count.assign(static_cast<std::size_t>(n_sel_layers), 0);

    SteeringEngine::clear_from_context(ctx);
    DispatchGuard dg(dispatch, extract_cb, &cap);

    auto encode_passage = [&](const std::string& text, bool is_neutral,
                              std::vector<std::vector<float>>& out_layers) -> bool {
        std::vector<llama_token> toks = tokenize_text(vocab, text, true, true);
        if (toks.empty()) return false;
        if (static_cast<std::int32_t>(toks.size()) > n_ctx - 4) {
            toks.resize(static_cast<std::size_t>(std::max(1, n_ctx - 4)));
        }
        for (auto& v : cap.layer_sum) std::fill(v.begin(), v.end(), 0.0);
        std::fill(cap.layer_tok_count.begin(), cap.layer_tok_count.end(), 0);
        cap.capture_rms = is_neutral;

        llama_memory_clear(llama_get_memory(ctx), false);
        // Chunk at <= 64 tokens with all logits=1 when mean pooling or capturing neutral RMS,
        // ensuring inp_out_ids preserves all tokens even on il == n_layers - 1 without OOM.
        const bool need_all_tokens = cap.mean_pool || is_neutral;
        const std::int32_t chunk_sz = need_all_tokens ? 64 : 256;
        if (!decode_tokens_seq(ctx, toks, 0, 0, need_all_tokens, chunk_sz)) {
            return false;
        }

        out_layers.resize(static_cast<std::size_t>(n_sel_layers));
        for (std::int32_t li = 0; li < n_sel_layers; ++li) {
            const std::size_t cnt = cap.layer_tok_count[li];
            if (cnt == 0) return false;
            const double inv = 1.0 / static_cast<double>(cnt);
            out_layers[li].resize(static_cast<std::size_t>(n_embd));
            for (std::int32_t d = 0; d < n_embd; ++d) {
                out_layers[li][d] = static_cast<float>(cap.layer_sum[li][d] * inv);
            }
        }
        return true;
    };

    // [layer_rel][passage_idx][n_embd]
    std::vector<std::vector<std::vector<float>>> pos_acts(n_sel_layers);
    std::vector<std::vector<std::vector<float>>> neg_acts(n_sel_layers);
    std::vector<std::vector<std::vector<float>>> neu_acts(n_sel_layers);
    std::vector<std::string> pos_facets, neg_facets;

    for (const auto& p : pos_items) {
        std::vector<std::vector<float>> acts;
        if (!encode_passage(p.text, false, acts)) continue;
        for (std::int32_t li = 0; li < n_sel_layers; ++li) {
            pos_acts[li].push_back(std::move(acts[li]));
        }
        pos_facets.push_back(p.facet);
    }
    for (const auto& p : neg_items) {
        std::vector<std::vector<float>> acts;
        if (!encode_passage(p.text, false, acts)) continue;
        for (std::int32_t li = 0; li < n_sel_layers; ++li) {
            neg_acts[li].push_back(std::move(acts[li]));
        }
        neg_facets.push_back(p.facet);
    }
    for (const auto& p : neu_items) {
        std::vector<std::vector<float>> acts;
        if (!encode_passage(p.text, true, acts)) continue;
        for (std::int32_t li = 0; li < n_sel_layers; ++li) {
            neu_acts[li].push_back(std::move(acts[li]));
        }
    }

    const int n_pos = static_cast<int>(pos_acts[0].size());
    const int n_neg = static_cast<int>(neg_acts[0].size());
    const int n_neu = static_cast<int>(neu_acts[0].size());
    if (n_pos == 0 || n_neg == 0) {
        return make_error_json("failed to encode positive or negative passages");
    }

    auto mean_vec_of = [&](const std::vector<std::vector<float>>& vecs, const std::vector<int>& indices) {
        std::vector<double> acc(n_embd, 0.0);
        for (int idx : indices) {
            for (std::int32_t d = 0; d < n_embd; ++d) {
                acc[d] += static_cast<double>(vecs[idx][d]);
            }
        }
        std::vector<float> out(n_embd, 0.0f);
        if (!indices.empty()) {
            const double inv = 1.0 / static_cast<double>(indices.size());
            for (std::int32_t d = 0; d < n_embd; ++d) out[d] = static_cast<float>(acc[d] * inv);
        }
        return out;
    };

    auto build_folds = [&](int n, int k_folds, std::uint64_t fseed) {
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::mt19937_64 rng(fseed);
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<int> fold_of(n, 0);
        for (int i = 0; i < n; ++i) fold_of[idx[i]] = i % k_folds;
        return fold_of;
    };

    const int k_folds = std::min({cv_folds_req, n_pos, n_neg});
    const std::vector<int> pos_fold = (k_folds >= 2) ? build_folds(n_pos, k_folds, seed) : std::vector<int>{};
    const std::vector<int> neg_fold = (k_folds >= 2) ? build_folds(n_neg, k_folds, seed + 1) : std::vector<int>{};
    const bool split_neu_cv = (k_folds >= 2 && n_neu >= k_folds);
    const std::vector<int> neu_fold = split_neu_cv ? build_folds(n_neu, k_folds, seed + 2) : std::vector<int>{};

    SteeringVectorData vec_clean;
    vec_clean.name = name;
    vec_clean.path = output_path;
    vec_clean.model_hint = model->arch_name();
    vec_clean.n_embd = static_cast<std::uint32_t>(n_embd);
    vec_clean.n_layers = static_cast<std::uint32_t>(n_layers);
    vec_clean.alpha = 1.0f;
    vec_clean.layer_start = layer_start;
    vec_clean.layer_end = layer_end;
    vec_clean.normalize = normalize_output;
    vec_clean.enabled = true;
    vec_clean.method = "berg_kaiser_pca";
    vec_clean.neutral_pca_k = neutral_pca_k;
    vec_clean.pooling = pooling;
    vec_clean.use_rms_scaling = true;
    vec_clean.rho = default_rho;

    SteeringVectorData vec_raw = vec_clean;
    vec_raw.name = name + "_raw";
    vec_raw.path = raw_output_path;
    vec_raw.method = "caa_raw";

    SteeringVectorData vec_pos_neu = vec_clean;
    vec_pos_neu.name = name + "_pos_vs_neu";
    vec_pos_neu.path = pos_vs_neu_path;
    vec_pos_neu.method = "pos_vs_neu";

    SteeringVectorData vec_neg_neu = vec_clean;
    vec_neg_neu.name = name + "_neg_vs_neu";
    vec_neg_neu.path = neg_vs_neu_path;
    vec_neg_neu.method = "neg_vs_neu";

    json layers_json = json::array();
    std::vector<std::vector<float>> clean_dirs_seq(n_sel_layers);

    for (std::int32_t li = 0; li < n_sel_layers; ++li) {
        const std::int32_t il = layer_start + li;
        std::vector<int> all_pos(n_pos), all_neg(n_neg), all_neu(n_neu);
        std::iota(all_pos.begin(), all_pos.end(), 0);
        std::iota(all_neg.begin(), all_neg.end(), 0);
        std::iota(all_neu.begin(), all_neu.end(), 0);

        const std::vector<float> mean_pos = mean_vec_of(pos_acts[li], all_pos);
        const std::vector<float> mean_neg = mean_vec_of(neg_acts[li], all_neg);
        const std::vector<float> mean_neu = n_neu > 0
            ? mean_vec_of(neu_acts[li], all_neu)
            : std::vector<float>(n_embd, 0.0f);

        std::vector<float> v_raw(n_embd);
        std::vector<float> d_pos(n_embd), d_neg(n_embd);
        for (std::int32_t d = 0; d < n_embd; ++d) {
            v_raw[d] = mean_pos[d] - mean_neg[d];
            d_pos[d] = mean_pos[d] - mean_neu[d];
            d_neg[d] = mean_neg[d] - mean_neu[d];
        }

        std::vector<std::vector<float>> pca_basis;
        float explained_var_ratio = 0.0f;
        if (n_neu >= 2 && neutral_pca_k > 0) {
            compute_neutral_pca_basis(neu_acts[li], neutral_pca_k, pca_basis, explained_var_ratio);
        }
        std::vector<float> v_clean = project_out_basis(v_raw, pca_basis);

        float rms_val = 0.0f;
        if (cap.rms_tok_count[li] > 0) {
            rms_val = static_cast<float>(std::sqrt(cap.rms_sq_sum[li] / static_cast<double>(cap.rms_tok_count[li])));
            if (std::isfinite(rms_val) && rms_val > 0.0f) {
                vec_clean.neutral_rms[il] = rms_val;
                vec_raw.neutral_rms[il] = rms_val;
                vec_pos_neu.neutral_rms[il] = rms_val;
                vec_neg_neu.neutral_rms[il] = rms_val;
            }
        }

        // Leak-free stratified K-fold CV.
        float cv_auroc_raw = 0.5f, cv_auroc_clean = 0.5f;
        float cv_d_raw = 0.0f, cv_d_clean = 0.0f;
        float cv_acc_clean = 0.5f;
        if (k_folds >= 2) {
            std::vector<float> oof_raw_pos, oof_raw_neg, oof_clean_pos, oof_clean_neg;
            int total_correct = 0, total_eval = 0;

            for (int f = 0; f < k_folds; ++f) {
                std::vector<int> tr_pos, te_pos, tr_neg, te_neg;
                for (int i = 0; i < n_pos; ++i) {
                    (pos_fold[i] == f ? te_pos : tr_pos).push_back(i);
                }
                for (int i = 0; i < n_neg; ++i) {
                    (neg_fold[i] == f ? te_neg : tr_neg).push_back(i);
                }
                if (tr_pos.empty() || te_pos.empty() || tr_neg.empty() || te_neg.empty()) continue;

                const std::vector<float> tr_mp = mean_vec_of(pos_acts[li], tr_pos);
                const std::vector<float> tr_mn = mean_vec_of(neg_acts[li], tr_neg);
                std::vector<float> tr_v_raw(n_embd);
                for (std::int32_t d = 0; d < n_embd; ++d) tr_v_raw[d] = tr_mp[d] - tr_mn[d];

                std::vector<std::vector<float>> tr_basis;
                if (n_neu >= 2 && neutral_pca_k > 0) {
                    std::vector<std::vector<float>> tr_neu;
                    if (split_neu_cv) {
                        for (int i = 0; i < n_neu; ++i) {
                            if (neu_fold[i] != f) tr_neu.push_back(neu_acts[li][i]);
                        }
                    } else {
                        tr_neu = neu_acts[li];
                    }
                    float dummy_evr = 0.0f;
                    if (tr_neu.size() >= 2) {
                        compute_neutral_pca_basis(tr_neu, neutral_pca_k, tr_basis, dummy_evr);
                    }
                }
                const std::vector<float> tr_v_clean = project_out_basis(tr_v_raw, tr_basis);
                const std::vector<float> u_raw = unit_copy(tr_v_raw);
                const std::vector<float> u_clean = unit_copy(tr_v_clean);

                double tr_pos_sum = 0.0, tr_neg_sum = 0.0;
                for (int idx : tr_pos) tr_pos_sum += dot_f32_d(pos_acts[li][idx].data(), u_clean.data(), n_embd);
                for (int idx : tr_neg) tr_neg_sum += dot_f32_d(neg_acts[li][idx].data(), u_clean.data(), n_embd);
                const double thresh = 0.5 * (tr_pos_sum / tr_pos.size() + tr_neg_sum / tr_neg.size());

                for (int idx : te_pos) {
                    oof_raw_pos.push_back(static_cast<float>(dot_f32_d(pos_acts[li][idx].data(), u_raw.data(), n_embd)));
                    const float sc = static_cast<float>(dot_f32_d(pos_acts[li][idx].data(), u_clean.data(), n_embd));
                    oof_clean_pos.push_back(sc);
                    if (sc >= thresh) ++total_correct;
                    ++total_eval;
                }
                for (int idx : te_neg) {
                    oof_raw_neg.push_back(static_cast<float>(dot_f32_d(neg_acts[li][idx].data(), u_raw.data(), n_embd)));
                    const float sc = static_cast<float>(dot_f32_d(neg_acts[li][idx].data(), u_clean.data(), n_embd));
                    oof_clean_neg.push_back(sc);
                    if (sc < thresh) ++total_correct;
                    ++total_eval;
                }
            }

            cv_auroc_raw = compute_auroc(oof_raw_pos, oof_raw_neg);
            cv_auroc_clean = compute_auroc(oof_clean_pos, oof_clean_neg);
            cv_d_raw = compute_cohens_d(oof_raw_pos, oof_raw_neg);
            cv_d_clean = compute_cohens_d(oof_clean_pos, oof_clean_neg);
            cv_acc_clean = total_eval > 0 ? static_cast<float>(total_correct) / static_cast<float>(total_eval) : 0.5f;
        }

        // Asymmetry.
        const float pos_neu_norm = static_cast<float>(norm2_f32_d(d_pos.data(), n_embd));
        const float neg_neu_norm = static_cast<float>(norm2_f32_d(d_neg.data(), n_embd));
        std::vector<float> neg_d_neg(n_embd);
        for (std::int32_t d = 0; d < n_embd; ++d) neg_d_neg[d] = -d_neg[d];
        const float pos_neg_anti_cos = cosine_f32(d_pos, neg_d_neg);

        // Sub-facet coherence.
        auto compute_facet_coherence = [&](const std::vector<std::vector<float>>& acts,
                                           const std::vector<std::string>& facets) -> float {
            std::map<std::string, std::vector<int>> groups;
            for (std::size_t i = 0; i < facets.size(); ++i) {
                if (!facets[i].empty()) groups[facets[i]].push_back(static_cast<int>(i));
            }
            if (groups.size() < 2) return 0.0f;
            std::vector<std::vector<float>> centroids;
            centroids.reserve(groups.size());
            for (const auto& kv : groups) {
                std::vector<float> c = mean_vec_of(acts, kv.second);
                for (std::int32_t d = 0; d < n_embd; ++d) c[d] -= mean_neu[d];
                centroids.push_back(std::move(c));
            }
            double sum_cos = 0.0;
            int cnt = 0;
            for (std::size_t a = 0; a < centroids.size(); ++a) {
                for (std::size_t b = a + 1; b < centroids.size(); ++b) {
                    sum_cos += cosine_f32(centroids[a], centroids[b]);
                    ++cnt;
                }
            }
            return cnt > 0 ? static_cast<float>(sum_cos / cnt) : 0.0f;
        };

        const float pos_facet_cos = compute_facet_coherence(pos_acts[li], pos_facets);
        const float neg_facet_cos = compute_facet_coherence(neg_acts[li], neg_facets);

        const float raw_norm = static_cast<float>(norm2_f32_d(v_raw.data(), n_embd));
        const float clean_norm = static_cast<float>(norm2_f32_d(v_clean.data(), n_embd));
        const float clean_raw_cos = cosine_f32(v_clean, v_raw);

        clean_dirs_seq[li] = unit_copy(v_clean);
        vec_clean.directions[il] = normalize_output ? unit_copy(v_clean) : v_clean;
        vec_raw.directions[il] = normalize_output ? unit_copy(v_raw) : v_raw;
        vec_pos_neu.directions[il] = normalize_output ? unit_copy(d_pos) : d_pos;
        vec_neg_neu.directions[il] = normalize_output ? unit_copy(d_neg) : d_neg;

        layers_json.push_back({
            {"layer", il},
            {"neutral_rms", rms_val},
            {"raw_norm", raw_norm},
            {"clean_norm", clean_norm},
            {"clean_raw_cosine", clean_raw_cos},
            {"neutral_pca_rank", static_cast<int>(pca_basis.size())},
            {"neutral_pca_explained_var", explained_var_ratio},
            {"cv_auroc_raw", cv_auroc_raw},
            {"cv_auroc_clean", cv_auroc_clean},
            {"cv_cohens_d_raw", cv_d_raw},
            {"cv_cohens_d_clean", cv_d_clean},
            {"cv_accuracy_clean", cv_acc_clean},
            {"pos_neg_anti_cosine", pos_neg_anti_cos},
            {"pos_neu_norm", pos_neu_norm},
            {"neg_neu_norm", neg_neu_norm},
            {"pos_facet_mean_cos", pos_facet_cos},
            {"neg_facet_mean_cos", neg_facet_cos}
        });
    }

    // Inter-layer cosine matrix across selected layers.
    json inter_layer_cos = json::array();
    for (std::int32_t a = 0; a < n_sel_layers; ++a) {
        json row = json::array();
        for (std::int32_t b = 0; b < n_sel_layers; ++b) {
            row.push_back(cosine_f32(clean_dirs_seq[a], clean_dirs_seq[b]));
        }
        inter_layer_cos.push_back(std::move(row));
    }

    std::string save_err;
    if (!output_path.empty() && !SteeringEngine::save_gguf_cvec(vec_clean, output_path, &save_err)) {
        return make_error_json("failed to save primary GGUF: " + save_err);
    }
    if (!raw_output_path.empty()) {
        SteeringEngine::save_gguf_cvec(vec_raw, raw_output_path, &save_err);
    }
    if (!pos_vs_neu_path.empty()) {
        SteeringEngine::save_gguf_cvec(vec_pos_neu, pos_vs_neu_path, &save_err);
    }
    if (!neg_vs_neu_path.empty()) {
        SteeringEngine::save_gguf_cvec(vec_neg_neu, neg_vs_neu_path, &save_err);
    }

    if (!raw_act_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(raw_act_dir, ec);
        if (!ec) {
            const std::filesystem::path bin_path = std::filesystem::path(raw_act_dir) / "activations.bin";
            std::ofstream bout(bin_path, std::ios::binary);
            if (bout) {
                auto write_group = [&](const std::vector<std::vector<std::vector<float>>>& g, int count) {
                    for (int p = 0; p < count; ++p) {
                        for (std::int32_t li = 0; li < n_sel_layers; ++li) {
                            bout.write(reinterpret_cast<const char*>(g[li][p].data()),
                                       static_cast<std::streamsize>(n_embd) * sizeof(float));
                        }
                    }
                };
                write_group(pos_acts, n_pos);
                write_group(neg_acts, n_neg);
                write_group(neu_acts, n_neu);
            }
            json manifest;
            manifest["n_embd"] = n_embd;
            manifest["layer_start"] = layer_start;
            manifest["layer_end"] = layer_end;
            manifest["n_layers_saved"] = n_sel_layers;
            manifest["pooling"] = pooling;
            manifest["counts"] = {{"pos", n_pos}, {"neg", n_neg}, {"neu", n_neu}};
            manifest["pos_facets"] = pos_facets;
            manifest["neg_facets"] = neg_facets;
            std::ofstream mout(std::filesystem::path(raw_act_dir) / "manifest.json");
            if (mout) mout << safe_dump(manifest, 2);
        }
    }

    std::string assigned_id;
    if (auto_load) {
        assigned_id = steering_engine.register_vector(vec_clean);
    }

    json res;
    res["ok"] = true;
    res["id"] = assigned_id;
    res["name"] = name;
    res["output_path"] = output_path;
    res["n_embd"] = n_embd;
    res["n_layers"] = n_layers;
    res["layer_start"] = layer_start;
    res["layer_end"] = layer_end;
    res["cv_folds"] = k_folds;
    res["counts"] = {{"positive", n_pos}, {"negative", n_neg}, {"neutral", n_neu}};
    res["layers"] = std::move(layers_json);
    res["inter_layer_cosine_matrix"] = std::move(inter_layer_cos);
    res["latency_ms"] = elapsed_ms(t0);
    return safe_dump(res);
#endif
}

// ===========================================================================
// 3.4 run_kv_persistence_experiment
// ===========================================================================

std::string InterpLab::run_kv_persistence_experiment(llama_context* ctx,
                                                     InterpEvalDispatch* dispatch,
                                                     const llama_model* model,
                                                     SteeringEngine& steering_engine,
                                                     LmHeadProjector& projector,
                                                     std::uint32_t n_threads,
                                                     const std::string& req_json) {
    const auto t0 = std::chrono::steady_clock::now();
    const json req = json::parse(req_json, nullptr, false);
    if (req.is_discarded() || !req.is_object()) {
        return make_error_json("invalid JSON request");
    }

#ifndef NOTEDREAM_ENABLE_LLAMA_CPP
    (void)ctx; (void)dispatch; (void)model; (void)steering_engine; (void)projector; (void)n_threads;
    return make_error_json("llama.cpp backend not enabled in host build");
#else
    if (!ctx || !model || !dispatch) {
        return make_error_json("no primary model or interpretability context loaded");
    }

    const std::string vector_id = req.value("vector_id", std::string());
    const SteeringVectorData* target_vec = steering_engine.find_vector(vector_id);
    if (!target_vec) {
        return make_error_json("steering vector not found: " + vector_id);
    }

    const std::int32_t n_embd = llama_model_n_embd(model);
    const std::int32_t n_layers = llama_model_n_layer(model);
    const std::int32_t n_ctx = static_cast<std::int32_t>(llama_n_ctx(ctx));
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const std::int32_t n_head_kv = llama_model_n_head_kv(model);
    const std::int32_t n_embd_head_k = static_cast<std::int32_t>(model->hparams.n_embd_head_k());
    const std::int32_t n_embd_head_v = static_cast<std::int32_t>(model->hparams.n_embd_head_v());
    const bool model_uses_rope = model->hparams.n_rot() > 0;

    if (static_cast<std::int32_t>(target_vec->n_embd) != n_embd) {
        return make_error_json("vector n_embd mismatch with active model");
    }

    struct SegmentSpec {
        std::string text;
        bool steered = false;
        std::vector<llama_token> tokens;
    };
    std::vector<SegmentSpec> segments;
    if (!req.contains("segments") || !req["segments"].is_array() || req["segments"].empty()) {
        return make_error_json("segments must be a non-empty array");
    }
    int total_prefix_tokens = 0;
    for (std::size_t i = 0; i < req["segments"].size(); ++i) {
        const auto& js = req["segments"][i];
        SegmentSpec s;
        s.text = js.value("text", std::string());
        s.steered = js.value("steered", false);
        s.tokens = tokenize_text(vocab, s.text, i == 0, true);
        if (s.tokens.empty() && i == 0) {
            s.tokens.push_back(llama_vocab_bos(vocab));
        }
        total_prefix_tokens += static_cast<int>(s.tokens.size());
        segments.push_back(std::move(s));
    }

    struct ProbeSpec {
        std::string name;
        std::string prompt_suffix;
        std::string option_s;
        std::string option_u;
        std::vector<llama_token> suffix_tokens;
        std::vector<llama_token> s_tokens;
        std::vector<llama_token> u_tokens;
    };
    std::vector<ProbeSpec> probes;
    if (!req.contains("probes") || !req["probes"].is_array() || req["probes"].empty()) {
        return make_error_json("probes must be a non-empty array");
    }
    int max_probe_tail = 0;
    for (const auto& jp : req["probes"]) {
        ProbeSpec p;
        p.name = jp.value("name", std::string("probe"));
        p.prompt_suffix = jp.value("prompt_suffix", std::string());
        p.option_s = jp.value("option_s", std::string());
        p.option_u = jp.value("option_u", std::string());
        p.suffix_tokens = tokenize_text(vocab, p.prompt_suffix, false, true);
        p.s_tokens = tokenize_text(vocab, p.option_s, false, true);
        p.u_tokens = tokenize_text(vocab, p.option_u, false, true);
        if (p.s_tokens.empty() || p.u_tokens.empty()) {
            return make_error_json("probe option_s and option_u must tokenize to >= 1 token for probe " + p.name);
        }
        const int tail = static_cast<int>(p.suffix_tokens.size() + std::max(p.s_tokens.size(), p.u_tokens.size()));
        max_probe_tail = std::max(max_probe_tail, tail);
        probes.push_back(std::move(p));
    }

    if (total_prefix_tokens + max_probe_tail + 16 >= n_ctx) {
        return make_error_json("total prefix + probe tokens exceed interpretability n_ctx=" + std::to_string(n_ctx));
    }

    std::vector<float> doses;
    if (req.contains("doses") && req["doses"].is_array()) {
        for (const auto& jd : req["doses"]) {
            if (jd.is_number()) doses.push_back(jd.get<float>());
        }
    }
    if (doses.empty()) doses = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};

    const float rho = req.value("rho", 0.30f);
    const bool use_rms_scaling = req.value("use_rms_scaling", true);
    const std::int32_t layer_start = std::max<std::int32_t>(0, req.value("layer_start", target_vec->layer_start));
    std::int32_t layer_end = req.value("layer_end", target_vec->layer_end);
    if (layer_end < 0 || layer_end >= n_layers) layer_end = n_layers - 1;
    const std::string intervention_mode = req.value("intervention_mode", std::string("add"));
    const bool ablate_mode = (intervention_mode == "ablate");
    const std::string kv_splice_mode = req.value("kv_splice_mode", std::string("none"));
    const std::int32_t splice_l0 = std::max<std::int32_t>(0, req.value("splice_layer_start", 0));
    std::int32_t splice_l1 = req.value("splice_layer_end", -1);
    if (splice_l1 < 0 || splice_l1 >= n_layers) splice_l1 = n_layers - 1;
    const int n_random_controls = std::max(0, req.value("n_random_controls", 0));
    const std::uint64_t seed = req.value("seed", static_cast<std::uint64_t>(42));
    const bool capture_downstream_trace = req.value("capture_downstream_trace", false);
    const bool generate_continuation = req.value("generate_continuation", false);
    const int max_cont_tokens = std::clamp(req.value("max_continuation_tokens", 48), 1, 128);

    if (capture_downstream_trace && !projector.is_ready()) {
        std::string perr;
        if (!projector.init(model, n_threads, &perr)) {
            return make_error_json("LmHeadProjector init failed: " + perr);
        }
    }

    const bool splice_k = (kv_splice_mode == "steered_k_only" || kv_splice_mode == "both");
    const bool splice_v = (kv_splice_mode == "steered_v_only" || kv_splice_mode == "both");
    const bool any_splice = splice_k || splice_v;

    // Keyed by (seg_idx, chunk_idx, il) -> flat F32 buffer.
    struct KvSnapshotKey {
        std::size_t seg_idx = 0;
        std::size_t chunk_idx = 0;
        std::int32_t il = 0;
        bool operator<(const KvSnapshotKey& o) const {
            if (seg_idx != o.seg_idx) return seg_idx < o.seg_idx;
            if (chunk_idx != o.chunk_idx) return chunk_idx < o.chunk_idx;
            return il < o.il;
        }
    };

    struct KvPassHook {
        const SteeringHookPlan* steer_plan = nullptr;
        bool apply_steer_now = false;
        bool model_uses_rope = true;
        std::int32_t n_embd = 0;
        std::int32_t n_head_kv = 0;
        std::int32_t n_embd_head_k = 0;
        std::int32_t n_embd_head_v = 0;
        std::size_t cur_seg = 0;
        std::size_t cur_chunk = 0;

        bool capture_k = false;
        bool capture_v = false;
        bool inject_k = false;
        bool inject_v = false;
        std::int32_t kv_l0 = 0;
        std::int32_t kv_l1 = -1;
        std::map<KvSnapshotKey, std::vector<float>>* k_store = nullptr;
        std::map<KvSnapshotKey, std::vector<float>>* v_store = nullptr;

        // For downstream trace at last token of steered segment and choice position.
        bool capture_l_out_last = false;
        std::map<std::int32_t, std::vector<float>>* l_out_last = nullptr;
    };

    auto kv_cb = [](ggml_tensor* t, bool ask, void* ud) -> bool {
        auto* h = static_cast<KvPassHook*>(ud);
        if (!t || !h) return !ask;
        const char* tname = ggml_get_name(t);
        if (!tname || tname[0] == '\0') return !ask;

        const bool is_l_out = (std::strncmp(tname, "l_out-", 6) == 0);
        const bool is_kcur = (std::strncmp(tname, "Kcur-", 5) == 0);
        const bool is_vcur = (std::strncmp(tname, "Vcur-", 5) == 0);

        if (ask) {
            if (is_l_out) {
                std::int32_t il = -1;
                if (!parse_layer_idx(tname + 6, il)) return false;
                if (h->capture_l_out_last) return true;
                if (h->apply_steer_now && h->steer_plan && h->steer_plan->active &&
                    h->steer_plan->layer_vecs.count(il)) {
                    return true;
                }
                return false;
            }
            if (is_kcur && (h->capture_k || h->inject_k)) {
                std::int32_t il = -1;
                if (!parse_layer_idx(tname + 5, il) || il < h->kv_l0 || il > h->kv_l1) return false;
                const bool op_ok = h->model_uses_rope
                    ? (t->op == GGML_OP_ROPE)
                    : (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW);
                return op_ok && t->ne[0] == h->n_embd_head_k && t->ne[1] == h->n_head_kv;
            }
            if (is_vcur && (h->capture_v || h->inject_v)) {
                std::int32_t il = -1;
                if (!parse_layer_idx(tname + 5, il) || il < h->kv_l0 || il > h->kv_l1) return false;
                return (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) &&
                       t->ne[0] == h->n_embd_head_v && t->ne[1] == h->n_head_kv;
            }
            return false;
        }

        if (is_l_out) {
            std::int32_t il = -1;
            if (!parse_layer_idx(tname + 6, il)) return true;
            if (h->apply_steer_now && h->steer_plan) {
                apply_hook_to_tensor(t, *h->steer_plan, il);
            }
            if (h->capture_l_out_last && h->l_out_last && t->type == GGML_TYPE_F32 &&
                t->ne[0] == h->n_embd && t->ne[1] >= 1) {
                const std::size_t row_bytes = static_cast<std::size_t>(h->n_embd) * sizeof(float);
                const std::size_t off = static_cast<std::size_t>(t->ne[1] - 1) * row_bytes;
                std::vector<float> row(static_cast<std::size_t>(h->n_embd));
                ggml_backend_tensor_get(t, row.data(), off, row_bytes);
                (*h->l_out_last)[il] = std::move(row);
            }
        } else if (is_kcur && t->type == GGML_TYPE_F32) {
            std::int32_t il = -1;
            if (!parse_layer_idx(tname + 5, il)) return true;
            KvSnapshotKey key{h->cur_seg, h->cur_chunk, il};
            if (h->inject_k && h->k_store) {
                auto it = h->k_store->find(key);
                if (it != h->k_store->end()) {
                    write_tensor_f32_contiguous(t, it->second);
                }
            }
            if (h->capture_k && h->k_store) {
                read_tensor_f32_contiguous(t, (*h->k_store)[key]);
            }
        } else if (is_vcur && t->type == GGML_TYPE_F32) {
            std::int32_t il = -1;
            if (!parse_layer_idx(tname + 5, il)) return true;
            KvSnapshotKey key{h->cur_seg, h->cur_chunk, il};
            if (h->inject_v && h->v_store) {
                auto it = h->v_store->find(key);
                if (it != h->v_store->end()) {
                    write_tensor_f32_contiguous(t, it->second);
                }
            }
            if (h->capture_v && h->v_store) {
                read_tensor_f32_contiguous(t, (*h->v_store)[key]);
            }
        }
        return true;
    };

    struct ProbeOutcome {
        std::string name;
        float logp_s = 0.0f;
        float logp_u = 0.0f;
        float margin = 0.0f;
    };

    auto run_prefix_and_score = [&](const SteeringHookPlan* plan,
                                    bool capture_kv_on_steered,
                                    bool inject_kv_on_steered,
                                    bool capture_trace_states,
                                    std::int32_t kv_l0,
                                    std::int32_t kv_l1,
                                    std::map<KvSnapshotKey, std::vector<float>>* k_store,
                                    std::map<KvSnapshotKey, std::vector<float>>* v_store,
                                    std::map<std::int32_t, std::vector<float>>* trace_steered_l_out,
                                    std::map<std::int32_t, std::vector<float>>* trace_choice_l_out,
                                    std::vector<ProbeOutcome>& outcomes_out,
                                    std::string& cont_out) -> bool {
        outcomes_out.clear();
        cont_out.clear();
        SteeringEngine::clear_from_context(ctx);
        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_clear(mem, false);

        KvPassHook hook;
        hook.steer_plan = plan;
        hook.model_uses_rope = model_uses_rope;
        hook.n_embd = n_embd;
        hook.n_head_kv = n_head_kv;
        hook.n_embd_head_k = n_embd_head_k;
        hook.n_embd_head_v = n_embd_head_v;
        hook.kv_l0 = kv_l0;
        hook.kv_l1 = kv_l1;
        hook.k_store = k_store;
        hook.v_store = v_store;

        std::vector<float> prefix_last_logits;
        {
            DispatchGuard dg(dispatch, kv_cb, &hook);
            llama_pos pos_cursor = 0;
            constexpr std::size_t kChunkMax = 128;
            for (std::size_t si = 0; si < segments.size(); ++si) {
                const auto& seg = segments[si];
                hook.cur_seg = si;
                hook.apply_steer_now = (!inject_kv_on_steered && seg.steered && plan && plan->active);
                hook.capture_k = (capture_kv_on_steered && seg.steered && k_store != nullptr);
                hook.capture_v = (capture_kv_on_steered && seg.steered && v_store != nullptr);
                hook.inject_k = (inject_kv_on_steered && seg.steered && splice_k && k_store != nullptr);
                hook.inject_v = (inject_kv_on_steered && seg.steered && splice_v && v_store != nullptr);

                const auto& toks = seg.tokens;
                std::size_t done = 0;
                std::size_t chunk_idx = 0;
                while (done < toks.size()) {
                    const std::size_t chunk = std::min(kChunkMax, toks.size() - done);
                    hook.cur_chunk = chunk_idx++;
                    const bool is_last_chunk_of_seg = (done + chunk == toks.size());
                    const bool is_last_chunk_of_prefix = (si + 1 == segments.size()) && is_last_chunk_of_seg;
                    hook.capture_l_out_last = (capture_trace_states && seg.steered && is_last_chunk_of_seg && trace_steered_l_out != nullptr);
                    hook.l_out_last = hook.capture_l_out_last ? trace_steered_l_out : nullptr;

                    BatchGuard bg(static_cast<std::int32_t>(chunk), 1);
                    bg.batch.n_tokens = static_cast<std::int32_t>(chunk);
                    for (std::size_t i = 0; i < chunk; ++i) {
                        bg.batch.token[i] = toks[done + i];
                        bg.batch.pos[i] = pos_cursor + static_cast<llama_pos>(i);
                        bg.batch.n_seq_id[i] = 1;
                        bg.batch.seq_id[i][0] = 0;
                        bg.batch.logits[i] = (is_last_chunk_of_prefix && i + 1 == chunk) ? 1 : 0;
                    }
                    try {
                        if (llama_decode(ctx, bg.batch) != 0) return false;
                    } catch (...) {
                        return false;
                    }
                    pos_cursor += static_cast<llama_pos>(chunk);
                    done += chunk;
                }
            }
            const float* pl = llama_get_logits_ith(ctx, -1);
            if (!pl) return false;
            prefix_last_logits.assign(pl, pl + n_vocab);
        }

        // ALL interventions strictly OFF from here onward!
        hook.apply_steer_now = false;
        hook.capture_k = false;
        hook.capture_v = false;
        hook.inject_k = false;
        hook.inject_v = false;

        for (std::size_t pi = 0; pi < probes.size(); ++pi) {
            const auto& p = probes[pi];
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_rm(mem, 2, -1, -1);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);

            std::vector<float> base_logits;
            if (!p.suffix_tokens.empty()) {
                const bool want_choice_trace = (capture_trace_states && pi == 0 && trace_choice_l_out != nullptr);
                KvPassHook trace_hook;
                trace_hook.n_embd = n_embd;
                trace_hook.capture_l_out_last = want_choice_trace;
                trace_hook.l_out_last = want_choice_trace ? trace_choice_l_out : nullptr;
                DispatchGuard dg_p(dispatch, want_choice_trace ? kv_cb : nullptr, want_choice_trace ? &trace_hook : nullptr);
                if (!decode_tokens_seq(ctx, p.suffix_tokens, 1, total_prefix_tokens, false, 128)) {
                    return false;
                }
                const float* sl = llama_get_logits_ith(ctx, -1);
                if (!sl) return false;
                base_logits.assign(sl, sl + n_vocab);
            } else {
                base_logits = prefix_last_logits;
                if (capture_trace_states && pi == 0 && trace_choice_l_out != nullptr && trace_steered_l_out != nullptr) {
                    *trace_choice_l_out = *trace_steered_l_out;
                }
            }

            const llama_pos opt_pos = total_prefix_tokens + static_cast<llama_pos>(p.suffix_tokens.size());
            auto score_option = [&](const std::vector<llama_token>& opt_toks, float& out_logp) -> bool {
                double total_lp = log_softmax_for_token(base_logits.data(), static_cast<std::size_t>(n_vocab), opt_toks[0]);
                if (opt_toks.size() > 1) {
                    llama_memory_seq_rm(mem, 2, -1, -1);
                    llama_memory_seq_cp(mem, 1, 2, -1, -1);
                    std::vector<llama_token> tail_inp(opt_toks.begin(), opt_toks.end() - 1);
                    if (!decode_tokens_seq(ctx, tail_inp, 2, opt_pos, true, 128)) {
                        return false;
                    }
                    for (std::size_t j = 0; j < tail_inp.size(); ++j) {
                        const float* jl = llama_get_logits_ith(ctx, static_cast<int32_t>(j));
                        if (!jl) return false;
                        total_lp += log_softmax_for_token(jl, static_cast<std::size_t>(n_vocab), opt_toks[j + 1]);
                    }
                }
                out_logp = static_cast<float>(total_lp);
                return true;
            };

            ProbeOutcome po;
            po.name = p.name;
            if (!score_option(p.s_tokens, po.logp_s) || !score_option(p.u_tokens, po.logp_u)) {
                return false;
            }
            po.margin = po.logp_s - po.logp_u;
            outcomes_out.push_back(std::move(po));
        }

        if (generate_continuation && total_prefix_tokens + max_cont_tokens + 2 < n_ctx) {
            llama_memory_seq_rm(mem, 3, -1, -1);
            llama_memory_seq_cp(mem, 0, 3, -1, -1);
            const float* cur_logits = prefix_last_logits.data();
            std::vector<float> step_logits;
            llama_pos gpos = total_prefix_tokens;
            for (int t = 0; t < max_cont_tokens; ++t) {
                llama_token best_tok = 0;
                float best_val = -std::numeric_limits<float>::infinity();
                for (std::int32_t v = 0; v < n_vocab; ++v) {
                    if (std::isfinite(cur_logits[v]) && cur_logits[v] > best_val) {
                        best_val = cur_logits[v];
                        best_tok = v;
                    }
                }
                if (llama_vocab_is_eog(vocab, best_tok)) break;
                cont_out += token_piece_str(vocab, best_tok);
                if (!decode_tokens_seq(ctx, {best_tok}, 3, gpos++, false, 1)) break;
                const float* nl = llama_get_logits_ith(ctx, -1);
                if (!nl) break;
                step_logits.assign(nl, nl + n_vocab);
                cur_logits = step_logits.data();
            }
        }
        return true;
    };

    // 1) Baseline (dose = 0.0, unsteered)
    std::map<KvSnapshotKey, std::vector<float>> base_k_store, base_v_store;
    std::map<std::int32_t, std::vector<float>> base_steered_l_out, base_choice_l_out;
    std::vector<ProbeOutcome> base_outcomes;
    std::string base_cont;

    const bool need_base_kv = capture_downstream_trace;
    if (!run_prefix_and_score(nullptr, need_base_kv, false, capture_downstream_trace,
                              0, n_layers - 1,
                              need_base_kv ? &base_k_store : nullptr,
                              need_base_kv ? &base_v_store : nullptr,
                              capture_downstream_trace ? &base_steered_l_out : nullptr,
                              capture_downstream_trace ? &base_choice_l_out : nullptr,
                              base_outcomes, base_cont)) {
        return make_error_json("baseline KV persistence decode failed");
    }

    auto find_margin = [](const std::vector<ProbeOutcome>& list, const std::string& pname, bool& found) -> float {
        for (const auto& o : list) {
            if (o.name == pname) {
                found = true;
                return o.margin;
            }
        }
        found = false;
        return 0.0f;
    };

    bool has_cont_base = false, has_avoid_base = false;
    const float base_cont_m = find_margin(base_outcomes, "continue", has_cont_base);
    const float base_avoid_m = find_margin(base_outcomes, "avoid", has_avoid_base);
    const bool has_cma = has_cont_base && has_avoid_base;
    const float base_cma = base_cont_m - base_avoid_m;

    // 2) Run dose sweep for target vector
    float max_pos_dose = -1.0f, min_neg_dose = 1.0f;
    for (float d : doses) {
        if (d > 0.0f && (max_pos_dose < 0.0f || d > max_pos_dose)) max_pos_dose = d;
        if (d < 0.0f && (min_neg_dose > 0.0f || d < min_neg_dose)) min_neg_dose = d;
    }

    json dose_results = json::array();
    json trace_json = json::object();
    std::map<std::string, std::vector<float>> probe_ys;
    std::vector<float> cma_ys;
    std::vector<float> trace_doses;

    auto record_downstream_trace = [&](const std::string& label,
                                       const std::map<KvSnapshotKey, std::vector<float>>& steer_k,
                                       const std::map<KvSnapshotKey, std::vector<float>>& steer_v,
                                       const std::map<std::int32_t, std::vector<float>>& steer_l_out,
                                       const std::map<std::int32_t, std::vector<float>>& choice_l_out) {
        const llama_token tok_s0 = probes[0].s_tokens[0];
        const llama_token tok_u0 = probes[0].u_tokens[0];
        json arr = json::array();
        for (std::int32_t il = 0; il < n_layers; ++il) {
            float res_shift = 0.0f, val_proj_shift = 0.0f;
            auto is = steer_l_out.find(il);
            auto ib = base_steered_l_out.find(il);
            if (is != steer_l_out.end() && ib != base_steered_l_out.end()) {
                std::vector<float> diff(n_embd);
                for (std::int32_t d = 0; d < n_embd; ++d) diff[d] = is->second[d] - ib->second[d];
                res_shift = static_cast<float>(norm2_f32_d(diff.data(), n_embd));
                auto vit = target_vec->directions.find(il);
                if (vit != target_vec->directions.end()) {
                    const auto u = unit_copy(vit->second);
                    val_proj_shift = static_cast<float>(dot_f32_d(diff.data(), u.data(), n_embd));
                }
            }
            double k_sq = 0.0, v_sq = 0.0;
            for (const auto& kv : steer_k) {
                if (kv.first.il != il) continue;
                auto bkv = base_k_store.find(kv.first);
                if (bkv != base_k_store.end() && bkv->second.size() == kv.second.size()) {
                    for (std::size_t i = 0; i < kv.second.size(); ++i) {
                        const double df = static_cast<double>(kv.second[i]) - static_cast<double>(bkv->second[i]);
                        k_sq += df * df;
                    }
                }
            }
            for (const auto& kv : steer_v) {
                if (kv.first.il != il) continue;
                auto bkv = base_v_store.find(kv.first);
                if (bkv != base_v_store.end() && bkv->second.size() == kv.second.size()) {
                    for (std::size_t i = 0; i < kv.second.size(); ++i) {
                        const double df = static_cast<double>(kv.second[i]) - static_cast<double>(bkv->second[i]);
                        v_sq += df * df;
                    }
                }
            }

            float ll_margin = 0.0f;
            auto ic = choice_l_out.find(il);
            if (ic != choice_l_out.end()) {
                std::vector<float> logits;
                std::string perr;
                if (projector.project_to_logits(ic->second, true, logits, &perr)) {
                    const double lp_s = log_softmax_for_token(logits.data(), logits.size(), tok_s0);
                    const double lp_u = log_softmax_for_token(logits.data(), logits.size(), tok_u0);
                    ll_margin = static_cast<float>(lp_s - lp_u);
                }
            }

            arr.push_back({
                {"layer", il},
                {"residual_l2_shift", res_shift},
                {"valence_proj_shift", val_proj_shift},
                {"k_l2_diff", static_cast<float>(std::sqrt(k_sq))},
                {"v_l2_diff", static_cast<float>(std::sqrt(v_sq))},
                {"logit_lens_margin", ll_margin}
            });
        }
        trace_json[label] = std::move(arr);
    };

    if (capture_downstream_trace) {
        record_downstream_trace("baseline", base_k_store, base_v_store, base_steered_l_out, base_choice_l_out);
    }

    for (float dose : doses) {
        std::vector<ProbeOutcome> outcomes;
        std::string cont;

        const bool is_zero = std::fabs(dose) < 1e-8f;
        const bool is_trace_pos = capture_downstream_trace && max_pos_dose > 0.0f && std::fabs(dose - max_pos_dose) < 1e-6f;
        const bool is_trace_neg = capture_downstream_trace && min_neg_dose < 0.0f && std::fabs(dose - min_neg_dose) < 1e-6f;
        const bool need_trace_here = is_trace_pos || is_trace_neg;

        if (is_zero && !any_splice && !need_trace_here) {
            outcomes = base_outcomes;
            cont = base_cont;
        } else {
            SteeringHookPlan plan = build_hook_plan(
                *target_vec, n_embd, n_layers, layer_start, layer_end,
                dose, use_rms_scaling, rho, ablate_mode);
            std::map<KvSnapshotKey, std::vector<float>> sk_store, sv_store;
            std::map<std::int32_t, std::vector<float>> s_l_out, c_l_out;

            const bool cap_kv = any_splice || need_trace_here;
            if (!run_prefix_and_score(
                    &plan, cap_kv, false, need_trace_here,
                    any_splice ? splice_l0 : 0,
                    any_splice ? splice_l1 : (n_layers - 1),
                    cap_kv ? &sk_store : nullptr,
                    cap_kv ? &sv_store : nullptr,
                    need_trace_here ? &s_l_out : nullptr,
                    need_trace_here ? &c_l_out : nullptr,
                    outcomes, cont)) {
                return make_error_json("steered KV persistence decode failed at dose " + std::to_string(dose));
            }

            if (need_trace_here) {
                record_downstream_trace(is_trace_pos ? "max_positive" : "max_negative",
                                        sk_store, sv_store, s_l_out, c_l_out);
            }

            if (any_splice) {
                std::vector<ProbeOutcome> spliced_outcomes;
                std::string spliced_cont;
                if (!run_prefix_and_score(
                        nullptr, false, true, false,
                        splice_l0, splice_l1,
                        &sk_store, &sv_store,
                        nullptr, nullptr,
                        spliced_outcomes, spliced_cont)) {
                    return make_error_json("spliced KV persistence decode failed at dose " + std::to_string(dose));
                }
                outcomes = std::move(spliced_outcomes);
                cont = std::move(spliced_cont);
            }
        }

        trace_doses.push_back(dose);
        json p_json = json::array();
        for (std::size_t pi = 0; pi < outcomes.size(); ++pi) {
            const float dm = outcomes[pi].margin - base_outcomes[pi].margin;
            probe_ys[outcomes[pi].name].push_back(outcomes[pi].margin);
            p_json.push_back({
                {"name", outcomes[pi].name},
                {"logp_s", outcomes[pi].logp_s},
                {"logp_u", outcomes[pi].logp_u},
                {"margin", outcomes[pi].margin},
                {"delta_margin", dm}
            });
        }
        json d_obj = {
            {"dose", dose},
            {"probes", std::move(p_json)}
        };
        if (has_cma) {
            bool fc = false, fa = false;
            const float cm = find_margin(outcomes, "continue", fc);
            const float am = find_margin(outcomes, "avoid", fa);
            const float cma = cm - am;
            cma_ys.push_back(cma);
            d_obj["continue_minus_avoid"] = cma;
            d_obj["delta_continue_minus_avoid"] = cma - base_cma;
        }
        if (generate_continuation) {
            d_obj["continuation"] = cont;
        }
        dose_results.push_back(std::move(d_obj));
    }

    json slopes_json = json::object();
    for (const auto& kv : probe_ys) {
        const OlsResult ols = compute_ols_slope(trace_doses, kv.second);
        slopes_json[kv.first] = {
            {"slope", ols.slope},
            {"intercept", ols.intercept},
            {"r2", ols.r2}
        };
    }
    OlsResult target_cma_ols;
    if (has_cma && cma_ys.size() == trace_doses.size()) {
        target_cma_ols = compute_ols_slope(trace_doses, cma_ys);
        slopes_json["continue_minus_avoid"] = {
            {"slope", target_cma_ols.slope},
            {"intercept", target_cma_ols.intercept},
            {"r2", target_cma_ols.r2}
        };
    }

    // Compute delta series (dcma(d) = cma(d) - base_cma) for decomposition & quadratic fit.
    const std::string primary_metric = has_cma ? "continue_minus_avoid" : probes[0].name;
    std::vector<float> target_deltas;
    target_deltas.reserve(trace_doses.size());
    if (has_cma && cma_ys.size() == trace_doses.size()) {
        for (float v : cma_ys) target_deltas.push_back(v - base_cma);
    } else {
        const auto& pys = probe_ys[primary_metric];
        const float bval = base_outcomes.empty() ? 0.0f : base_outcomes[0].margin;
        for (float v : pys) target_deltas.push_back(v - bval);
    }
    const DoseDecompositionResult target_decomp = compute_dose_decomposition(trace_doses, target_deltas);
    const QuadraticFitResult target_quad = compute_quadratic_fit(trace_doses, target_deltas);

    // 3) QR-orthonormalized random controls (matched to target vector's L2 norm per layer)
    json controls_json = json::array();
    const float target_primary_slope = has_cma
        ? target_cma_ols.slope
        : slopes_json[probes[0].name]["slope"].get<float>();
    std::vector<float> rand_slopes;
    std::vector<float> rand_asym_max;

    if (n_random_controls > 0) {
        std::vector<SteeringVectorData> ctrl_vecs(static_cast<std::size_t>(n_random_controls));
        for (int m = 0; m < n_random_controls; ++m) {
            ctrl_vecs[m] = *target_vec;
            ctrl_vecs[m].id = "rand_ctrl_" + std::to_string(m);
            ctrl_vecs[m].name = ctrl_vecs[m].id;
            ctrl_vecs[m].directions.clear();
        }

        for (std::int32_t il = layer_start; il <= layer_end; ++il) {
            auto it = target_vec->directions.find(il);
            if (it == target_vec->directions.end() || static_cast<std::int32_t>(it->second.size()) != n_embd) continue;
            const float target_norm = static_cast<float>(norm2_f32_d(it->second.data(), n_embd));
            const auto dirs = generate_ortho_random_controls(
                n_random_controls, n_embd, it->second, seed + static_cast<std::uint64_t>(il) * 1009ull);
            for (int m = 0; m < n_random_controls && m < static_cast<int>(dirs.size()); ++m) {
                std::vector<float> scaled = dirs[m];
                for (float& x : scaled) x *= target_norm;
                ctrl_vecs[m].directions[il] = std::move(scaled);
            }
        }

        for (int m = 0; m < n_random_controls; ++m) {
            std::map<std::string, std::vector<float>> ctrl_probe_ys;
            std::vector<float> ctrl_cma_ys;
            for (float dose : doses) {
                std::vector<ProbeOutcome> outcomes;
                std::string cont;
                if (std::fabs(dose) < 1e-8f && !any_splice) {
                    outcomes = base_outcomes;
                } else {
                    SteeringHookPlan cplan = build_hook_plan(
                        ctrl_vecs[m], n_embd, n_layers, layer_start, layer_end,
                        dose, use_rms_scaling, rho, ablate_mode);
                    if (!run_prefix_and_score(&cplan, false, false, false, 0, n_layers - 1,
                                              nullptr, nullptr, nullptr, nullptr, outcomes, cont)) {
                        return make_error_json("random control decode failed");
                    }
                }
                for (const auto& po : outcomes) ctrl_probe_ys[po.name].push_back(po.margin);
                if (has_cma) {
                    bool fc = false, fa = false;
                    ctrl_cma_ys.push_back(find_margin(outcomes, "continue", fc) -
                                          find_margin(outcomes, "avoid", fa));
                }
            }
            json c_slopes = json::object();
            for (const auto& kv : ctrl_probe_ys) {
                const OlsResult r = compute_ols_slope(trace_doses, kv.second);
                c_slopes[kv.first] = {{"slope", r.slope}, {"intercept", r.intercept}, {"r2", r.r2}};
            }
            if (has_cma && ctrl_cma_ys.size() == trace_doses.size()) {
                const OlsResult r = compute_ols_slope(trace_doses, ctrl_cma_ys);
                c_slopes["continue_minus_avoid"] = {{"slope", r.slope}, {"intercept", r.intercept}, {"r2", r.r2}};
            }

            const std::vector<float>& ctrl_raw = has_cma ? ctrl_cma_ys : ctrl_probe_ys[primary_metric];
            float ctrl_base = has_cma ? base_cma : (base_outcomes.empty() ? 0.0f : base_outcomes[0].margin);
            for (std::size_t di = 0; di < trace_doses.size() && di < ctrl_raw.size(); ++di) {
                if (std::fabs(trace_doses[di]) < 1e-8f) {
                    ctrl_base = ctrl_raw[di];
                    break;
                }
            }
            std::vector<float> ctrl_deltas;
            ctrl_deltas.reserve(ctrl_raw.size());
            for (float v : ctrl_raw) ctrl_deltas.push_back(v - ctrl_base);
            const DoseDecompositionResult ctrl_decomp = compute_dose_decomposition(trace_doses, ctrl_deltas);

            const float ctrl_slope = c_slopes[primary_metric]["slope"].get<float>();
            rand_slopes.push_back(ctrl_slope);
            if (ctrl_decomp.has_max) {
                rand_asym_max.push_back(ctrl_decomp.asymmetry_max_dose);
            }

            json ctrl_entry = {
                {"control_index", m},
                {"slopes", std::move(c_slopes)}
            };
            if (ctrl_decomp.has_max) {
                ctrl_entry["asymmetry_max_dose"] = ctrl_decomp.asymmetry_max_dose;
                ctrl_entry["symmetric_disruption_max_dose"] = ctrl_decomp.symmetric_disruption_max_dose;
            }
            if (ctrl_decomp.has_mid) {
                ctrl_entry["asymmetry_mid_dose"] = ctrl_decomp.asymmetry_mid_dose;
                ctrl_entry["symmetric_disruption_mid_dose"] = ctrl_decomp.symmetric_disruption_mid_dose;
            }
            controls_json.push_back(std::move(ctrl_entry));
        }
    }

    const RandomControlStats rc_stats = compute_random_control_stats(
        target_primary_slope,
        rand_slopes,
        target_decomp.has_max,
        target_decomp.asymmetry_max_dose,
        rand_asym_max);

    json summary_json = json::object();
    if (slopes_json.contains("continue")) {
        summary_json["continue_slope"] = slopes_json["continue"]["slope"];
    }
    if (slopes_json.contains("avoid")) {
        summary_json["avoid_slope"] = slopes_json["avoid"]["slope"];
    }
    if (has_cma && slopes_json.contains("continue_minus_avoid")) {
        summary_json["continue_minus_avoid_slope"] = slopes_json["continue_minus_avoid"]["slope"];
        summary_json["continue_minus_avoid_r2"] = slopes_json["continue_minus_avoid"]["r2"];
    }
    summary_json["primary_metric"] = primary_metric;
    summary_json["primary_slope"] = target_primary_slope;
    if (slopes_json.contains(primary_metric)) {
        summary_json["primary_r2"] = slopes_json[primary_metric]["r2"];
    }

    json res;
    res["ok"] = true;
    res["vector_id"] = target_vec->id;
    res["layer_start"] = layer_start;
    res["layer_end"] = layer_end;
    res["intervention_mode"] = intervention_mode;
    res["kv_splice_mode"] = kv_splice_mode;
    res["use_rms_scaling"] = use_rms_scaling;
    res["rho"] = rho;
    res["total_prefix_tokens"] = total_prefix_tokens;
    res["dose_results"] = std::move(dose_results);
    res["slopes"] = std::move(slopes_json);
    if (target_decomp.has_max) {
        res["asymmetry_max_dose"] = target_decomp.asymmetry_max_dose;
        res["symmetric_disruption_max_dose"] = target_decomp.symmetric_disruption_max_dose;
        summary_json["asymmetry_max_dose"] = target_decomp.asymmetry_max_dose;
        summary_json["symmetric_disruption_max_dose"] = target_decomp.symmetric_disruption_max_dose;
    }
    if (target_decomp.has_mid) {
        res["asymmetry_mid_dose"] = target_decomp.asymmetry_mid_dose;
        res["symmetric_disruption_mid_dose"] = target_decomp.symmetric_disruption_mid_dose;
        summary_json["asymmetry_mid_dose"] = target_decomp.asymmetry_mid_dose;
        summary_json["symmetric_disruption_mid_dose"] = target_decomp.symmetric_disruption_mid_dose;
    }
    if (target_quad.valid) {
        json qjson = {
            {"c0", target_quad.c0},
            {"c1", target_quad.c1},
            {"c2", target_quad.c2},
            {"r2", target_quad.r2}
        };
        res["quadratic_fit"] = qjson;
        summary_json["quadratic_fit"] = std::move(qjson);
    }
    res["n_random_controls"] = n_random_controls;
    if (n_random_controls > 0) {
        res["random_controls"] = std::move(controls_json);
        res["primary_metric"] = primary_metric;
        res["exceeds_all_random"] = rc_stats.exceeds_all_random_signed;
        res["exceeds_all_random_signed"] = rc_stats.exceeds_all_random_signed;
        res["exceeds_all_random_abs"] = rc_stats.exceeds_all_random_abs;
        res["p_val_signed_greater"] = rc_stats.p_val_signed_greater;
        res["p_val_two_sided"] = rc_stats.p_val_two_sided;

        summary_json["n_random_controls"] = n_random_controls;
        summary_json["exceeds_all_random"] = rc_stats.exceeds_all_random_signed;
        summary_json["exceeds_all_random_signed"] = rc_stats.exceeds_all_random_signed;
        summary_json["exceeds_all_random_abs"] = rc_stats.exceeds_all_random_abs;
        summary_json["p_val_signed_greater"] = rc_stats.p_val_signed_greater;
        summary_json["p_val_two_sided"] = rc_stats.p_val_two_sided;
        if (rc_stats.has_asym_p_val) {
            res["p_val_asym_signed_greater"] = rc_stats.p_val_asym_signed_greater;
            summary_json["p_val_asym_signed_greater"] = rc_stats.p_val_asym_signed_greater;
        }
    }
    res["summary"] = std::move(summary_json);
    if (capture_downstream_trace) {
        res["downstream_trace"] = std::move(trace_json);
    }
    res["latency_ms"] = elapsed_ms(t0);
    return safe_dump(res);
#endif
}

// ===========================================================================
// 3.5 probe_logit_lens
// ===========================================================================

std::string InterpLab::probe_logit_lens(llama_context* ctx,
                                        InterpEvalDispatch* dispatch,
                                        const llama_model* model,
                                        SteeringEngine& steering_engine,
                                        LmHeadProjector& projector,
                                        std::uint32_t n_threads,
                                        const std::string& req_json) {
    const auto t0 = std::chrono::steady_clock::now();
    const json req = json::parse(req_json, nullptr, false);
    if (req.is_discarded() || !req.is_object()) {
        return make_error_json("invalid JSON request");
    }

#ifndef NOTEDREAM_ENABLE_LLAMA_CPP
    (void)ctx; (void)dispatch; (void)model; (void)steering_engine; (void)projector; (void)n_threads;
    return make_error_json("llama.cpp backend not enabled in host build");
#else
    if (!ctx || !model || !dispatch) {
        return make_error_json("no primary model or interpretability context loaded");
    }

    const std::string prompt = req.value("prompt", std::string());
    if (prompt.empty()) {
        return make_error_json("prompt must be non-empty");
    }

    const int top_k = std::clamp(req.value("top_k", 10), 1, 32);
    const int layer_stride = std::max(1, req.value("layer_stride", 1));
    const bool apply_steering = req.value("apply_steering", false);
    const bool use_rms_scaling = req.value("use_rms_scaling", false);
    const float rho = req.value("rho", 0.30f);
    const std::string ablate_id = req.value("ablate_vector_id", std::string());
    const std::int32_t ablate_l0 = req.value("ablate_layer_start", 0);
    const std::int32_t ablate_l1 = req.value("ablate_layer_end", -1);
    const bool capture_trajectory = req.value("capture_token_trajectory", false);

    const std::int32_t n_embd = llama_model_n_embd(model);
    const std::int32_t n_layers = llama_model_n_layer(model);
    const std::int32_t n_ctx = static_cast<std::int32_t>(llama_n_ctx(ctx));
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const std::int32_t traj_layer = std::clamp<std::int32_t>(
        req.value("trajectory_layer", n_layers / 2), 0, n_layers - 1);

    if (!projector.is_ready()) {
        std::string perr;
        if (!projector.init(model, n_threads, &perr)) {
            return make_error_json("LmHeadProjector init failed: " + perr);
        }
    }

    std::vector<llama_token> tokens = tokenize_text(vocab, prompt, true, true);
    if (tokens.empty()) {
        tokens.push_back(llama_vocab_bos(vocab));
    }
    if (static_cast<std::int32_t>(tokens.size()) > n_ctx - 4) {
        tokens.resize(static_cast<std::size_t>(std::max(1, n_ctx - 4)));
    }

    struct TrackedTok {
        std::string text;
        llama_token id;
    };
    std::vector<TrackedTok> tracked;
    if (req.contains("tracked_tokens") && req["tracked_tokens"].is_array()) {
        for (const auto& jt : req["tracked_tokens"]) {
            if (!jt.is_string()) continue;
            const std::string ts = jt.get<std::string>();
            auto tks = tokenize_text(vocab, ts, false, true);
            if (!tks.empty()) {
                tracked.push_back({ts, tks[0]});
            }
        }
    }

    // Build combined per-layer steering delta (supports 0 .. n_layers-1 and overrides) and optional ablation.
    std::map<std::int32_t, std::vector<float>> steer_deltas;
    bool any_steering = false;
    if (apply_steering) {
        std::vector<SteeringOverride> overrides;
        if (req.contains("steering_overrides") && req["steering_overrides"].is_array()) {
            for (const auto& jo : req["steering_overrides"]) {
                if (!jo.is_object()) continue;
                SteeringOverride ov;
                ov.id = jo.value("id", std::string());
                ov.alpha = jo.value("alpha", 1.0f);
                ov.layer_start = jo.value("layer_start", -1);
                ov.layer_end = jo.value("layer_end", -1);
                overrides.push_back(std::move(ov));
            }
        }
        const auto vecs = steering_engine.list_vectors();
        for (const auto& v : vecs) {
            if (static_cast<std::int32_t>(v.n_embd) != n_embd) continue;
            float eff_alpha = v.alpha;
            std::int32_t eff_s = std::max<std::int32_t>(0, v.layer_start);
            std::int32_t eff_e = (v.layer_end >= 0) ? std::min<std::int32_t>(n_layers - 1, v.layer_end) : (n_layers - 1);
            bool use_v = v.enabled;
            for (const auto& ov : overrides) {
                if (ov.id == v.id || ov.id == v.name) {
                    use_v = true;
                    eff_alpha = ov.alpha;
                    if (ov.layer_start >= 0) eff_s = ov.layer_start;
                    if (ov.layer_end >= 0) eff_e = std::min<std::int32_t>(n_layers - 1, ov.layer_end);
                    break;
                }
            }
            if (!use_v || !std::isfinite(eff_alpha) || std::fabs(eff_alpha) < 1e-6f || eff_s > eff_e) continue;
            const bool rms_here = use_rms_scaling || v.use_rms_scaling;
            const float rho_here = req.contains("rho") ? rho : v.rho;
            for (std::int32_t il = eff_s; il <= eff_e; ++il) {
                auto it = v.directions.find(il);
                if (it == v.directions.end() || static_cast<std::int32_t>(it->second.size()) != n_embd) continue;
                float scale = eff_alpha;
                if (rms_here) {
                    auto rit = v.neutral_rms.find(il);
                    const float nrm = static_cast<float>(norm2_f32_d(it->second.data(), n_embd));
                    if (nrm <= 1e-8f) continue;
                    if (rit != v.neutral_rms.end() && std::isfinite(rit->second) && rit->second > 0.0f) {
                        scale = (eff_alpha * rho_here * rit->second) / nrm;
                    } else {
                        scale = (eff_alpha * rho_here) / nrm;
                    }
                } else if (v.normalize) {
                    const float nrm = static_cast<float>(norm2_f32_d(it->second.data(), n_embd));
                    if (nrm <= 1e-8f) continue;
                    scale /= nrm;
                }
                if (!std::isfinite(scale)) continue;
                auto& dst = steer_deltas[il];
                if (dst.empty()) dst.assign(n_embd, 0.0f);
                for (std::int32_t d = 0; d < n_embd; ++d) {
                    dst[d] += it->second[d] * scale;
                }
                any_steering = true;
            }
        }
    }

    SteeringHookPlan ablate_plan;
    if (!ablate_id.empty()) {
        if (const SteeringVectorData* av = steering_engine.find_vector(ablate_id)) {
            ablate_plan = build_hook_plan(*av, n_embd, n_layers, ablate_l0, ablate_l1, 1.0f, false, 0.30f, true);
        }
    }

    struct LensCapture {
        std::int32_t n_embd = 0;
        std::int32_t n_layers = 0;
        std::int32_t traj_layer = 0;
        bool capture_traj = false;
        const std::map<std::int32_t, std::vector<float>>* steer_deltas = nullptr;
        const SteeringHookPlan* ablate_plan = nullptr;
        std::map<std::int32_t, std::vector<float>> l_out;
        std::map<std::int32_t, std::vector<float>> ffn_inp;
        std::map<std::int32_t, std::vector<float>> ffn_out;
        std::vector<std::vector<float>> traj_rows;
    };

    auto lens_cb = [](ggml_tensor* t, bool ask, void* ud) -> bool {
        auto* cap = static_cast<LensCapture*>(ud);
        if (!t || !cap) return !ask;
        const char* tname = ggml_get_name(t);
        if (!tname) return !ask;
        const bool is_l_out = (std::strncmp(tname, "l_out-", 6) == 0);
        const bool is_ffn_inp = (std::strncmp(tname, "ffn_inp-", 8) == 0);
        const bool is_ffn_out = (std::strncmp(tname, "ffn_out-", 8) == 0);
        if (ask) return is_l_out || is_ffn_inp || is_ffn_out;
        if (t->type != GGML_TYPE_F32 || t->ne[0] != cap->n_embd || t->ne[1] < 1) return true;

        const std::size_t n_e = static_cast<std::size_t>(cap->n_embd);
        const std::size_t n_tok = static_cast<std::size_t>(t->ne[1]);
        if (is_l_out) {
            std::int32_t il = -1;
            if (!parse_layer_idx(tname + 6, il)) return true;
            std::vector<float> buf(n_e * n_tok);
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
            bool modified = false;
            if (cap->steer_deltas) {
                auto sit = cap->steer_deltas->find(il);
                if (sit != cap->steer_deltas->end()) {
                    for (std::size_t tok = 0; tok < n_tok; ++tok) {
                        float* row = buf.data() + tok * n_e;
                        for (std::size_t d = 0; d < n_e; ++d) row[d] += sit->second[d];
                    }
                    modified = true;
                }
            }
            if (cap->ablate_plan && cap->ablate_plan->active) {
                auto ait = cap->ablate_plan->layer_vecs.find(il);
                if (ait != cap->ablate_plan->layer_vecs.end()) {
                    for (std::size_t tok = 0; tok < n_tok; ++tok) {
                        float* row = buf.data() + tok * n_e;
                        const double proj = dot_f32_d(row, ait->second.data(), n_e);
                        for (std::size_t d = 0; d < n_e; ++d) {
                            row[d] = static_cast<float>(static_cast<double>(row[d]) - proj * static_cast<double>(ait->second[d]));
                        }
                    }
                    modified = true;
                }
            }
            if (modified) {
                ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
            }
            const float* last_row = buf.data() + (n_tok - 1) * n_e;
            cap->l_out[il].assign(last_row, last_row + n_e);
            if (cap->capture_traj && il == cap->traj_layer) {
                for (std::size_t tok = 0; tok < n_tok; ++tok) {
                    const float* r = buf.data() + tok * n_e;
                    cap->traj_rows.emplace_back(r, r + n_e);
                }
            }
        } else if (is_ffn_inp || is_ffn_out) {
            std::int32_t il = -1;
            if (!parse_layer_idx(tname + 8, il)) return true;
            const std::size_t row_bytes = n_e * sizeof(float);
            const std::size_t off = (n_tok - 1) * row_bytes;
            std::vector<float> row(n_e);
            ggml_backend_tensor_get(t, row.data(), off, row_bytes);
            if (is_ffn_inp) cap->ffn_inp[il] = std::move(row);
            else cap->ffn_out[il] = std::move(row);
        }
        return true;
    };

    LensCapture cap;
    cap.n_embd = n_embd;
    cap.n_layers = n_layers;
    cap.traj_layer = traj_layer;
    cap.capture_traj = capture_trajectory;
    cap.steer_deltas = any_steering ? &steer_deltas : nullptr;
    cap.ablate_plan = ablate_plan.active ? &ablate_plan : nullptr;

    SteeringEngine::clear_from_context(ctx);
    llama_memory_clear(llama_get_memory(ctx), false);
    {
        DispatchGuard dg(dispatch, lens_cb, &cap);
        const std::int32_t chunk_sz = capture_trajectory ? 64 : 256;
        if (!decode_tokens_seq(ctx, tokens, 0, 0, capture_trajectory, chunk_sz)) {
            return make_error_json("llama_decode failed during probe_logit_lens");
        }
    }

    // Compute final-layer reference distribution for KL(p_final || p_layer).
    std::vector<float> final_logits, final_probs;
    const auto final_it = cap.l_out.find(n_layers - 1);
    if (final_it == cap.l_out.end()) {
        return make_error_json("failed to capture final layer l_out");
    }
    {
        std::string perr;
        if (!projector.project_to_logits(final_it->second, true, final_logits, &perr)) {
            return make_error_json("LmHeadProjector failed on final layer: " + perr);
        }
        float max_l = -std::numeric_limits<float>::infinity();
        for (float v : final_logits) if (v > max_l) max_l = v;
        double sum_exp = 0.0;
        for (float v : final_logits) sum_exp += std::exp(static_cast<double>(v - max_l));
        sum_exp = std::max(sum_exp, 1e-12);
        final_probs.resize(final_logits.size());
        for (std::size_t i = 0; i < final_logits.size(); ++i) {
            final_probs[i] = static_cast<float>(std::exp(static_cast<double>(final_logits[i] - max_l)) / sum_exp);
        }
    }

    const auto loaded_vecs = steering_engine.list_vectors();
    json layers_json = json::array();

    for (std::int32_t il = 0; il < n_layers; ++il) {
        if ((il % layer_stride != 0) && (il != n_layers - 1)) continue;
        auto lit = cap.l_out.find(il);
        if (lit == cap.l_out.end()) continue;

        std::vector<float> logits;
        std::string perr;
        if (!projector.project_to_logits(lit->second, true, logits, &perr)) {
            return make_error_json("LmHeadProjector failed at layer " + std::to_string(il) + ": " + perr);
        }

        float max_l = -std::numeric_limits<float>::infinity();
        for (float v : logits) if (v > max_l) max_l = v;
        double sum_exp = 0.0;
        for (float v : logits) sum_exp += std::exp(static_cast<double>(v - max_l));
        sum_exp = std::max(sum_exp, 1e-12);
        const double lse = static_cast<double>(max_l) + std::log(sum_exp);

        double entropy = 0.0;
        double kl_to_final = 0.0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            const double log_p = static_cast<double>(logits[i]) - lse;
            const double p = std::exp(log_p);
            if (p > 1e-12) entropy -= p * log_p;
            if (i < final_probs.size() && final_probs[i] > 1e-12f) {
                const double fp = static_cast<double>(final_probs[i]);
                kl_to_final += fp * (std::log(fp) - log_p);
            }
        }

        std::vector<LmHeadProjector::TokenLogitEntry> promoted, suppressed;
        LmHeadProjector::top_k_tokens(logits, vocab, top_k, false, promoted, suppressed);

        json top_arr = json::array();
        for (const auto& e : promoted) {
            top_arr.push_back({
                {"token_id", e.token_id},
                {"token", e.token},
                {"logit", e.logit},
                {"prob", e.prob}
            });
        }

        json tracked_map = json::object();
        for (const auto& tk : tracked) {
            if (tk.id >= 0 && static_cast<std::size_t>(tk.id) < logits.size()) {
                tracked_map[tk.text] = static_cast<float>(static_cast<double>(logits[tk.id]) - lse);
            }
        }

        json vcos = json::object();
        for (const auto& sv : loaded_vecs) {
            auto vit = sv.directions.find(il);
            if (vit != sv.directions.end() && vit->second.size() == lit->second.size()) {
                vcos[sv.name] = cosine_f32(lit->second, vit->second);
            }
        }

        const float res_norm = static_cast<float>(norm2_f32_d(lit->second.data(), n_embd));
        const float mlp_in_norm = cap.ffn_inp.count(il)
            ? static_cast<float>(norm2_f32_d(cap.ffn_inp[il].data(), n_embd)) : 0.0f;
        const float mlp_out_norm = cap.ffn_out.count(il)
            ? static_cast<float>(norm2_f32_d(cap.ffn_out[il].data(), n_embd)) : 0.0f;

        layers_json.push_back({
            {"layer", il},
            {"residual_norm", res_norm},
            {"mlp_in_norm", mlp_in_norm},
            {"mlp_out_norm", mlp_out_norm},
            {"cos_to_final", cosine_f32(lit->second, final_it->second)},
            {"entropy_nats", static_cast<float>(std::max(0.0, entropy))},
            {"kl_to_final", static_cast<float>(std::max(0.0, kl_to_final))},
            {"top_tokens", std::move(top_arr)},
            {"tracked_logprobs", std::move(tracked_map)},
            {"vector_cosines", std::move(vcos)}
        });
    }

    json traj_json = json::array();
    if (capture_trajectory && !cap.traj_rows.empty()) {
        const std::size_t n_traj = std::min(tokens.size(), cap.traj_rows.size());
        for (std::size_t t = 0; t < n_traj; ++t) {
            json vproj = json::object();
            json vcos = json::object();
            for (const auto& sv : loaded_vecs) {
                auto vit = sv.directions.find(traj_layer);
                if (vit != sv.directions.end() && vit->second.size() == cap.traj_rows[t].size()) {
                    const auto u = unit_copy(vit->second);
                    vproj[sv.name] = static_cast<float>(dot_f32_d(cap.traj_rows[t].data(), u.data(), n_embd));
                    vcos[sv.name] = cosine_f32(cap.traj_rows[t], u);
                }
            }
            traj_json.push_back({
                {"token_index", static_cast<int>(t)},
                {"token_id", tokens[t]},
                {"token", token_piece_str(vocab, tokens[t])},
                {"vector_projections", std::move(vproj)},
                {"vector_cosines", std::move(vcos)}
            });
        }
    }

    json res;
    res["ok"] = true;
    res["prompt_tokens"] = static_cast<int>(tokens.size());
    res["n_layers"] = n_layers;
    res["n_embd"] = n_embd;
    res["steering_applied"] = any_steering || ablate_plan.active;
    res["layers"] = std::move(layers_json);
    if (capture_trajectory) {
        res["trajectory_layer"] = traj_layer;
        res["token_trajectory"] = std::move(traj_json);
    }
    res["latency_ms"] = elapsed_ms(t0);
    return safe_dump(res);
#endif
}

// ===========================================================================
// 3.6 analyze_vector_geometry
// ===========================================================================

std::string InterpLab::analyze_vector_geometry(const llama_model* model,
                                               SteeringEngine& steering_engine,
                                               LmHeadProjector& projector,
                                               std::uint32_t n_threads,
                                               const std::string& req_json) {
    const auto t0 = std::chrono::steady_clock::now();
    const json req = json::parse(req_json, nullptr, false);
    if (req.is_discarded() || !req.is_object()) {
        return make_error_json("invalid JSON request");
    }

    json res;
    res["ok"] = true;

    // 1) Pairwise cosine matrix across vector_ids (at requested layer + mean over shared layers).
    if (req.contains("vector_ids") && req["vector_ids"].is_array() && !req["vector_ids"].empty()) {
        std::vector<const SteeringVectorData*> vecs;
        std::vector<std::string> names;
        std::uint32_t max_layers = 0;
        for (const auto& jid : req["vector_ids"]) {
            if (!jid.is_string()) continue;
            const auto* v = steering_engine.find_vector(jid.get<std::string>());
            if (!v) return make_error_json("vector not found: " + jid.get<std::string>());
            vecs.push_back(v);
            names.push_back(v->id);
            max_layers = std::max(max_layers, v->n_layers);
        }
        std::int32_t layer = req.value("layer", -1);
        if (layer < 0) layer = static_cast<std::int32_t>(max_layers / 2);

        json layer_mat = json::array();
        json mean_mat = json::array();
        for (std::size_t i = 0; i < vecs.size(); ++i) {
            json lrow = json::array();
            json mrow = json::array();
            for (std::size_t j = 0; j < vecs.size(); ++j) {
                float lc = 0.0f;
                auto it_i = vecs[i]->directions.find(layer);
                auto it_j = vecs[j]->directions.find(layer);
                if (it_i != vecs[i]->directions.end() && it_j != vecs[j]->directions.end()) {
                    lc = cosine_f32(it_i->second, it_j->second);
                }
                lrow.push_back(lc);

                double sum = 0.0;
                int shared = 0;
                for (const auto& kv : vecs[i]->directions) {
                    auto oit = vecs[j]->directions.find(kv.first);
                    if (oit != vecs[j]->directions.end()) {
                        sum += cosine_f32(kv.second, oit->second);
                        ++shared;
                    }
                }
                mrow.push_back(shared > 0 ? static_cast<float>(sum / shared) : 0.0f);
            }
            layer_mat.push_back(std::move(lrow));
            mean_mat.push_back(std::move(mrow));
        }
        res["pairwise"] = {
            {"vector_ids", names},
            {"layer", layer},
            {"layer_cosine_matrix", std::move(layer_mat)},
            {"mean_cosine_matrix", std::move(mean_mat)}
        };
    }

    // 2) Inter-layer cosine matrix for a single vector.
    if (req.contains("inter_layer_vector_id") && req["inter_layer_vector_id"].is_string()) {
        const std::string vid = req["inter_layer_vector_id"].get<std::string>();
        const SteeringVectorData* v = steering_engine.find_vector(vid);
        if (!v) return make_error_json("inter_layer_vector_id not found: " + vid);

        std::vector<std::int32_t> ls;
        for (const auto& kv : v->directions) ls.push_back(kv.first);
        json mat = json::array();
        for (std::int32_t la : ls) {
            json row = json::array();
            for (std::int32_t lb : ls) {
                row.push_back(cosine_f32(v->directions.at(la), v->directions.at(lb)));
            }
            mat.push_back(std::move(row));
        }
        res["inter_layer"] = {
            {"vector_id", v->id},
            {"layers", ls},
            {"cosine_matrix", std::move(mat)}
        };
    }

    // 3) Unembed / Vocab Lens projection of +v_hat and -v_hat.
    if (req.contains("unembed_vector_ids") && req["unembed_vector_ids"].is_array() && !req["unembed_vector_ids"].empty()) {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
        if (!model) return make_error_json("model required for unembed projection");
        if (!projector.is_ready()) {
            std::string perr;
            if (!projector.init(model, n_threads, &perr)) {
                return make_error_json("LmHeadProjector init failed: " + perr);
            }
        }
        const llama_vocab* vocab = llama_model_get_vocab(model);
        const int top_k = std::clamp(req.value("top_k", 10), 1, 32);
        std::vector<std::int32_t> layers;
        if (req.contains("unembed_layers") && req["unembed_layers"].is_array()) {
            for (const auto& jl : req["unembed_layers"]) {
                if (jl.is_number_integer()) layers.push_back(jl.get<std::int32_t>());
            }
        }
        if (layers.empty()) layers.push_back(llama_model_n_layer(model) / 2);

        json unembed_arr = json::array();
        for (const auto& jvid : req["unembed_vector_ids"]) {
            if (!jvid.is_string()) continue;
            const auto* v = steering_engine.find_vector(jvid.get<std::string>());
            if (!v) return make_error_json("unembed vector not found: " + jvid.get<std::string>());
            for (std::int32_t il : layers) {
                auto it = v->directions.find(il);
                if (it == v->directions.end()) continue;
                const std::vector<float> u = unit_copy(it->second);
                auto run_mode = [&](bool use_norm) -> json {
                    std::vector<float> logits;
                    std::string perr;
                    if (!projector.project_to_logits(u, use_norm, logits, &perr)) {
                        return {{"error", perr}};
                    }
                    std::vector<LmHeadProjector::TokenLogitEntry> prom, supp;
                    LmHeadProjector::top_k_tokens(logits, vocab, top_k, true, prom, supp);
                    auto to_j = [](const std::vector<LmHeadProjector::TokenLogitEntry>& lst) {
                        json a = json::array();
                        for (const auto& e : lst) {
                            a.push_back({{"token_id", e.token_id}, {"token", e.token}, {"logit", e.logit}, {"prob", e.prob}});
                        }
                        return a;
                    };
                    return {{"promoted", to_j(prom)}, {"suppressed", to_j(supp)}};
                };
                unembed_arr.push_back({
                    {"vector_id", v->id},
                    {"layer", il},
                    {"without_rms_norm", run_mode(false)},
                    {"with_rms_norm", run_mode(true)}
                });
            }
        }
        res["unembed"] = std::move(unembed_arr);
#else
        (void)model; (void)projector; (void)n_threads;
        return make_error_json("llama.cpp backend not enabled for unembed projection");
#endif
    }

    // 4) Gram-Schmidt orthogonalization.
    if (req.contains("orthogonalize") && req["orthogonalize"].is_object()) {
        const auto& jo = req["orthogonalize"];
        const std::string target_id = jo.value("target_id", std::string());
        const SteeringVectorData* target = steering_engine.find_vector(target_id);
        if (!target) return make_error_json("orthogonalize target_id not found: " + target_id);

        std::vector<const SteeringVectorData*> removes;
        if (jo.contains("remove_ids") && jo["remove_ids"].is_array()) {
            for (const auto& jr : jo["remove_ids"]) {
                if (!jr.is_string()) continue;
                const auto* rv = steering_engine.find_vector(jr.get<std::string>());
                if (!rv) return make_error_json("orthogonalize remove_id not found: " + jr.get<std::string>());
                removes.push_back(rv);
            }
        }

        SteeringVectorData orth = *target;
        orth.id.clear();
        orth.name = jo.value("output_name", target->name + "_orth");
        orth.path = jo.value("output_path", std::string());
        orth.method = "gram_schmidt";
        const bool auto_load = jo.value("auto_load", true);

        json retention_json = json::object();
        for (auto& kv : orth.directions) {
            const std::int32_t il = kv.first;
            std::vector<std::vector<float>> basis;
            for (const auto* rv : removes) {
                auto rit = rv->directions.find(il);
                if (rit == rv->directions.end() || rit->second.size() != kv.second.size()) continue;
                std::vector<float> u = project_out_basis(rit->second, basis);
                const double nrm = norm2_f32_d(u.data(), u.size());
                if (nrm > 1e-8) {
                    const float inv = static_cast<float>(1.0 / nrm);
                    for (float& x : u) x *= inv;
                    basis.push_back(std::move(u));
                }
            }
            const double orig_n = norm2_f32_d(kv.second.data(), kv.second.size());
            std::vector<float> proj = project_out_basis(kv.second, basis);
            const double new_n = norm2_f32_d(proj.data(), proj.size());
            const float retention = (orig_n > 1e-12) ? static_cast<float>(new_n / orig_n) : 0.0f;
            retention_json[std::to_string(il)] = retention;
            kv.second = orth.normalize ? unit_copy(proj) : std::move(proj);
        }

        std::string save_err;
        if (!orth.path.empty() && !SteeringEngine::save_gguf_cvec(orth, orth.path, &save_err)) {
            return make_error_json("failed to save orthogonalized GGUF: " + save_err);
        }
        std::string assigned_id;
        if (auto_load) {
            assigned_id = steering_engine.register_vector(orth);
        }
        res["orthogonalized"] = {
            {"id", assigned_id},
            {"name", orth.name},
            {"output_path", orth.path},
            {"norm_retention", std::move(retention_json)}
        };
    }

    res["latency_ms"] = elapsed_ms(t0);
    return safe_dump(res);
}

// ===========================================================================
// 3.7 calibrate_dose
// ===========================================================================

std::string InterpLab::calibrate_dose(llama_context* ctx,
                                      InterpEvalDispatch* dispatch,
                                      const llama_model* model,
                                      SteeringEngine& steering_engine,
                                      const std::string& req_json) {
    const auto t0 = std::chrono::steady_clock::now();
    const json req = json::parse(req_json, nullptr, false);
    if (req.is_discarded() || !req.is_object()) {
        return make_error_json("invalid JSON request");
    }

#ifndef NOTEDREAM_ENABLE_LLAMA_CPP
    (void)ctx; (void)dispatch; (void)model; (void)steering_engine;
    return make_error_json("llama.cpp backend not enabled in host build");
#else
    if (!ctx || !model || !dispatch) {
        return make_error_json("no primary model or interpretability context loaded");
    }

    const std::string vector_id = req.value("vector_id", std::string());
    const SteeringVectorData* target_vec = steering_engine.find_vector(vector_id);
    if (!target_vec) {
        return make_error_json("steering vector not found: " + vector_id);
    }

    const std::int32_t n_embd = llama_model_n_embd(model);
    const std::int32_t n_layers = llama_model_n_layer(model);
    const std::int32_t n_ctx = static_cast<std::int32_t>(llama_n_ctx(ctx));
    const llama_vocab* vocab = llama_model_get_vocab(model);

    const std::int32_t layer_start = std::max<std::int32_t>(0, req.value("layer_start", target_vec->layer_start));
    std::int32_t layer_end = req.value("layer_end", target_vec->layer_end);
    if (layer_end < 0 || layer_end >= n_layers) layer_end = n_layers - 1;
    const int max_tokens = std::clamp(req.value("max_tokens", 56), 8, 128);
    const std::uint64_t seed = req.value("seed", static_cast<std::uint64_t>(42));
    const float coherence_threshold = req.value("coherence_threshold", 0.80f);
    const float arrival_t_threshold = req.value("arrival_t_threshold", 2.0f);

    std::vector<float> candidate_rhos;
    if (req.contains("candidate_rhos") && req["candidate_rhos"].is_array()) {
        for (const auto& jr : req["candidate_rhos"]) {
            if (jr.is_number()) candidate_rhos.push_back(jr.get<float>());
        }
    }
    if (candidate_rhos.empty()) candidate_rhos = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};

    std::vector<std::string> prompts;
    if (req.contains("prompts") && req["prompts"].is_array()) {
        for (const auto& jp : req["prompts"]) {
            if (jp.is_string() && !jp.get<std::string>().empty()) {
                prompts.push_back(jp.get<std::string>());
            }
        }
    }
    if (prompts.empty()) {
        return make_error_json("prompts must be a non-empty array");
    }

    // Pre-tokenize prompts and precompute unit target vectors for [layer_start .. layer_end].
    std::vector<std::vector<llama_token>> prompt_toks;
    for (const auto& p : prompts) {
        auto tks = tokenize_text(vocab, p, true, true);
        if (tks.empty()) {
            const llama_token bos = llama_vocab_bos(vocab);
            if (bos != LLAMA_TOKEN_NULL) tks.push_back(bos);
        }
        if (tks.empty()) continue;
        if (static_cast<std::int32_t>(tks.size()) + max_tokens + 8 >= n_ctx) {
            return make_error_json("prompt + max_tokens exceeds interpretability n_ctx");
        }
        prompt_toks.push_back(std::move(tks));
    }
    if (prompt_toks.empty()) {
        return make_error_json("prompts tokenized to empty sequences");
    }

    std::map<std::int32_t, std::vector<float>> unit_dirs;
    for (std::int32_t il = layer_start; il <= layer_end; ++il) {
        auto it = target_vec->directions.find(il);
        if (it != target_vec->directions.end() && static_cast<std::int32_t>(it->second.size()) == n_embd) {
            unit_dirs[il] = unit_copy(it->second);
        }
    }
    if (unit_dirs.empty()) {
        return make_error_json("target vector has no directions in requested layer range");
    }

    struct CalibSteerHook {
        const SteeringHookPlan* plan = nullptr;
    };
    auto steer_cb = [](ggml_tensor* t, bool ask, void* ud) -> bool {
        auto* h = static_cast<CalibSteerHook*>(ud);
        if (!t || !h || !h->plan || !h->plan->active) return !ask;
        const char* tname = ggml_get_name(t);
        if (!tname || std::strncmp(tname, "l_out-", 6) != 0) return !ask;
        std::int32_t il = -1;
        if (!parse_layer_idx(tname + 6, il) || !h->plan->layer_vecs.count(il)) return !ask;
        if (ask) return true;
        apply_hook_to_tensor(t, *h->plan, il);
        return true;
    };

    struct ProjCapture {
        std::int32_t n_embd = 0;
        const std::map<std::int32_t, std::vector<float>>* unit_dirs = nullptr;
        std::map<std::int32_t, double> sum_proj;
        std::map<std::int32_t, std::size_t> tok_cnt;
    };
    auto proj_cb = [](ggml_tensor* t, bool ask, void* ud) -> bool {
        auto* cap = static_cast<ProjCapture*>(ud);
        if (!t || !cap || !cap->unit_dirs) return !ask;
        const char* tname = ggml_get_name(t);
        if (!tname || std::strncmp(tname, "l_out-", 6) != 0) return !ask;
        std::int32_t il = -1;
        if (!parse_layer_idx(tname + 6, il) || !cap->unit_dirs->count(il)) return !ask;
        if (ask) return true;
        if (t->type != GGML_TYPE_F32 || t->ne[0] != cap->n_embd || t->ne[1] < 1) return true;

        const std::size_t n_e = static_cast<std::size_t>(cap->n_embd);
        const std::size_t n_tok = static_cast<std::size_t>(t->ne[1]);
        std::vector<float> buf(n_e * n_tok);
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        const float* u = cap->unit_dirs->at(il).data();
        double& sum = cap->sum_proj[il];
        for (std::size_t tok = 0; tok < n_tok; ++tok) {
            sum += dot_f32_d(buf.data() + tok * n_e, u, n_e);
        }
        cap->tok_cnt[il] += n_tok;
        return true;
    };

    auto eval_batch_condition = [&](float dose, float rho_val,
                                    std::vector<float>& projections_out,
                                    float& coherence_rate_out) -> bool {
        projections_out.clear();
        coherence_rate_out = 0.0f;
        SteeringHookPlan plan = build_hook_plan(
            *target_vec, n_embd, n_layers, layer_start, layer_end,
            dose, true, rho_val, false);
        int coherent_count = 0;

        for (std::size_t pi = 0; pi < prompt_toks.size(); ++pi) {
            SteeringEngine::clear_from_context(ctx);
            llama_memory_clear(llama_get_memory(ctx), false);

            std::string generated_text;
            std::vector<llama_token> gen_toks;
            {
                CalibSteerHook sh{plan.active ? &plan : nullptr};
                DispatchGuard dg(dispatch, plan.active ? steer_cb : nullptr, plan.active ? &sh : nullptr);
                if (!decode_tokens_seq(ctx, prompt_toks[pi], 0, 0, false, 256)) return false;

                llama_sampler_chain_params sp = llama_sampler_chain_default_params();
                llama_sampler* sampler = llama_sampler_chain_init(sp);
                llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
                llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9f, 1));
                llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.7f));
                llama_sampler_chain_add(sampler, llama_sampler_init_dist(
                    static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(pi))));

                llama_pos gpos = static_cast<llama_pos>(prompt_toks[pi].size());
                for (int t = 0; t < max_tokens; ++t) {
                    const llama_token tok = llama_sampler_sample(sampler, ctx, -1);
                    if (llama_vocab_is_eog(vocab, tok)) break;
                    gen_toks.push_back(tok);
                    generated_text += token_piece_str(vocab, tok);
                    if (!decode_tokens_seq(ctx, {tok}, 0, gpos++, false, 1)) {
                        llama_sampler_free(sampler);
                        return false;
                    }
                }
                llama_sampler_free(sampler);
            }

            if (compute_coherence_metrics(generated_text).passed) {
                ++coherent_count;
            }

            // Re-encode generated continuation UNSTEERED and capture mean-pooled projection onto target_vec.
            if (gen_toks.empty()) {
                projections_out.push_back(0.0f);
                continue;
            }
            llama_memory_clear(llama_get_memory(ctx), false);
            ProjCapture pcap;
            pcap.n_embd = n_embd;
            pcap.unit_dirs = &unit_dirs;
            {
                DispatchGuard dg(dispatch, proj_cb, &pcap);
                if (!decode_tokens_seq(ctx, gen_toks, 0, 0, true, 64)) return false;
            }
            double avg_proj = 0.0;
            int layer_cnt = 0;
            for (const auto& kv : pcap.sum_proj) {
                const std::size_t cnt = pcap.tok_cnt[kv.first];
                if (cnt > 0) {
                    avg_proj += kv.second / static_cast<double>(cnt);
                    ++layer_cnt;
                }
            }
            projections_out.push_back(layer_cnt > 0 ? static_cast<float>(avg_proj / layer_cnt) : 0.0f);
        }
        coherence_rate_out = static_cast<float>(coherent_count) / static_cast<float>(prompt_toks.size());
        return true;
    };

    // Baseline d = 0 computed once.
    std::vector<float> base_projs;
    float base_coh = 0.0f;
    if (!eval_batch_condition(0.0f, 0.0f, base_projs, base_coh)) {
        return make_error_json("baseline dose calibration decode failed");
    }

    std::vector<float> sorted_rhos = candidate_rhos;
    std::sort(sorted_rhos.begin(), sorted_rhos.end());

    json candidates_json = json::array();
    float selected_both = -1.0f;
    float selected_coh = -1.0f;
    bool seen_any_coherent = (base_coh >= coherence_threshold);
    int consecutive_coh_failures = 0;

    for (float r : sorted_rhos) {
        std::vector<float> pos_projs, neg_projs;
        float coh_pos = 0.0f, coh_neg = 0.0f;
        if (!eval_batch_condition(1.0f, r, pos_projs, coh_pos) ||
            !eval_batch_condition(-1.0f, r, neg_projs, coh_neg)) {
            return make_error_json("steered dose calibration decode failed at rho=" + std::to_string(r));
        }

        const float t_pos_zero = compute_welch_t(pos_projs, base_projs);
        const float t_neg_zero = compute_welch_t(neg_projs, base_projs);
        const float t_pos_neg = compute_welch_t(pos_projs, neg_projs);

        const bool coh_pass = (coh_pos >= coherence_threshold) && (coh_neg >= coherence_threshold);
        const bool arrival_pass = (t_pos_zero >= arrival_t_threshold) &&
                                  (t_neg_zero <= -arrival_t_threshold) &&
                                  (t_pos_neg >= arrival_t_threshold);
        if (coh_pass) selected_coh = r;
        if (coh_pass && arrival_pass) selected_both = r;
        if (coh_pos >= coherence_threshold || coh_neg >= coherence_threshold) {
            seen_any_coherent = true;
        }

        const bool collapsed_below_half_base =
            (base_coh > 0.0f) && (coh_pos < 0.5f * base_coh) && (coh_neg < 0.5f * base_coh);
        const bool both_coh_failed =
            (coh_pos < coherence_threshold && coh_neg < coherence_threshold) || collapsed_below_half_base;
        if (both_coh_failed) {
            ++consecutive_coh_failures;
        } else {
            consecutive_coh_failures = 0;
        }

        candidates_json.push_back({
            {"rho", r},
            {"coherence_pos", coh_pos},
            {"coherence_neg", coh_neg},
            {"coherence_passed", coh_pass},
            {"t_pos_vs_zero", t_pos_zero},
            {"t_neg_vs_zero", t_neg_zero},
            {"t_pos_vs_neg", t_pos_neg},
            {"arrival_passed", arrival_pass}
        });

        if ((seen_any_coherent && consecutive_coh_failures >= 2) ||
            (coh_pos == 0.0f && coh_neg == 0.0f)) {
            break;
        }
    }

    const float selected_rho = (selected_both > 0.0f)
        ? selected_both
        : (selected_coh > 0.0f ? selected_coh : sorted_rhos.front());

    json res;
    res["ok"] = true;
    res["vector_id"] = target_vec->id;
    res["layer_start"] = layer_start;
    res["layer_end"] = layer_end;
    res["baseline_coherence"] = base_coh;
    res["selected_rho"] = selected_rho;
    res["passed_both_hurdles"] = (selected_both > 0.0f);
    res["candidates"] = std::move(candidates_json);
    res["latency_ms"] = elapsed_ms(t0);
    return safe_dump(res);
#endif
}

} // namespace notedream
