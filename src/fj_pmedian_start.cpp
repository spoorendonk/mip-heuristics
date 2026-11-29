// cuOpt's p-median start (#396; `cpu/starts/pmedian.cpp`
// `apply_pmedian_start`): recognise a p-median or p-center model, in its
// epigraph form (one continuous hub column bounding every assigned
// distance) or its chain form (each client's facilities in a chain of
// continuous columns that charge every closed one ahead of an open one),
// search open sets by random restarts and best-swap local search, and keep
// the best set's point only if it is feasible and better than a start the
// lane already kept (cuOpt's `try_commit_start`).  Deviations, for
// reproducibility or to read this model:
// - It stops at `pmedian_effort_cap`, polled where cuOpt reads its
//   `min(0.5 s, 0.1 x the lane's time left)` clock (each restart, each
//   descent step, each facility a swap removes).  As cuOpt's clock does,
//   the search runs until the cap and then keeps the best set; at the
//   deadline nothing is kept.
// - The restarts shuffle with an `Rng` of the slot's seed and
//   `kPmedianStream`, not the lane's PCG after its other draws.
// - Binaries are counted on the view's bounds (integer, exactly [0, 1]),
//   as cuOpt counts them on its climber's.  Only a propagating lane's
//   domains would differ from the model's, and lane 5 does not propagate.
// - The commit reads the view's bounds and rows to `feastol`
//   (`within_domains`, `count_violated_rows`), where cuOpt's
//   `try_commit_start` tests its bounds exactly and its rows to its
//   absolute tolerance; sums are plain where cuOpt's are compensated.
// Reading kept as written: the chain form's cost table charges a client
// served at position `p` of its chain the weights of its first `p` chain
// columns, one more than the model's recurrence sets to 1 for that
// position.  The table only ranks open sets, and the point committed is
// built from the recurrence, so its objective is the model's.

#include "fj_personas.h"
#include "heuristic_common.h"
#include "heuristic_context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace {

// The recognised model: `clients` rows of `width` facilities each, the
// table flat by client; `open_count` facilities open.
struct PmedianModel {
    HighsInt clients = 0;
    HighsInt width = 0;
    HighsInt open_count = 0;
    // Each (client, facility) pair's objective share and its distance; the
    // search serves a client from its nearest open facility by `dist`.
    std::vector<double> cost;
    std::vector<double> dist;
    // The hub's objective coefficient (epigraph), 0 for the chain form.
    double max_coef = 0.0;
    HighsInt hub = -1;
    // The facility columns, by facility index.
    std::vector<HighsInt> facilities;
    // Epigraph: each pair's assignment column.
    std::vector<HighsInt> assign;
    // Epigraph: a facility column at 1 is open; chain: at 1 it is closed.
    bool open_when_one = true;
    // Chain: client `c`'s facility order is
    // `chain_order[order_start[c]..order_start[c + 1])` and its chain
    // columns `chain_z[z_start[c]..z_start[c + 1])`, one fewer.
    std::vector<HighsInt> order_start;
    std::vector<HighsInt> chain_order;
    std::vector<HighsInt> z_start;
    std::vector<HighsInt> chain_z;
};

bool is_binary_column(const ProblemView& p, HighsInt v) {
    return is_integer(*p.integrality, v) && (*p.col_lower)[v] == 0.0 && (*p.col_upper)[v] == 1.0;
}

bool upper_zero_row(const ProblemView& p, HighsInt row) {
    return (*p.row_lower)[row] == -kHighsInf && (*p.row_upper)[row] == 0.0;
}

// The epigraph form's columns: every column binary but one continuous hub
// with a finite lower bound >= 0 and positive cost, every cost finite and
// >= 0.  The hub, or -1.
HighsInt epigraph_hub(const ProblemView& p, HighsInt n_binary, StartBudget& budget) {
    const HighsInt n = p.ncol;
    if (n_binary != n - 1) {
        return -1;
    }
    budget.charge(static_cast<size_t>(n));
    const std::vector<double>& cost = *p.col_cost;
    HighsInt hub = -1;
    for (HighsInt v = 0; v < n; ++v) {
        const double lower = (*p.col_lower)[v];
        if (!is_integer(*p.integrality, v)) {
            if (hub >= 0 || lower < 0 || !std::isfinite(lower) || cost[v] <= 0) {
                return -1;
            }
            hub = v;
        } else if (!is_binary_column(p, v)) {
            return -1;
        }
        if (!std::isfinite(cost[v]) || cost[v] < 0) {
            return -1;
        }
    }
    return hub;
}

// What the epigraph form's rows say of each column.
struct EpigraphRows {
    std::vector<HighsInt> controller;  // an assignment's facility column
    std::vector<HighsInt> group;       // its client, -2 a facility, -1 none
    std::vector<double> radius;        // its distance to the hub
    std::vector<HighsInt> facilities;
    HighsInt groups = 0;
    HighsInt open_count = 0;
};

// The rows: `sum x = 1` per client, one `sum y = K` (K > 1), `x - y <= 0`
// per assignment, `d x - c h <= 0` bounding the hub, and `-c h <= 0`.  A
// row-shape recogniser, cuOpt's tests in its order: a flat run of
// rejections, which splitting would only scatter.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool read_epigraph_rows(const ProblemView& p, HighsInt hub, EpigraphRows& r, StartBudget& budget) {
    const HighsInt n = p.ncol;
    const std::vector<HighsInt>& start = *p.ar_start;
    const std::vector<HighsInt>& index = *p.ar_index;
    const std::vector<double>& value = *p.ar_value;
    budget.charge(p.nnz + static_cast<size_t>(p.nrow));
    r.controller.assign(static_cast<size_t>(n), -1);
    r.group.assign(static_cast<size_t>(n), -1);
    r.radius.assign(static_cast<size_t>(n), 0.0);
    for (HighsInt row = 0; row < p.nrow; ++row) {
        const HighsInt begin = start[row];
        const HighsInt end = start[row + 1];
        if (begin == end) {
            return false;
        }
        if ((*p.row_lower)[row] == (*p.row_upper)[row]) {
            const double rhs = (*p.row_lower)[row];
            if (!std::isfinite(rhs) || rhs < 1 || rhs != std::round(rhs) ||
                rhs >= static_cast<double>(end - begin) || (rhs > 1 && !r.facilities.empty())) {
                return false;
            }
            for (HighsInt q = begin; q < end; ++q) {
                const HighsInt v = index[q];
                if (v == hub || value[q] != 1 || r.group[v] != -1) {
                    return false;
                }
                r.group[v] = rhs == 1 ? r.groups : -2;
                if (rhs > 1) {
                    r.facilities.push_back(v);
                }
            }
            if (rhs == 1) {
                ++r.groups;
            } else {
                r.open_count = static_cast<HighsInt>(rhs);
            }
            continue;
        }
        if (!upper_zero_row(p, row)) {
            return false;
        }
        if (end - begin == 1 && index[begin] == hub && value[begin] < 0) {
            continue;
        }
        if (end - begin != 2) {
            return false;
        }
        const HighsInt positive = value[begin] > 0 ? begin : begin + 1;
        const HighsInt negative = positive == begin ? begin + 1 : begin;
        const HighsInt x = index[positive];
        const HighsInt y = index[negative];
        if (value[positive] <= 0 || value[negative] >= 0 || x == hub) {
            return false;
        }
        if (y == hub) {
            r.radius[x] = std::max(r.radius[x], -value[positive] / value[negative]);
        } else {
            if (value[positive] != -value[negative] || r.controller[x] >= 0) {
                return false;
            }
            r.controller[x] = y;
        }
    }
    return true;
}

// Every client has an assignment to every facility, and its costs are one
// weight times its distances (a zero distance costing nothing).
bool costs_follow_distances(const PmedianModel& m, size_t width) {
    for (size_t first = 0; first < m.assign.size(); first += width) {
        double weight = -1;
        for (size_t k = first; k < first + width; ++k) {
            if (m.assign[k] < 0 || (m.dist[k] == 0 && m.cost[k] != 0)) {
                return false;
            }
            if (m.dist[k] != 0) {
                const double ratio = m.cost[k] / m.dist[k];
                if (weight < 0) {
                    weight = ratio;
                }
                if (std::abs(ratio - weight) > kPmedianWeightTolerance * std::max(1.0, weight)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool recognise_epigraph(const ProblemView& p, HighsInt n_binary, PmedianModel& m,
                        StartBudget& budget) {
    const HighsInt hub = epigraph_hub(p, n_binary, budget);
    EpigraphRows r;
    if (hub < 0 || !read_epigraph_rows(p, hub, r, budget)) {
        return false;
    }
    const HighsInt n = p.ncol;
    const auto width = static_cast<HighsInt>(r.facilities.size());
    if (r.open_count < 2 || r.open_count >= width || r.groups < 2 ||
        int64_t{r.groups} * width > kPmedianMaxEntries) {
        return false;
    }
    const std::vector<double>& cost = *p.col_cost;
    std::vector<HighsInt> facility_of(static_cast<size_t>(n), -1);
    for (HighsInt j = 0; j < width; ++j) {
        const HighsInt v = r.facilities[j];
        if (r.controller[v] >= 0 || r.radius[v] != 0 || cost[v] != 0) {
            return false;
        }
        facility_of[v] = j;
    }
    const auto entries = static_cast<size_t>(r.groups) * static_cast<size_t>(width);
    budget.charge(entries + static_cast<size_t>(n));
    m.assign.assign(entries, -1);
    m.cost.assign(entries, 0.0);
    m.dist.assign(entries, 0.0);
    for (HighsInt v = 0; v < n; ++v) {
        if (v == hub || facility_of[v] >= 0) {
            continue;
        }
        if (r.group[v] < 0 || r.controller[v] < 0 || facility_of[r.controller[v]] < 0) {
            return false;
        }
        const size_t k = (static_cast<size_t>(r.group[v]) * static_cast<size_t>(width)) +
                         static_cast<size_t>(facility_of[r.controller[v]]);
        if (m.assign[k] >= 0 || !std::isfinite(r.radius[v])) {
            return false;
        }
        m.assign[k] = v;
        m.dist[k] = r.radius[v];
        m.cost[k] = cost[v];
    }
    if (!costs_follow_distances(m, static_cast<size_t>(width))) {
        return false;
    }
    m.clients = r.groups;
    m.width = width;
    m.open_count = r.open_count;
    m.max_coef = cost[hub];
    m.hub = hub;
    m.facilities = std::move(r.facilities);
    m.open_when_one = true;
    return true;
}

// What the chain form's rows say of each column.
struct ChainRows {
    std::vector<HighsInt> succ_z;  // the chain column a chain row leads to
    std::vector<HighsInt> succ_b;  // that row's facility
    std::vector<HighsInt> head_a;  // a chain's first two facilities
    std::vector<HighsInt> head_b;
    std::vector<uint8_t> is_head;
    std::vector<uint8_t> has_predecessor;
};

// Every row but `card` is `a + b - z <= 1`: two facilities into a head
// column, or a facility and a chain column into the next.  A row-shape
// recogniser, as `read_epigraph_rows` is.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool read_chain_rows(const ProblemView& p, HighsInt card, const std::vector<HighsInt>& facility_of,
                     ChainRows& r, StartBudget& budget) {
    const auto n = static_cast<size_t>(p.ncol);
    const std::vector<HighsInt>& start = *p.ar_start;
    const std::vector<HighsInt>& index = *p.ar_index;
    const std::vector<double>& value = *p.ar_value;
    const std::vector<HighsVarType>& integrality = *p.integrality;
    budget.charge(p.nnz + static_cast<size_t>(p.nrow));
    r.succ_z.assign(n, -1);
    r.succ_b.assign(n, -1);
    r.head_a.assign(n, -1);
    r.head_b.assign(n, -1);
    r.is_head.assign(n, 0);
    r.has_predecessor.assign(n, 0);
    std::vector<uint8_t> is_target(n, 0);
    for (HighsInt row = 0; row < p.nrow; ++row) {
        if (row == card) {
            continue;
        }
        const HighsInt begin = start[row];
        const HighsInt end = start[row + 1];
        if (end - begin != 3 || (*p.row_lower)[row] != -kHighsInf || (*p.row_upper)[row] != 1) {
            return false;
        }
        HighsInt neg = -1;
        std::array<HighsInt, 2> pos = {-1, -1};
        size_t np = 0;
        for (HighsInt q = begin; q < end; ++q) {
            if (value[q] == -1) {
                if (neg >= 0) {
                    return false;
                }
                neg = index[q];
            } else if (value[q] == 1) {
                if (np == 2) {
                    return false;
                }
                pos[np++] = index[q];
            } else {
                return false;
            }
        }
        if (neg < 0 || np != 2 || is_integer(integrality, neg) || facility_of[neg] >= 0) {
            return false;
        }
        const bool b0 = facility_of[pos[0]] >= 0;
        const bool b1 = facility_of[pos[1]] >= 0;
        if (b0 && b1) {
            if (r.is_head[neg] != 0) {
                return false;
            }
            r.is_head[neg] = 1;
            r.head_a[neg] = pos[0];
            r.head_b[neg] = pos[1];
        } else if (b0 != b1) {
            const HighsInt b = b0 ? pos[0] : pos[1];
            const HighsInt z = b0 ? pos[1] : pos[0];
            if (is_integer(integrality, z) || r.succ_z[z] >= 0) {
                return false;
            }
            r.succ_z[z] = neg;
            r.succ_b[z] = b;
            r.has_predecessor[neg] = 1;
        } else {
            return false;
        }
        if (is_target[neg] != 0) {
            return false;
        }
        is_target[neg] = 1;
    }
    return true;
}

// The one equality row, `sum y = closed` over binaries, closing `closed`
// of its facilities; -1 if there is none, or more than one.
HighsInt chain_cardinality_row(const ProblemView& p, StartBudget& budget) {
    budget.charge(static_cast<size_t>(p.nrow));
    HighsInt card = -1;
    for (HighsInt row = 0; row < p.nrow; ++row) {
        if ((*p.row_lower)[row] != (*p.row_upper)[row]) {
            continue;
        }
        if (card >= 0) {
            return -1;
        }
        card = row;
    }
    return card;
}

// Walk each chain from its head; false unless every chain column lies on
// exactly one chain and every chain's order is facilities.
bool walk_chains(const ProblemView& p, const ChainRows& r, const std::vector<HighsInt>& facility_of,
                 PmedianModel& m, StartBudget& budget) {
    const HighsInt n = p.ncol;
    budget.charge(static_cast<size_t>(n));
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0);
    m.order_start.assign(1, 0);
    m.z_start.assign(1, 0);
    m.chain_order.clear();
    m.chain_z.clear();
    for (HighsInt z = 0; z < n; ++z) {
        if (r.is_head[z] == 0 || r.succ_z[z] == z || r.has_predecessor[z] != 0) {
            continue;
        }
        const size_t first_z = m.chain_z.size();
        m.chain_order.push_back(r.head_a[z]);
        m.chain_order.push_back(r.head_b[z]);
        m.chain_z.push_back(z);
        HighsInt cur = z;
        HighsInt guard = 0;
        while (r.succ_z[cur] >= 0) {
            m.chain_order.push_back(r.succ_b[cur]);
            cur = r.succ_z[cur];
            m.chain_z.push_back(cur);
            if (++guard > p.nrow) {
                return false;
            }
        }
        budget.charge(2 * (m.chain_z.size() - first_z));
        for (size_t t = first_z; t < m.chain_z.size(); ++t) {
            if (seen[m.chain_z[t]] != 0) {
                return false;
            }
            seen[m.chain_z[t]] = 1;
        }
        for (auto t = static_cast<size_t>(m.order_start.back()); t < m.chain_order.size(); ++t) {
            if (facility_of[m.chain_order[t]] < 0) {
                return false;
            }
        }
        m.order_start.push_back(static_cast<HighsInt>(m.chain_order.size()));
        m.z_start.push_back(static_cast<HighsInt>(m.chain_z.size()));
    }
    return true;
}

// Position `p` of a chain costs the weights of its first `p` chain columns
// (the reading recorded above); a facility off the chain costs more than
// any on it.  False on a weight that is not finite and >= 0.
bool chain_cost_table(const ProblemView& p, const std::vector<HighsInt>& facility_of, size_t width,
                      PmedianModel& m, StartBudget& budget) {
    const std::vector<double>& cost = *p.col_cost;
    const size_t clients = m.z_start.size() - 1;
    const size_t entries = clients * width;
    budget.charge(entries + m.chain_order.size());
    m.cost.assign(entries, static_cast<double>(width) + 1);
    for (size_t c = 0; c < clients; ++c) {
        const auto o0 = static_cast<size_t>(m.order_start[c]);
        const auto o1 = static_cast<size_t>(m.order_start[c + 1]);
        const auto z0 = static_cast<size_t>(m.z_start[c]);
        double run = 0;
        for (size_t pos = 0; pos < o1 - o0; ++pos) {
            if (pos > 0) {
                const double w = cost[m.chain_z[z0 + pos - 1]];
                if (!std::isfinite(w) || w < 0) {
                    return false;
                }
                run += w;
            }
            m.cost[(c * width) + static_cast<size_t>(facility_of[m.chain_order[o0 + pos]])] = run;
        }
    }
    return true;
}

bool recognise_chain(const ProblemView& p, HighsInt n_binary, PmedianModel& m,
                     StartBudget& budget) {
    const HighsInt n = p.ncol;
    if (n_binary == 0 || n_binary == n) {
        return false;
    }
    const HighsInt card = chain_cardinality_row(p, budget);
    if (card < 0) {
        return false;
    }
    const std::vector<HighsInt>& index = *p.ar_index;
    const std::vector<double>& value = *p.ar_value;
    std::vector<HighsInt> facilities;
    for (HighsInt q = (*p.ar_start)[card]; q < (*p.ar_start)[card + 1]; ++q) {
        const HighsInt v = index[q];
        if (!is_binary_column(p, v) || value[q] != 1) {
            return false;
        }
        facilities.push_back(v);
    }
    const auto width = static_cast<HighsInt>(facilities.size());
    const double closed = (*p.row_lower)[card];
    if (!std::isfinite(closed) || closed != std::round(closed) || closed <= 0 || closed >= width) {
        return false;
    }
    const HighsInt open_count = width - static_cast<HighsInt>(closed);
    if (open_count < 2 || open_count >= width) {
        return false;
    }
    std::vector<HighsInt> facility_of(static_cast<size_t>(n), -1);
    for (HighsInt j = 0; j < width; ++j) {
        facility_of[facilities[j]] = j;
    }
    ChainRows r;
    if (!read_chain_rows(p, card, facility_of, r, budget) ||
        !walk_chains(p, r, facility_of, m, budget)) {
        return false;
    }
    const auto clients = static_cast<HighsInt>(m.z_start.size() - 1);
    if (clients < 2 || int64_t{clients} * width > kPmedianMaxEntries ||
        static_cast<HighsInt>(m.chain_z.size()) + width != n) {
        return false;
    }
    if (!chain_cost_table(p, facility_of, static_cast<size_t>(width), m, budget)) {
        return false;
    }
    m.dist = m.cost;
    m.clients = clients;
    m.width = width;
    m.open_count = open_count;
    m.max_coef = 0;
    m.hub = -1;
    m.facilities = std::move(facilities);
    m.open_when_one = false;
    return true;
}

// The open set's value: each client served by its nearest open facility
// (`near`, `second` the runner-up), its cost summed, plus the hub's
// coefficient times the largest distance served.
double evaluate(const PmedianModel& m, const std::vector<HighsInt>& open_set,
                std::vector<HighsInt>& near, std::vector<HighsInt>& second) {
    const auto width = static_cast<size_t>(m.width);
    double total = 0;
    double maximum = 0;
    const auto clients = static_cast<size_t>(m.clients);
    for (size_t g = 0; g < clients; ++g) {
        const size_t base = g * width;
        HighsInt f1 = -1;
        HighsInt f2 = -1;
        for (const HighsInt f : open_set) {
            if (f1 < 0 || m.dist[base + f] < m.dist[base + f1]) {
                f2 = f1;
                f1 = f;
            } else if (f2 < 0 || m.dist[base + f] < m.dist[base + f2]) {
                f2 = f;
            }
        }
        near[g] = f1;
        second[g] = f2;
        total += m.cost[base + f1];
        maximum = std::max(maximum, m.dist[base + f1]);
    }
    return total + (m.max_coef * maximum);
}

// The value of the open set with `r` swapped for closed `f`.
double swap_value(const PmedianModel& m, HighsInt r, HighsInt f, const std::vector<HighsInt>& near,
                  const std::vector<HighsInt>& second) {
    const auto width = static_cast<size_t>(m.width);
    double total = 0;
    double maximum = 0;
    const auto clients = static_cast<size_t>(m.clients);
    for (size_t g = 0; g < clients; ++g) {
        const size_t base = g * width;
        HighsInt pick = near[g] == r ? second[g] : near[g];
        if (m.dist[base + f] < m.dist[base + pick]) {
            pick = f;
        }
        total += m.cost[base + pick];
        maximum = std::max(maximum, m.dist[base + pick]);
    }
    return total + (m.max_coef * maximum);
}

// A swap: the open set's member `remove` (an index into it) for closed
// facility `insert`.
struct Swap {
    HighsInt remove = -1;
    HighsInt insert = -1;
};

// The swap that improves on `current` most, by more than `kPmedianSwapGain`
// (`remove` -1 if none); the scan stops at the next member once `stopped`.
Swap best_swap(const PmedianModel& m, const std::vector<HighsInt>& open_set,
               const std::vector<uint8_t>& is_open, const std::vector<HighsInt>& near,
               const std::vector<HighsInt>& second, double current, StartBudget& budget,
               const auto& stopped) {
    double trial_best = current;
    Swap swap;
    for (HighsInt i = 0; i < m.open_count; ++i) {
        if (stopped()) {
            break;
        }
        for (HighsInt f = 0; f < m.width; ++f) {
            if (is_open[f] != 0) {
                continue;
            }
            budget.charge(static_cast<size_t>(m.clients));
            const double trial = swap_value(m, open_set[i], f, near, second);
            if (trial < trial_best - kPmedianSwapGain) {
                trial_best = trial;
                swap = {.remove = i, .insert = f};
            }
        }
    }
    return swap;
}

// Random restarts, each a best-swap descent from a random `K`-subset, until
// `stopped`; the best open set seen.
std::vector<HighsInt> search_open_sets(const PmedianModel& m, Rng& rng, StartBudget& budget,
                                       const auto& stopped) {
    const auto width = static_cast<size_t>(m.width);
    const auto open_count = static_cast<size_t>(m.open_count);
    std::vector<HighsInt> order(width);
    std::ranges::iota(order, 0);
    std::vector<HighsInt> open_set(open_count);
    std::vector<HighsInt> near(static_cast<size_t>(m.clients));
    std::vector<HighsInt> second(static_cast<size_t>(m.clients));
    std::vector<uint8_t> is_open(width, 0);
    double best_objective = std::numeric_limits<double>::infinity();
    std::vector<HighsInt> best_set;
    while (!stopped()) {
        // Fisher-Yates, as cuOpt's `rng.shuffle`.
        budget.charge(2 * width);
        for (size_t i = width - 1; i > 0; --i) {
            std::swap(order[i], order[static_cast<size_t>(rng() % (i + 1))]);
        }
        std::ranges::copy_n(order.begin(), m.open_count, open_set.begin());
        std::ranges::fill(is_open, 0);
        for (const HighsInt f : open_set) {
            is_open[f] = 1;
        }
        while (!stopped()) {
            budget.charge(static_cast<size_t>(m.clients) * open_count);
            const double current = evaluate(m, open_set, near, second);
            if (current < best_objective) {
                best_objective = current;
                best_set = open_set;
            }
            const Swap swap =
                best_swap(m, open_set, is_open, near, second, current, budget, stopped);
            if (swap.remove < 0) {
                break;
            }
            is_open[open_set[swap.remove]] = 0;
            is_open[swap.insert] = 1;
            open_set[swap.remove] = swap.insert;
        }
    }
    return best_set;
}

// The model's point for open set `best_set`.
std::vector<double> build_point(const ProblemView& p, const PmedianModel& m,
                                const std::vector<HighsInt>& best_set, StartBudget& budget) {
    const auto width = static_cast<size_t>(m.width);
    budget.charge(static_cast<size_t>(p.ncol) + (static_cast<size_t>(m.clients) * best_set.size()));
    std::vector<double> x(static_cast<size_t>(p.ncol), 0.0);
    std::vector<uint8_t> chosen(width, 0);
    for (const HighsInt f : best_set) {
        chosen[f] = 1;
    }
    for (size_t j = 0; j < width; ++j) {
        x[m.facilities[j]] = (chosen[j] != 0) == m.open_when_one ? 1.0 : 0.0;
    }
    if (m.open_when_one) {
        double maximum = (*p.col_lower)[m.hub];
        const auto clients = static_cast<size_t>(m.clients);
        for (size_t g = 0; g < clients; ++g) {
            const size_t base = g * width;
            HighsInt pick = -1;
            for (const HighsInt f : best_set) {
                if (pick < 0 || m.dist[base + f] < m.dist[base + pick]) {
                    pick = f;
                }
            }
            x[m.assign[base + pick]] = 1.0;
            maximum = std::max(maximum, m.dist[base + pick]);
        }
        x[m.hub] = std::nextafter(maximum, std::numeric_limits<double>::infinity());
        return x;
    }
    // Each chain column is 1 exactly when its facility and every one ahead
    // of it are closed.
    for (size_t c = 0; c + 1 < m.z_start.size(); ++c) {
        const HighsInt* o = &m.chain_order[m.order_start[c]];
        const HighsInt* z = &m.chain_z[m.z_start[c]];
        const auto length = static_cast<size_t>(m.z_start[c + 1] - m.z_start[c]);
        double run = std::max(0.0, x[o[0]] + x[o[1]] - 1.0);
        x[z[0]] = run;
        for (size_t t = 1; t < length; ++t) {
            run = std::max(0.0, x[o[t + 1]] + run - 1.0);
            x[z[t]] = run;
        }
    }
    return x;
}

}  // namespace

HighsInt count_binaries(const ProblemView& problem, StartBudget& budget) {
    budget.charge(static_cast<size_t>(problem.ncol));
    HighsInt count = 0;
    for (HighsInt v = 0; v < problem.ncol; ++v) {
        count += is_binary_column(problem, v) ? 1 : 0;
    }
    return count;
}

size_t pmedian_effort_cap(const StartBudget& budget) {
    return std::min(kPmedianEffortCap, budget.lane_left() / kPmedianLaneShareDen);
}

Rng pmedian_rng(uint32_t seed) {
    return Rng((kPmedianStream << 32) | seed);
}

bool pmedian_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                   StartBudget& budget, double beat) {
    const size_t cap = pmedian_effort_cap(budget);
    if (cap == 0 || budget.charge(0)) {
        return false;
    }
    const size_t origin = budget.effort();
    const auto stopped = [&] { return budget.expired() || budget.effort() - origin >= cap; };
    PmedianModel m;
    const HighsInt n_binary = count_binaries(problem, budget);
    if (!recognise_epigraph(problem, n_binary, m, budget) &&
        !recognise_chain(problem, n_binary, m, budget)) {
        return false;
    }
    if (stopped()) {
        return false;
    }
    const std::vector<HighsInt> best_set = search_open_sets(m, rng, budget, stopped);
    if (best_set.empty() || budget.expired()) {
        return false;
    }
    std::vector<double> candidate = build_point(problem, m, best_set, budget);
    if (!within_domains(problem, candidate, budget) ||
        count_violated_rows(problem, candidate, budget) != 0 ||
        !beats(problem, candidate, beat, budget) || budget.expired()) {
        return false;
    }
    x = std::move(candidate);
    return true;
}
