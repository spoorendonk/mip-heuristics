// cuOpt's fixed-charge network start (#383; `cpu/starts/network.cpp`
// `apply_fixed_charge_network_start`): certify that the model is a
// fixed-charge flow network whose binaries open its arcs one for one, grow
// a shortest-path tree from its sources to every node with demand, cut the
// tree's cost by reparenting nodes, and keep the tree's flow only if it is
// feasible.  Deviations, for reproducibility or to read this model:
// - It stops at `network_effort_cap`, polled where cuOpt reads its
//   `min(0.5 s, 0.1 x the lane's time left)` clock (every
//   `kNetworkCheckPeriod` columns or arcs, each tree pop, each reparented
//   node).  A cap reached while reparenting keeps the tree so far, as
//   cuOpt's clock does; reached earlier, or at the deadline, nothing is kept.
// - The jitter is an `Rng` of the slot's seed and `kNetworkStream`, not the
//   lane's PCG after its other draws.
// - It reads the model's integrality, as all of FJ here does: cuOpt's
//   climber first promotes implied integers (`detect_implied_integers`, a
//   lone continuous column with integral bounds in an integral equality),
//   so a flow column fixed integral by a leaf's node row fails cuOpt's
//   capacity-row test and the network goes uncertified there, not here.
// - It reads the view it is given, a propagating lane's domains (#386), and
//   `feastol` for the final check, where cuOpt reads its absolute tolerance;
//   the tree cost is a plain sum where cuOpt's is compensated.
// - cuOpt's commit also refuses a point no better than a start the lane has
//   already committed (`try_commit_start`); that start's objective comes in
//   as `beat` (lane 5's p-median start, #396).

#include "fj_personas.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "structure.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <span>
#include <utility>
#include <vector>

namespace {

using NetworkArc = FjNetworkArc;

// Arcs grouped by one end node, compressed: node `v`'s are
// `arc[start[v]..start[v + 1])`, in arc order.
struct ArcLists {
    std::vector<HighsInt> start;
    std::vector<HighsInt> arc;

    ArcLists() = default;
    template <class End, class Keep>
    ArcLists(const std::vector<NetworkArc>& arcs, size_t nodes, End&& end, Keep&& keep)
        : start(nodes + 1, 0) {
        for (size_t e = 0; e < arcs.size(); ++e) {
            if (keep(e)) {
                ++start[static_cast<size_t>(end(arcs[e])) + 1];
            }
        }
        for (size_t v = 0; v < nodes; ++v) {
            start[v + 1] += start[v];
        }
        arc.resize(static_cast<size_t>(start[nodes]));
        std::vector<HighsInt> next(start.begin(), start.end() - 1);
        for (size_t e = 0; e < arcs.size(); ++e) {
            if (keep(e)) {
                arc[static_cast<size_t>(next[static_cast<size_t>(end(arcs[e]))]++)] =
                    static_cast<HighsInt>(e);
            }
        }
    }
    [[nodiscard]] std::span<const HighsInt> of(HighsInt v) const {
        const auto b = static_cast<size_t>(start[static_cast<size_t>(v)]);
        const auto e = static_cast<size_t>(start[static_cast<size_t>(v) + 1]);
        return std::span<const HighsInt>(arc).subspan(b, e - b);
    }
};

bool is_binary_column(const ProblemView& problem, HighsInt col) {
    return is_integer(*problem.integrality, col) && (*problem.col_lower)[col] == 0.0 &&
           (*problem.col_upper)[col] == 1.0;
}

bool usable_cost(double cost) {
    return std::isfinite(cost) && cost >= 0.0;
}

// The start, built in cuOpt's order; every step returns false where cuOpt's
// returns, the model failing its certification or the clock run out.
class NetworkStart {
public:
    NetworkStart(const ProblemView& problem, StartBudget& budget, size_t cap)
        : p_(problem),
          budget_(budget),
          cap_at_(budget.effort() + cap),
          ncol_(static_cast<size_t>(problem.ncol)),
          nrow_(static_cast<size_t>(problem.nrow)),
          arc_of_binary_(ncol_, -1),
          is_capacity_(nrow_, 0),
          node_(nrow_, -1),
          x_(ncol_, 0.0) {
        // An arc takes two columns, a node or group row one row.
        arcs_.reserve(ncol_ / 2);
        group_rows_.reserve(nrow_);
        demand_.reserve(nrow_ + 1);
        terminals_.reserve(nrow_);
    }

    bool certify() {
        return certify_arcs() && fix_other_columns() && certify_nodes() && attach_arcs() &&
               read_groups() && find_terminals();
    }
    bool build_tree(Rng& rng);
    bool reparent();
    bool commit(std::vector<double>& x, double beat);
    void fill_basis(FjNetworkBasis& basis);

private:
    [[nodiscard]] bool stopped() const { return budget_.expired() || budget_.effort() >= cap_at_; }
    // Charge `effort` and, at every `kNetworkCheckPeriod`-th `i`, read the
    // clock as cuOpt's loops do.
    bool stop_at(size_t i, size_t effort) {
        budget_.charge(effort);
        return i % kNetworkCheckPeriod == 0 && stopped();
    }
    [[nodiscard]] HighsInt other_entry(HighsInt row, HighsInt col) const {
        const HighsInt b = (*p_.ar_start)[row];
        return (*p_.ar_index)[b] == col ? (*p_.ar_index)[b + 1] : (*p_.ar_index)[b];
    }
    bool certify_arcs();
    bool add_arc(HighsInt u, HighsInt row);
    bool fix_other_columns();
    bool certify_nodes();
    bool attach_arcs();
    bool attach_arc(size_t e);
    bool read_groups();
    bool read_group(HighsInt row);
    bool find_terminals();
    bool shortest_path(const std::vector<double>& weight);
    bool subtree_flow();
    double tree_cost();
    void mark_descendants(size_t v);
    bool reparent_node(size_t v, const ArcLists& incoming, double& best);

    const ProblemView& p_;
    StartBudget& budget_;
    size_t cap_at_;
    size_t ncol_;
    size_t nrow_;

    std::vector<NetworkArc> arcs_;
    std::vector<HighsInt> arc_of_binary_;
    std::vector<uint8_t> is_capacity_;
    std::vector<uint8_t> used_;
    // Each row's node, -1 for a capacity or group row.
    std::vector<HighsInt> node_;
    std::vector<HighsInt> group_rows_;
    // Each node's demand, the root last.
    std::vector<double> demand_;
    double demand_total_ = 0.0;
    HighsInt root_ = -1;
    std::vector<uint8_t> inert_;
    std::vector<uint8_t> forbidden_;
    std::vector<uint8_t> needs_parent_;
    std::vector<HighsInt> terminals_;

    ArcLists outgoing_;
    std::vector<uint8_t> in_tree_;
    std::vector<HighsInt> parent_;
    std::vector<HighsInt> predecessor_;
    std::vector<double> distance_;
    std::vector<double> flow_;
    std::vector<uint8_t> descendant_;
    std::vector<double> x_;
};

// Every binary opens one arc: integer on `[0, 1]`, a finite cost of at least
// zero, and coefficient 1 in every row but its capacity row, the one
// two-entry `<= 0` row it shares with a continuous column.
bool NetworkStart::certify_arcs() {
    used_.assign(ncol_, 0);
    for (HighsInt u = 0; u < p_.ncol; ++u) {
        const auto ui = static_cast<size_t>(u);
        const auto b = static_cast<size_t>(p_.csc->col_start[ui]);
        const auto e = static_cast<size_t>(p_.csc->col_start[ui + 1]);
        if (stop_at(ui, 1 + (2 * (e - b)))) {
            return false;
        }
        if (!is_binary_column(p_, u)) {
            continue;
        }
        if (!usable_cost((*p_.col_cost)[ui])) {
            return false;
        }
        HighsInt row = -1;
        for (size_t q = b; q < e; ++q) {
            const HighsInt r = p_.csc->col_row[q];
            if ((*p_.ar_start)[r + 1] - (*p_.ar_start)[r] == 2 &&
                (*p_.row_lower)[r] == -kHighsInf && (*p_.row_upper)[r] == 0.0 &&
                !is_integer(*p_.integrality, other_entry(r, u))) {
                if (row >= 0) {
                    return false;
                }
                row = r;
                continue;
            }
            if (p_.csc->col_val[q] != 1.0) {
                return false;
            }
        }
        if (row < 0 || is_capacity_[static_cast<size_t>(row)] != 0 || !add_arc(u, row)) {
            return false;
        }
    }
    return !arcs_.empty();
}

// The arc binary `u` opens through capacity row `row`: flow coefficient
// positive, binary's negative, the flow column used once, from 0 with a
// finite cost of at least zero, its capacity the lesser of its upper bound
// and the row's ratio.
bool NetworkStart::add_arc(HighsInt u, HighsInt row) {
    const HighsInt b = (*p_.ar_start)[row];
    const HighsInt uq = (*p_.ar_index)[b] == u ? b : b + 1;
    const HighsInt vq = uq == b ? b + 1 : b;
    const HighsInt v = (*p_.ar_index)[vq];
    const double au = (*p_.ar_value)[uq];
    const double av = (*p_.ar_value)[vq];
    if (used_[static_cast<size_t>(v)] != 0 || au >= 0.0 || av <= 0.0 ||
        !usable_cost((*p_.col_cost)[v])) {
        return false;
    }
    const double capacity = std::min((*p_.col_upper)[v], -au / av);
    if ((*p_.col_lower)[v] != 0.0 || !(capacity > 0.0) || !std::isfinite(capacity)) {
        return false;
    }
    used_[static_cast<size_t>(u)] = used_[static_cast<size_t>(v)] = 1;
    is_capacity_[static_cast<size_t>(row)] = 1;
    arc_of_binary_[static_cast<size_t>(u)] = static_cast<HighsInt>(arcs_.size());
    arcs_.push_back({.binary = u,
                     .flow = v,
                     .capacity_row = row,
                     .capacity = capacity,
                     .fix = (*p_.col_cost)[u],
                     .unit = (*p_.col_cost)[v]});
    return true;
}

// Every column no arc uses is fixed and in no row, and starts at its value.
bool NetworkStart::fix_other_columns() {
    budget_.charge(ncol_);
    for (size_t v = 0; v < ncol_; ++v) {
        if (used_[v] != 0) {
            continue;
        }
        const double lower = (*p_.col_lower)[v];
        if (lower != (*p_.col_upper)[v] || p_.csc->col_start[v] != p_.csc->col_start[v + 1]) {
            return false;
        }
        x_[v] = lower;
    }
    return true;
}

// Every other row is a group row, all binaries, or a node: a finite
// equality whose side is its demand.  Some demand must be positive.
bool NetworkStart::certify_nodes() {
    budget_.charge(p_.nnz);
    for (HighsInt row = 0; row < p_.nrow; ++row) {
        if (is_capacity_[static_cast<size_t>(row)] != 0) {
            continue;
        }
        const HighsInt b = (*p_.ar_start)[row];
        const HighsInt e = (*p_.ar_start)[row + 1];
        bool all_binary = true;
        for (HighsInt q = b; q < e && all_binary; ++q) {
            all_binary = is_binary_column(p_, (*p_.ar_index)[q]);
        }
        if (all_binary && e > b) {
            group_rows_.push_back(row);
            continue;
        }
        const double side = (*p_.row_lower)[row];
        if (!std::isfinite(side) || side != (*p_.row_upper)[row]) {
            return false;
        }
        node_[static_cast<size_t>(row)] = static_cast<HighsInt>(demand_.size());
        demand_.push_back(side);
        if (side > 0.0) {
            demand_total_ += side;
        }
    }
    if (!(demand_total_ > 0.0) || !std::isfinite(demand_total_)) {
        return false;
    }
    root_ = static_cast<HighsInt>(demand_.size());
    demand_.push_back(0.0);
    return true;
}

// Each flow column leaves the node of its `-1` row and enters that of its
// `+1` row, one each at most, a missing end being the root.  One in no node
// row is inert; any other carries all demand.
bool NetworkStart::attach_arcs() {
    inert_.assign(arcs_.size(), 0);
    for (size_t e = 0; e < arcs_.size(); ++e) {
        if (!attach_arc(e)) {
            return false;
        }
    }
    return true;
}

bool NetworkStart::attach_arc(size_t e) {
    NetworkArc& arc = arcs_[e];
    const auto f = static_cast<size_t>(arc.flow);
    const auto b = static_cast<size_t>(p_.csc->col_start[f]);
    const auto end = static_cast<size_t>(p_.csc->col_start[f + 1]);
    if (stop_at(e, 1 + end - b)) {
        return false;
    }
    for (size_t q = b; q < end; ++q) {
        const HighsInt row = p_.csc->col_row[q];
        if (row == arc.capacity_row) {
            continue;
        }
        const HighsInt node = node_[static_cast<size_t>(row)];
        if (node < 0) {
            return false;
        }
        const double coefficient = p_.csc->col_val[q];
        if (coefficient == -1.0 && arc.source < 0) {
            arc.source = node;
        } else if (coefficient == 1.0 && arc.target < 0) {
            arc.target = node;
        } else {
            return false;
        }
    }
    if (arc.source < 0 && arc.target < 0) {
        inert_[e] = 1;
        return true;
    }
    if (arc.capacity < demand_total_) {
        return false;
    }
    arc.source = arc.source < 0 ? root_ : arc.source;
    arc.target = arc.target < 0 ? root_ : arc.target;
    return arc.source != arc.target;
}

// Group rows over arc binaries with coefficient 1: one with upper side 0
// forbids its arcs; one with upper side 1 points its live arcs into one
// node, which must take a parent when the row is an equality.  Every inert
// arc must be forbidden.
bool NetworkStart::read_groups() {
    needs_parent_.assign(demand_.size(), 0);
    forbidden_.assign(arcs_.size(), 0);
    for (const HighsInt row : group_rows_) {
        budget_.charge(static_cast<size_t>((*p_.ar_start)[row + 1] - (*p_.ar_start)[row]));
        if (stopped() || !read_group(row)) {
            return false;
        }
    }
    for (size_t e = 0; e < arcs_.size(); ++e) {
        if (inert_[e] != 0 && forbidden_[e] == 0) {
            return false;
        }
    }
    return true;
}

bool NetworkStart::read_group(HighsInt row) {
    const double lower = (*p_.row_lower)[row];
    const double upper = (*p_.row_upper)[row];
    if ((upper != 1.0 && upper != 0.0) || (lower != upper && lower != -kHighsInf)) {
        return false;
    }
    HighsInt head = -1;
    for (HighsInt q = (*p_.ar_start)[row]; q < (*p_.ar_start)[row + 1]; ++q) {
        const HighsInt e = arc_of_binary_[static_cast<size_t>((*p_.ar_index)[q])];
        if ((*p_.ar_value)[q] != 1.0 || e < 0) {
            return false;
        }
        const auto ei = static_cast<size_t>(e);
        if (upper == 0.0) {
            forbidden_[ei] = 1;
            continue;
        }
        if (inert_[ei] != 0) {
            continue;
        }
        if (head >= 0 && head != arcs_[ei].target) {
            return false;
        }
        head = arcs_[ei].target;
    }
    if (upper == 0.0) {
        return true;
    }
    if (head < 0) {
        return false;
    }
    if (lower == upper) {
        needs_parent_[static_cast<size_t>(head)] = 1;
    }
    return true;
}

// The nodes the tree must reach: positive demand, or a parent required.
bool NetworkStart::find_terminals() {
    for (HighsInt v = 0; v < root_; ++v) {
        const auto vi = static_cast<size_t>(v);
        if (demand_[vi] > 0.0 || needs_parent_[vi] != 0) {
            terminals_.push_back(v);
        }
    }
    return !terminals_.empty();
}

// The sources are in the tree, else the root; shortest paths add the
// nearest terminal outside it, one at a time, until all are in.  Each arc
// weighs its fixed and unit cost, jittered once by `rng`: by
// `kNetworkJitterBoth` when every arc prices both, else `kNetworkJitter`.
bool NetworkStart::build_tree(Rng& rng) {
    const size_t nodes = demand_.size();
    outgoing_ = ArcLists(
        arcs_, nodes, [](const NetworkArc& a) { return a.source; },
        [&](size_t e) { return inert_[e] == 0; });
    in_tree_.assign(nodes, 0);
    parent_.assign(nodes, -1);
    bool any_source = false;
    for (size_t v = 0; v + 1 < nodes; ++v) {
        if (demand_[v] < 0.0) {
            in_tree_[v] = 1;
            any_source = true;
        }
    }
    if (!any_source) {
        in_tree_[static_cast<size_t>(root_)] = 1;
    }
    const bool costs_both =
        std::ranges::all_of(arcs_, [](const NetworkArc& a) { return a.fix > 0.0 && a.unit > 0.0; });
    const double radius = costs_both ? kNetworkJitterBoth : kNetworkJitter;
    std::vector<double> weight(arcs_.size());
    for (size_t e = 0; e < arcs_.size(); ++e) {
        const double unit = static_cast<double>(rng() >> 11) * 0x1p-53;
        weight[e] = (arcs_[e].fix + arcs_[e].unit) * (1.0 - radius + (2.0 * radius * unit));
    }
    budget_.charge(arcs_.size() + p_.nnz);
    while (!stopped()) {
        budget_.charge(terminals_.size());
        if (std::ranges::all_of(
                terminals_, [&](HighsInt v) { return in_tree_[static_cast<size_t>(v)] != 0; })) {
            return true;
        }
        if (!shortest_path(weight)) {
            return false;
        }
    }
    return false;
}

// One multi-source Dijkstra from every tree node to the nearest terminal
// outside it over arcs not forbidden, ties by node; its path joins the tree.
bool NetworkStart::shortest_path(const std::vector<double>& weight) {
    const size_t nodes = demand_.size();
    distance_.assign(nodes, std::numeric_limits<double>::infinity());
    predecessor_.assign(nodes, -1);
    using Entry = std::pair<double, HighsInt>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
    for (size_t v = 0; v < nodes; ++v) {
        if (in_tree_[v] != 0) {
            distance_[v] = 0.0;
            queue.emplace(0.0, static_cast<HighsInt>(v));
        }
    }
    budget_.charge(nodes);
    HighsInt reached = -1;
    while (!queue.empty()) {
        const auto [dist, v] = queue.top();
        queue.pop();
        const auto vi = static_cast<size_t>(v);
        if (dist != distance_[vi]) {
            continue;
        }
        if (in_tree_[vi] == 0 && (demand_[vi] > 0.0 || needs_parent_[vi] != 0)) {
            reached = v;
            break;
        }
        const std::span<const HighsInt> out = outgoing_.of(v);
        budget_.charge(1 + out.size());
        if (stopped()) {
            return false;
        }
        for (const HighsInt e : out) {
            const auto ei = static_cast<size_t>(e);
            const auto w = static_cast<size_t>(arcs_[ei].target);
            const double next = dist + weight[ei];
            if (forbidden_[ei] != 0 || next >= distance_[w]) {
                continue;
            }
            distance_[w] = next;
            predecessor_[w] = e;
            queue.emplace(next, arcs_[ei].target);
        }
    }
    if (reached < 0) {
        return false;
    }
    for (HighsInt v = reached; in_tree_[static_cast<size_t>(v)] == 0;) {
        const auto vi = static_cast<size_t>(v);
        parent_[vi] = predecessor_[vi];
        if (parent_[vi] < 0) {
            return false;
        }
        in_tree_[vi] = 1;
        v = arcs_[static_cast<size_t>(parent_[vi])].source;
    }
    return true;
}

// Each tree arc's flow: the demand of every node below it.  False on a
// parent cycle.
bool NetworkStart::subtree_flow() {
    const size_t nodes = demand_.size();
    flow_.assign(nodes, 0.0);
    size_t steps = 0;
    for (size_t t = 0; t + 1 < nodes; ++t) {
        if (demand_[t] <= 0.0) {
            continue;
        }
        size_t depth = 0;
        for (auto v = static_cast<HighsInt>(t); parent_[static_cast<size_t>(v)] >= 0;
             v = arcs_[static_cast<size_t>(parent_[static_cast<size_t>(v)])].source) {
            flow_[static_cast<size_t>(v)] += demand_[t];
            if (++depth > nodes) {
                budget_.charge(steps + depth);
                return false;
            }
        }
        steps += depth;
    }
    budget_.charge(nodes + steps);
    return true;
}

// The fixed cost of every tree arc, then the unit cost of its flow.
double NetworkStart::tree_cost() {
    budget_.charge(demand_.size());
    double fixed = 0.0;
    double unit = 0.0;
    for (size_t v = 0; v < demand_.size(); ++v) {
        if (parent_[v] >= 0) {
            const NetworkArc& arc = arcs_[static_cast<size_t>(parent_[v])];
            fixed += arc.fix;
            unit += arc.unit * flow_[v];
        }
    }
    return fixed + unit;
}

// `descendant_`: `v` and every node below it, by sweeps to a fixed point.
void NetworkStart::mark_descendants(size_t v) {
    const size_t nodes = demand_.size();
    std::ranges::fill(descendant_, 0);
    descendant_[v] = 1;
    for (bool grew = true; grew;) {
        grew = false;
        budget_.charge(nodes);
        for (size_t w = 0; w < nodes; ++w) {
            if (descendant_[w] == 0 && parent_[w] >= 0 &&
                descendant_[static_cast<size_t>(arcs_[static_cast<size_t>(parent_[w])].source)] !=
                    0) {
                descendant_[w] = 1;
                grew = true;
            }
        }
    }
}

// On a network of at most `kNetworkReparentNodes` nodes, each tree node in
// turn takes the live arc into it, from a tree node outside its subtree,
// that lowers the tree's cost most by more than `kNetworkReparentGain`,
// until a sweep improves nothing.  The cap ends the sweeps and keeps the
// tree so far; the deadline keeps nothing.
bool NetworkStart::reparent() {
    if (!subtree_flow()) {
        return false;
    }
    const size_t nodes = demand_.size();
    if (nodes > kNetworkReparentNodes) {
        return true;
    }
    const ArcLists incoming(
        arcs_, nodes, [](const NetworkArc& a) { return a.target; },
        [&](size_t e) { return inert_[e] == 0 && forbidden_[e] == 0; });
    descendant_.assign(nodes, 0);
    double best = tree_cost();
    for (bool improved = true; improved && !stopped();) {
        improved = false;
        for (size_t v = 0; v + 1 < nodes && !stopped(); ++v) {
            if (parent_[v] >= 0 && reparent_node(v, incoming, best)) {
                improved = true;
            }
        }
    }
    return !budget_.expired() && subtree_flow();
}

// Tree node `v`'s cheapest parent arc in `incoming`, from a tree node
// outside its subtree: each that lowers `best` by more than
// `kNetworkReparentGain` is taken in turn, and true if any was.
bool NetworkStart::reparent_node(size_t v, const ArcLists& incoming, double& best) {
    mark_descendants(v);
    const HighsInt original = parent_[v];
    HighsInt choice = original;
    for (const HighsInt e : incoming.of(static_cast<HighsInt>(v))) {
        const auto source = static_cast<size_t>(arcs_[static_cast<size_t>(e)].source);
        if (e == original || descendant_[source] != 0 || in_tree_[source] == 0) {
            continue;
        }
        parent_[v] = e;
        if (subtree_flow()) {
            const double trial = tree_cost();
            if (trial < best - kNetworkReparentGain) {
                best = trial;
                choice = e;
            }
        }
        parent_[v] = choice;
    }
    return choice != original;
}

// Each tree arc open with its subtree's flow, every other arc shut: kept
// only within the domains, with no row violated, and below `beat` by more
// than `kStartCommitGain`.
bool NetworkStart::commit(std::vector<double>& x, double beat) {
    for (size_t v = 0; v < demand_.size(); ++v) {
        if (parent_[v] >= 0) {
            const NetworkArc& arc = arcs_[static_cast<size_t>(parent_[v])];
            x_[static_cast<size_t>(arc.binary)] = 1.0;
            x_[static_cast<size_t>(arc.flow)] = flow_[v];
        }
    }
    if (!within_domains(p_, x_, budget_) || count_violated_rows(p_, x_, budget_) != 0 ||
        budget_.expired() || p_.objective(x_) >= beat - kStartCommitGain) {
        return false;
    }
    x = std::move(x_);
    return true;
}

// Each node's tree component of `basis` (its adjacency and tree arcs set),
// named by its lowest node, by DFS over tree arcs.
std::vector<HighsInt> tree_components(const FjNetworkBasis& basis) {
    const auto nodes = static_cast<HighsInt>(basis.adjacency_start.size() - 1);
    std::vector<HighsInt> component(static_cast<size_t>(nodes), -1);
    std::vector<HighsInt> stack;
    stack.reserve(static_cast<size_t>(nodes));
    for (HighsInt seed = 0; seed < nodes; ++seed) {
        if (component[static_cast<size_t>(seed)] >= 0) {
            continue;
        }
        component[static_cast<size_t>(seed)] = seed;
        stack.assign(1, seed);
        while (!stack.empty()) {
            const HighsInt v = stack.back();
            stack.pop_back();
            const auto first = static_cast<size_t>(basis.adjacency_start[static_cast<size_t>(v)]);
            const auto last =
                static_cast<size_t>(basis.adjacency_start[static_cast<size_t>(v) + 1]);
            for (size_t q = first; q < last; ++q) {
                const auto e = static_cast<size_t>(basis.adjacency[q]);
                const FjNetworkArc& arc = basis.arcs[e];
                const HighsInt w = arc.source == v ? arc.target : arc.source;
                if (basis.in_tree[e] != 0 && component[static_cast<size_t>(w)] < 0) {
                    component[static_cast<size_t>(w)] = seed;
                    stack.push_back(w);
                }
            }
        }
    }
    return component;
}

// cuOpt's preserved basis (`apply_fixed_charge_network_start`'s tail): a
// pivot swaps arcs within a tree component, so an arc whose ends lie in two
// is never a cycle's.  The adjacency's CSR lists each node's arcs in arc
// order, as cuOpt's per-node `push_back` does.
void NetworkStart::fill_basis(FjNetworkBasis& basis) {
    const size_t nodes = demand_.size();
    const size_t narcs = arcs_.size();
    budget_.charge(3 * (nodes + narcs));
    const auto live = [&](size_t e) { return inert_[e] == 0 && forbidden_[e] == 0; };
    basis.arcs = arcs_;
    basis.in_tree.assign(narcs, 0);
    for (size_t v = 0; v < nodes; ++v) {
        if (parent_[v] >= 0) {
            basis.in_tree[static_cast<size_t>(parent_[v])] = 1;
        }
    }
    basis.adjacency_start.assign(nodes + 1, 0);
    for (size_t e = 0; e < narcs; ++e) {
        if (live(e)) {
            ++basis.adjacency_start[static_cast<size_t>(arcs_[e].source) + 1];
            ++basis.adjacency_start[static_cast<size_t>(arcs_[e].target) + 1];
        }
    }
    for (size_t v = 0; v < nodes; ++v) {
        basis.adjacency_start[v + 1] += basis.adjacency_start[v];
    }
    basis.adjacency.resize(static_cast<size_t>(basis.adjacency_start[nodes]));
    std::vector<HighsInt> next(basis.adjacency_start.begin(), basis.adjacency_start.end() - 1);
    for (size_t e = 0; e < narcs; ++e) {
        if (live(e)) {
            for (const HighsInt end : {arcs_[e].source, arcs_[e].target}) {
                basis.adjacency[static_cast<size_t>(next[static_cast<size_t>(end)]++)] =
                    static_cast<HighsInt>(e);
            }
        }
    }
    const std::vector<HighsInt> component = tree_components(basis);
    basis.closed_arcs.clear();
    for (size_t e = 0; e < narcs; ++e) {
        if (basis.in_tree[e] == 0 && live(e) &&
            component[static_cast<size_t>(arcs_[e].source)] ==
                component[static_cast<size_t>(arcs_[e].target)]) {
            basis.closed_arcs.push_back(static_cast<HighsInt>(e));
        }
    }
}

}  // namespace

bool network_start_applies(const RowStructure& structure) {
    return structure.count_of(RowKind::kPrecedence) > 0;
}

size_t network_effort_cap(const StartBudget& budget) {
    return std::min(kNetworkEffortCap, budget.lane_left() / kNetworkLaneShareDen);
}

Rng network_rng(uint32_t seed) {
    return Rng((kNetworkStream << 32) | seed);
}

bool fixed_charge_network_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                                StartBudget& budget, FjNetworkBasis* basis, double beat) {
    const size_t cap = network_effort_cap(budget);
    if (cap == 0 || budget.charge(0)) {
        return false;
    }
    NetworkStart start(problem, budget, cap);
    if (!(start.certify() && start.build_tree(rng) && start.reparent() && start.commit(x, beat))) {
        return false;
    }
    if (basis != nullptr) {
        start.fill_basis(*basis);
    }
    return true;
}
