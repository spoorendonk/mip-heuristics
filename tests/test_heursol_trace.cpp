#include "Highs.h"
#include "test_common.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

// ===================================================================
// The `[HeurSol]` per-offered-solution trace (#106)
//
//   [HeurSol] name=<n> dispatch=<i> worker=<w> lane=<l> effort_at=<E>
//             wall_ms=<X> obj=<O> accepted=<0|1>
//
// `[Heur]` is one line per dispatch carrying aggregate effort, which
// cannot show what happens *inside* one — and the patience values #107
// calibrates are exactly an intra-dispatch quantity ("how much
// improvement-free effort is enough before this is going nowhere?").  This
// line is emitted from `IncumbentSink::on_accept`, reached only through
// `SolutionSink::offer` — the project's single definition of production —
// once per *accepted* offer.  Rejected offers
// were traced too until #113, when a clock-bound probe run turned out to
// spend a few percent of its wall time and 65 % of a whole results tree
// writing lines nothing reads: every consumer filters to `accepted`.  The
// field stays in the format, since logs predating that carry both values.
//
// Three properties are load-bearing and are asserted here rather than left
// to the consumers in `bench/`:
//
//   * `(name, dispatch)` identifies one dispatch.  The id is drawn from a
//     process-global counter, so it is neither zero-based nor dense within
//     a solve; what must hold is that one id is never shared by two names,
//     and that a name's ids partition its dispatches.
//   * `effort_at` is monotone non-decreasing within `(name, dispatch,
//     worker)`.  FJ, LocalMIP, Scylla and fpr_lp all rebuild a retired
//     worker in place with a fresh, zeroed `WorkerBudgetState`;
//     `WorkerTrace::effort_base` carries the outgoing worker's charge into
//     the replacement so the emitted value keeps rising.  Without it every
//     rebuild would silently swallow one occupant's worth of effort from
//     the inter-acceptance gap distribution, biasing its quantiles
//     downward — towards a tighter gate, the direction that costs
//     solutions.
//   * `name` agrees with the `[Heur] name=` of the same solve.  The sink
//     is handed a `kSolutionSource*` tag, not a name, so it maps the tag
//     back to `kChain`'s spelling in a `switch` of its own; this is the
//     check that keeps that second spelling from drifting.
// ===================================================================

namespace {

struct Offer {
    std::string name;
    unsigned long long dispatch = 0;
    long long worker = 0;
    long long lane = -1;
    unsigned long long effort_at = 0;
    double wall_ms = 0.0;
    double objective = 0.0;
    bool accepted = false;
};

// The `key=value` tokens of one line, in emission order.  Parsed as a
// dictionary rather than positionally, mirroring `bench/parse_highs_log.py`
// — the line has already gained a field once and must tolerate gaining
// another.
std::map<std::string, std::string> fields_of(const std::string& line) {
    std::map<std::string, std::string> fields;
    size_t pos = line.find("[HeurSol]");
    if (pos == std::string::npos) {
        return fields;
    }
    pos += std::string("[HeurSol]").size();
    while (pos < line.size()) {
        const auto start = line.find_first_not_of(" \t\r\n", pos);
        if (start == std::string::npos) {
            break;
        }
        auto end = line.find_first_of(" \t\r\n", start);
        if (end == std::string::npos) {
            end = line.size();
        }
        const auto token = line.substr(start, end - start);
        const auto eq = token.find('=');
        if (eq != std::string::npos) {
            fields[token.substr(0, eq)] = token.substr(eq + 1);
        }
        pos = end;
    }
    return fields;
}

// Every well-formed `[HeurSol]` line of `lines`.  A line that carries the
// tag but not all eight keys is a failure, not something to skip, so the
// caller checks the counts against `count_tagged` below.
std::vector<Offer> offers(const std::vector<std::string>& lines) {
    std::vector<Offer> out;
    for (const auto& line : lines) {
        const auto fields = fields_of(line);
        if (fields.empty()) {
            continue;
        }
        const auto get = [&](const char* key) -> const std::string* {
            const auto it = fields.find(key);
            return it == fields.end() ? nullptr : &it->second;
        };
        const std::string* name = get("name");
        const std::string* dispatch = get("dispatch");
        const std::string* worker = get("worker");
        const std::string* lane = get("lane");
        const std::string* effort = get("effort_at");
        const std::string* wall = get("wall_ms");
        const std::string* obj = get("obj");
        const std::string* accepted = get("accepted");
        if (name == nullptr || dispatch == nullptr || worker == nullptr || lane == nullptr ||
            effort == nullptr || wall == nullptr || obj == nullptr || accepted == nullptr) {
            continue;
        }
        out.push_back(Offer{
            *name, std::strtoull(dispatch->c_str(), nullptr, 10),
            std::strtoll(worker->c_str(), nullptr, 10), std::strtoll(lane->c_str(), nullptr, 10),
            std::strtoull(effort->c_str(), nullptr, 10), std::strtod(wall->c_str(), nullptr),
            std::strtod(obj->c_str(), nullptr), *accepted == "1"});
    }
    return out;
}

size_t count_tagged(const std::vector<std::string>& lines) {
    return static_cast<size_t>(
        std::ranges::count_if(lines, [](const std::string& l) { return l.contains("[HeurSol]"); }));
}

// The `name=` values of the solve's `[Heur]` lines.
std::set<std::string> heur_names(const std::vector<std::string>& lines) {
    std::set<std::string> names;
    const std::string tag = "[Heur] name=";
    for (const auto& line : lines) {
        const auto pos = line.find(tag);
        if (pos == std::string::npos) {
            continue;
        }
        const auto start = pos + tag.size();
        const auto end = line.find_first_of(" \n", start);
        names.insert(line.substr(start, end == std::string::npos ? end : end - start));
    }
    return names;
}

// A solve that produces traces: `log_dev_level=3` is what makes them
// exist, and `egout` is small enough to finish fast while its FJ earns
// several pool acceptances at any thread count, so the accepted-offer
// assertions have something to bite on.  Not FPR's: whether FPR gets any in
// the chain depends on what FJ left in the pool (#447, see `kFixtures`).
std::vector<std::string> traced_solve(int dev_level) {
    return solve_capturing_log("egout.mps", [&](Highs& h) {
        require_option(h, "log_dev_level", dev_level);
        // The chain's offers: a long-lived slot is a dispatch of its own.
        cpu_long_lived_defaults(h);
        select_heuristics(h, "all");
    });
}

// One fixture per rebuild path, because `egout` at default options covers
// only two of them.
//
// The carry that keeps `effort_at` monotone is written out separately at
// every site that replaces a retired worker, so a test that never sees a
// site cannot fail when its carry is deleted — measured: removing FJ's
// harvest alone left the monotonicity case green, because every one of its
// assertions came from `local_mip` slots.  `egout` emits no Scylla or
// `fpr_lp` offers at all at the shipped defaults.
//
// So: `egout` at defaults for FJ, `egout` with FPR alone and with LocalMIP
// alone (#447), `gt2` with Scylla alone and its effort raised (25 offers
// against 1 at the default), and `bell5` at
// `suite=fpr_lp` for the dive-time `fpr_lp` — the recipe `test_fpr_lp.cpp`
// already uses (`reach_fpr_lp_dive`, #275), and the reason it is not `bell5` at defaults: with the
// whole chain enabled the presolve heuristics usually solve bell5 before
// the dive needs `fpr_lp`, and the offer count came out 0, 0, 520, 0 over
// four runs.  At `suite=fpr` it was 360-457 over six; that value was the
// narrowest one enabling the dive-time heuristic until #164 gave it its own
// token, and `suite=fpr_lp` — which now leaves the presolve chain off
// entirely — is the same recipe with even less competition for the dive.
//
// `kTracedNames` below is asserted against the union of the five, so the
// coverage cannot silently lapse again if a default moves.  That assertion
// is its own `TEST_CASE` since #146: a starved heuristic should fail a test
// named for coverage rather than one named for an invariant it kept.
struct Fixture {
    const char* instance;
    const char* suite;
    double scylla_effort;  // negative to leave the option alone
};

constexpr std::array<Fixture, 5> kFixtures = {{
    {"egout.mps", "all", -1.0},
    // FPR and LocalMIP alone, for the reason Scylla is below (#447).  In the
    // chain FJ fills the pool first, and with FJ's lanes on (#312) FPR had no
    // offer accepted in at least 177 of 200 solves at each of `threads` 6, 8,
    // 12 and 16 (0 of 200 with the lanes off, at 6 and 16).  LocalMIP had none
    // in 200 of 200 at `threads` 1.  Alone, the pool holds at most HiGHS's
    // incumbent when the heuristic starts, and a pool that is not full refuses only a
    // twin: what is left to measurement is that the heuristic finds a
    // feasible point, as both did in each of 100 solves at every thread count
    // measured (1 to 32).
    {"egout.mps", "fpr", -1.0},
    {"egout.mps", "local_mip", -1.0},
    // Scylla alone, not inside the chain.  Since #113 only *accepted*
    // offers are traced, and at `suite=all` Scylla offers into a pool three
    // predecessors have already filled with better solutions, so its 25
    // offers on gt2 became 25 rejected ones and it vanished from the trace.
    // Running it alone leaves the pool empty at its first offer, which
    // `SolutionPool::try_add` admits unconditionally.
    {"gt2.mps", "scylla", 80.0},
    {"bell5.mps", "fpr_lp", -1.0},
}};

std::vector<std::string> traced_fixture(const Fixture& fixture) {
    return solve_capturing_log(fixture.instance, [&](Highs& h) {
        require_option(h, "log_dev_level", 3);
        select_heuristics(h, fixture.suite);
        if (fixture.scylla_effort >= 0.0) {
            require_option(h, "mip_heuristic_scylla_effort", fixture.scylla_effort);
        }
        // `fpr_lp` ships off (effort default 0), so naming its token is not
        // enough to make it offer; a fixture that selects it has to open the
        // second gate too, and leave its main-MIP dive the envelope.
        if (std::string_view(fixture.suite).contains("fpr_lp")) {
            reach_fpr_lp_dive(h);
        }
    });
}

// A traced solve under a wall-clock limit.
//
// `solve_capturing_log` cannot be used for one: it `REQUIRE`s
// `run() == kOk`, and a time-limited solve returns `kWarning` (every limit
// status maps to it in `highsStatusFromHighsModelStatus`).  Same workaround
// `test_deadline.cpp` and `test_presolve_only.cpp` document, kept local for
// the one case that needs it.
template <typename Configure>
std::vector<std::string> traced_time_limited(const char* inst, double limit,
                                             Configure&& configure) {
    struct LogCapture {
        std::mutex mtx;
        std::vector<std::string> lines;
    };
    LogCapture capture;

    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    auto log_cb = [](int callback_type, const std::string& message,
                     const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                     void* user_data) {
        if (callback_type != kCallbackLogging) {
            return;
        }
        auto* cap = static_cast<LogCapture*>(user_data);
        std::scoped_lock lock(cap->mtx);
        cap->lines.emplace_back(message);
    };
    REQUIRE(h.setCallback(HighsCallbackFunctionType(log_cb), &capture) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    require_option(h, "log_dev_level", 3);
    cpu_long_lived_defaults(h);
    std::forward<Configure>(configure)(h);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    // After the read: the free-format MPS reader takes `time_limit` as a
    // parse budget too (see `test_deadline.cpp` for the measurement).
    require_option(h, "time_limit", limit);
    static_cast<void>(h.run());

    std::scoped_lock lock(capture.mtx);
    return capture.lines;
}

// Every heuristic that can offer a solution, so the fixture set can be
// checked for coverage rather than assumed to have it.
const std::set<std::string> kTracedNames = {"fj", "fpr", "local_mip", "scylla", "fpr_lp"};

}  // namespace

TEST_CASE("heursol: a dev-level-3 solve emits well-formed lines", "[heursol]") {
    const auto lines = traced_solve(3);
    const auto parsed = offers(lines);

    REQUIRE(!parsed.empty());
    // Every tagged line parsed: a line carrying the tag but missing a key
    // would be dropped by `offers` and would show up here as a mismatch.
    CHECK(parsed.size() == count_tagged(lines));

    const std::set<std::string> legal = {"fj", "fpr", "local_mip", "scylla", "fpr_lp"};
    const auto announced = heur_names(lines);
    for (const auto& offer : parsed) {
        INFO("offer from " << offer.name);
        CHECK(legal.contains(offer.name));
        // The tag-to-name map in `incumbent_sink.cpp` agrees with the
        // ledger's `kChain` spelling — the drift guard described above.
        CHECK(announced.contains(offer.name));
        // `-1` is the documented sentinel for an offer made off any worker
        // slot (LocalMIP's cold-start publish on the dispatching thread).
        CHECK(offer.worker >= -1);
        CHECK(std::isfinite(offer.objective));
    }
}

TEST_CASE("heursol: (name, dispatch) identifies one dispatch", "[heursol]") {
    const auto parsed = offers(traced_solve(3));
    REQUIRE(!parsed.empty());

    // One id never belongs to two heuristics.  The counter is
    // process-global, so this holds by construction — the check is that
    // nothing re-uses or re-derives an id behind its back.
    std::map<unsigned long long, std::string> owner;
    for (const auto& offer : parsed) {
        const auto [it, inserted] = owner.try_emplace(offer.dispatch, offer.name);
        INFO("dispatch " << offer.dispatch);
        CHECK(it->second == offer.name);
    }

    // The presolve chain runs each heuristic once per solve, so each name
    // that offered anything did so under exactly one id.
    std::map<std::string, std::set<unsigned long long>> per_name;
    for (const auto& offer : parsed) {
        per_name[offer.name].insert(offer.dispatch);
    }
    for (const auto& [name, ids] : per_name) {
        if (name == "fpr_lp") {
            // The dive heuristic is dispatched once per dive, so it may
            // legitimately carry several ids.
            continue;
        }
        INFO("heuristic " << name);
        CHECK(ids.size() == 1);
    }
}

TEST_CASE("heursol: effort_at is monotone within a worker slot", "[heursol]") {
    size_t checked = 0;

    for (const Fixture& fixture : kFixtures) {
        INFO("fixture " << fixture.instance << " " << fixture.suite);
        // No per-fixture non-emptiness `REQUIRE` here, deliberately: that is
        // the coverage case's statement and it moved there wholesale with
        // the split (#146).  A fixture starved of accepted offers — `gt2`
        // at `suite=scylla` is the plausible one — would otherwise still
        // fail *this* case, which is precisely the misattribution the split
        // exists to end.  `checked > 0` below is what keeps the case from
        // going vacuous, and it rests on slots that had two offers accepted:
        // FJ's on `egout` (the pool is empty when it starts) and those of
        // the four fixtures that run one heuristic alone.
        const auto parsed = offers(traced_fixture(fixture));

        std::map<std::tuple<std::string, unsigned long long, long long>, unsigned long long> last;
        for (const auto& offer : parsed) {
            const auto key = std::tuple{offer.name, offer.dispatch, offer.worker};
            const auto it = last.find(key);
            if (it != last.end()) {
                INFO("slot " << offer.name << "/" << offer.dispatch << "/" << offer.worker);
                CHECK(offer.effort_at >= it->second);
                ++checked;
            }
            last[key] = offer.effort_at;
        }
    }

    // The assertions above are vacuous for a slot that offered once, so a
    // shifted default cannot quietly empty this case.  Whether the fixture
    // set still reaches every heuristic is the *next* case's job — see the
    // note there for why the two were split.
    CHECK(checked > 0);
}

// The other half of what the fixture set has to deliver, and a separate
// case since issue #146.
//
// It was the last two lines of the monotonicity case, which meant a
// heuristic that produced no accepted offer failed a test named for an
// invariant it had not violated — and the invariant is the one thing that
// case can state, since the carry that upholds it (`WorkerTrace::effort_base`
// at every rebuild site) is deleted from a *different* file than the
// fixtures are chosen in.  A starved heuristic should fail a test named for
// coverage; that is the whole of the split.
//
// `[serial]`: these fixtures set no `time_limit` and no `threads`, and
// every gate they reach is denominated in effort, so CPU starvation does
// not shorten a dispatch and the tag protects no wall-clock threshold as it
// does in `test_deadline.cpp`.  Each heuristic has a fixture in which no
// other fills the pool before it (FJ's is the chain, which it opens), so
// the workers' race decides which offers are accepted and how many, but not
// whether a first one that is no twin is.  The tag is kept; nothing measured
// shows that the case needs it.
//
// `threads` stays unset: the case holds at any count, and a pinned one would
// hide what only another count shows, as the loss at 6 and 16 threads was
// hidden from a gate that runs on 2 (#447).  Weakening `kTracedNames` to a
// subset would retire the guard the fixture set exists to provide.
TEST_CASE("heursol: the fixture set covers every heuristic that can offer",
          "[heursol][serial][libstdcxx-stream]") {
    std::set<std::string> covered;
    for (const Fixture& fixture : kFixtures) {
        INFO("fixture " << fixture.instance << " " << fixture.suite);
        const auto parsed = offers(traced_fixture(fixture));
        REQUIRE(!parsed.empty());
        for (const auto& offer : parsed) {
            covered.insert(offer.name);
        }
    }
    CHECK(covered == kTracedNames);
}

TEST_CASE("heursol: an accepted offer is what [Heur] reports as found", "[heursol]") {
    const auto lines = traced_solve(3);
    const auto parsed = offers(lines);
    REQUIRE(!parsed.empty());

    // At least one offer was taken — otherwise `accepted` would be
    // trivially satisfiable and the field untested.
    CHECK(std::ranges::any_of(parsed, [](const Offer& o) { return o.accepted; }));

    // Every heuristic that had an offer accepted reported `found=1`.
    std::set<std::string> producers;
    for (const auto& offer : parsed) {
        if (offer.accepted) {
            producers.insert(offer.name);
        }
    }
    for (const auto& name : producers) {
        INFO("heuristic " << name);
        CHECK(log_contains(lines, "[Heur] name=" + name + " "));
        CHECK(std::ranges::any_of(lines, [&](const std::string& l) {
            return l.contains("[Heur] name=" + name + " ") && l.contains("found=1");
        }));
    }
}

// #243: `IncumbentSink` skips `trySolution` for an accepted offer that
// cannot beat HiGHS's incumbent — unless the MIP solution callback is
// active, which `trySolution` runs for every feasible solution, improving
// or not.  So with it active, every accepted offer must reach the callback.
//
// A count of callbacks would not show it: HiGHS's own solutions (B&B,
// RENS/RINS, the trivial heuristics) run the callback too and could make up
// for skipped offers.  So the callbacks are kept in the log's own order,
// as marker lines, and checked per offer.  `on_accept` runs the callback
// inside `trySolution` before it writes the offer's `[HeurSol]` line, on
// the same thread, and at `threads=1` one worker offers at a time — so
// every accepted line must have a callback since the line before it.
// HiGHS's own solutions can still fall into the first line's span, and
// into the span before each dive-time `fpr_lp` line (RENS/RINS and B&B
// run between dives), which only weakens the check there.  The check also
// assumes HiGHS keeps every accepted offer: one that `trySolution` rejects
// as infeasible at its own tolerance runs no callback and fails it, though
// the sink is right — the mechanism to look at first if this ever flakes.
// No sub-MIP may run a chain: it would trace offers, but a sub-MIP never
// runs the callback.  Most of egout's dozens of acceptances do not improve
// the incumbent, so a skip that ignored the callback empties most spans.
TEST_CASE("heursol: the MIP solution callback sees every accepted offer", "[heursol]") {
    static constexpr std::string_view kMarker = "<mip solution callback>";
    struct Capture {
        std::mutex mtx;
        std::vector<std::string> lines;
    };
    Capture capture;
    const ScopedThreadPin pin;

    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    auto cb = [](int callback_type, const std::string& message, const HighsCallbackOutput* /*out*/,
                 HighsCallbackInput* /*in*/, void* user_data) {
        auto* cap = static_cast<Capture*>(user_data);
        std::scoped_lock lock(cap->mtx);
        if (callback_type == kCallbackLogging) {
            cap->lines.emplace_back(message);
        } else if (callback_type == kCallbackMipSolution) {
            cap->lines.emplace_back(kMarker);
        }
    };
    REQUIRE(h.setCallback(HighsCallbackFunctionType(cb), &capture) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipSolution) == HighsStatus::kOk);
    require_option(h, "threads", 1);
    require_option(h, "log_dev_level", 3);
    require_option(h, "mip_heuristic_skip_submip_chain", true);
    // The chain's offers: a long-lived slot's reach HiGHS at the next drain.
    cpu_long_lived_defaults(h);
    select_heuristics(h, "all");
    REQUIRE(h.readModel(instances_dir() + "/egout.mps") == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);

    std::scoped_lock lock(capture.mtx);
    size_t accepted = 0;
    size_t without_callback = 0;
    bool callback_since_line = false;
    for (const auto& line : capture.lines) {
        if (line == kMarker) {
            callback_since_line = true;
            continue;
        }
        const auto offer = offers({line});
        if (offer.empty()) {
            continue;
        }
        if (offer.front().accepted) {
            ++accepted;
            without_callback += callback_since_line ? 0 : 1;
        }
        callback_since_line = false;
    }
    INFO("accepted offers: " << accepted << ", without a callback: " << without_callback);
    REQUIRE(accepted > 1);
    CHECK(without_callback == 0);
}

// The line is `kVerbose`, like `[Heur]` and `[Sequential]`, so it must
// cost a run nothing below `log_dev_level=3`.  Level 2 as well as the
// default, because `kDetailed` is the level immediately below and is the
// one a "turn on some tracing" run would reach for.
// #163: FJ publishes on improvement, not once per attempt.
//
// `FjWorker::run_attempt` used to accumulate a best solution inside upstream
// FJ's callback and offer it once, after `solver.solve()` returned.  That
// made FJ the only one of the four whose publication cadence depends on a
// *gate* rather than on its own search — LocalMIP offers from inside its
// step loop, Scylla from inside its pump loop, and FPR's inner attempts end
// on their own node limit whatever the budget is.  With every effort gate
// disabled, one FJ attempt is the entire dispatch, so all N workers
// published within a millisecond of the deadline: on #113's re-run the
// first incumbent improvement arrived at a median of 29.7 s of a 30 s
// dispatch, and only 1 of 220 dispatches could be classified as having
// finished improving.
//
// The configuration here is that pathology on purpose: the effort ceiling
// and `patience = 0` leave `attempt_budget`, `total_budget` and the stall
// gate all unreachable, so nothing but the clock can end the attempt.  The
// assertion is that offers still arrive at *many distinct* points on the
// worker's own effort axis, which is the mechanism and reads no clock — the
// retired code produced at most one offer per worker slot, all of them at
// that slot's final effort.  A count would need a threshold; distinct
// `effort_at` values per slot cannot be produced at all by a once-per-
// attempt offer.
TEST_CASE("heursol: FJ offers as solutions arrive, not once per attempt", "[heursol]") {
    const auto parsed = offers(traced_time_limited("egout.mps", 0.5, [](Highs& h) {
        select_heuristics(h, "fj");
        // The ceiling, and no stall gate: exactly #113's probe.
        require_option(h, "mip_heuristic_fj_effort", 1e6);
        require_option(h, "mip_heuristic_fj_patience", 0);
    }));

    // Keyed by the `Offer` field's own type, so no narrowing at the insert.
    std::map<long long, std::set<size_t>> effort_points;  // worker slot -> effort_at
    for (const auto& offer : parsed) {
        if (offer.name == "fj") {
            effort_points[offer.worker].insert(offer.effort_at);
        }
    }
    REQUIRE(!effort_points.empty());

    size_t most = 0;
    for (const auto& [worker, points] : effort_points) {
        most = std::max(most, points.size());
    }
    INFO("fj slots offering: " << effort_points.size()
                               << ", most distinct effort_at on one slot: " << most);
    // Once-per-attempt offering gives every slot exactly one point, and the
    // attempt cannot end early here, so >1 on any slot is only reachable by
    // offering during the search.
    CHECK(most > 1);
}

// FJ's lane table (#365) names each slot's lane, `worker % 16`, and only
// with the table on; every other offer carries -1.
TEST_CASE("heursol: FJ offers carry their lane with the lane table on", "[heursol]") {
    for (const bool personas : {false, true}) {
        const auto parsed = offers(solve_capturing_log("egout.mps", [&](Highs& h) {
            require_option(h, "log_dev_level", 3);
            select_heuristics(h, "all");
            require_option(h, "mip_heuristic_fj_personas", personas);
        }));
        REQUIRE(std::ranges::any_of(parsed, [](const Offer& o) { return o.name == "fj"; }));
        for (const Offer& offer : parsed) {
            INFO("personas=" << personas << " name=" << offer.name << " worker=" << offer.worker);
            const long long expected = personas && offer.name == "fj" ? offer.worker % 16 : -1;
            CHECK(offer.lane == expected);
        }
    }
}

TEST_CASE("heursol: absent below log_dev_level 3", "[heursol]") {
    CHECK(count_tagged(traced_solve(0)) == 0);
    CHECK(count_tagged(traced_solve(1)) == 0);
    CHECK(count_tagged(traced_solve(2)) == 0);
    CHECK(count_tagged(traced_solve(3)) > 0);
}
