#include "llama-hot.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

#if defined(__x86_64__)
#include <immintrin.h>
static inline void hot_pause() { _mm_pause(); }
#else
static inline void hot_pause() { std::this_thread::yield(); }
#endif
#if defined(__linux__)
#include <pthread.h>
#endif

static int64_t hot_env(const char * name, int64_t def) {
    const char * v = getenv(name);
    return v ? atoll(v) : def;
}

// threads that spin for a while after each job, the caller is thread 0
struct hot_pool {
    int n;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> job { 0 };
    std::atomic<int> left { 0 };
    std::atomic<int> sleeping { 0 };
    std::atomic<bool> stop { false };
    std::mutex mutex;
    std::condition_variable cv;
    void (*fn)(void *, int) = nullptr;
    void * arg = nullptr;

    // barrier inside a job
    std::atomic<int> bar_n { 0 };
    std::atomic<int> bar_gen { 0 };

    static void pin(int ith) {
#if defined(__linux__)
        static const bool on = hot_env("LLAMA_HOT_PIN", 0) != 0;
        if (on) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(2*ith, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
#else
        (void) ith;
#endif
    }

    hot_pool(int n) : n(n) {
        for (int i = 1; i < n; ++i) {
            threads.emplace_back([this, i] { loop(i); });
        }
    }
    ~hot_pool() {
        stop = true;
        wake();
        for (auto & t : threads) {
            t.join();
        }
    }
    void wake() {
        if (sleeping.load() > 0 || stop) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
        woken.fetch_add(1);
    }
    std::atomic<uint64_t> woken { 0 };

    void loop(int ith) {
        pin(ith);
        uint64_t seen = 0;
        while (true) {
            uint32_t spins = 0;
            uint64_t w = woken.load();
            while (job.load(std::memory_order_acquire) == seen && !stop) {
                hot_pause();
                // about 5 ms
                if (++spins == 120000) {
                    if (woken.load() == w) {
                        std::unique_lock<std::mutex> lock(mutex);
                        sleeping.fetch_add(1);
                        cv.wait(lock, [&] { return stop || job.load() != seen || woken.load() != w; });
                        sleeping.fetch_sub(1);
                    }
                    w = woken.load();
                    spins = 0;
                }
            }
            if (stop) {
                return;
            }
            seen = job.load(std::memory_order_acquire);
            fn(arg, ith);
            left.fetch_sub(1, std::memory_order_release);
        }
    }
    void run(void (*f)(void *, int), void * a) {
        fn = f;
        arg = a;
        left.store(n - 1, std::memory_order_relaxed);
        job.fetch_add(1);
        if (sleeping.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
        f(a, 0);
        while (left.load(std::memory_order_acquire) > 0) {
            hot_pause();
        }
    }
    void barrier() {
        const int gen = bar_gen.load(std::memory_order_acquire);
        if (bar_n.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            bar_n.store(0, std::memory_order_relaxed);
            bar_gen.fetch_add(1, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == gen) {
                hot_pause();
            }
        }
    }
};

struct llama_hot::impl {
    struct layer {
        const ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr; // host
        ggml_tensor * b_gate = nullptr, * b_up = nullptr, * b_down = nullptr; // device
        ggml_tensor * map = nullptr;
        std::vector<int32_t> slots; // of each expert, -1: host
        std::vector<int32_t> hot;   // the experts of the slots, ascending
        std::vector<uint64_t> count;
        // balanced batches
        ggml_tensor * host_map = nullptr;                                  // host weight, so that the scheduler starts a split at its reader
        ggml_tensor * t_ids = nullptr, * t_x = nullptr, * t_w = nullptr;   // of the last graph built
        std::vector<int32_t> plan;                                         // e: on the device, -1: host or not used
        bool planned = false;
    };
    // the call of a layer for a number of tokens
    struct part {
        ggml_hot_call call;
        impl * self;
        int il;
        int n_tok;
    };
    struct entry { int tok; int32_t e; float w; };

    const llama_model & model;
    ggml_backend_t backend = nullptr;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> banks;
    std::unordered_map<const ggml_tensor *, int> layer_of;
    ggml_context_ptr ctx, ctx_views;
    ggml_backend_buffer_ptr buf, region;
    std::map<std::pair<int, int>, std::unique_ptr<part>> parts;
    int64_t n_embd = 0, n_ff = 0, n_expert = 0, n_used = 0;
    int max_tokens;
    int max_balanced = 0;
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    // cost of an expert for one token on the host, and of the upload of an expert. Constants, not measured while running: the device and the host round
    // differently, so a placement that depends on timing makes the output differ from run to run
    double us_pair = 14.0, us_upload = 0;
    uint64_t us_bal = 0;
    uint64_t n_bal = 0, n_bal_up = 0, n_bal_host = 0, n_bal_pairs = 0, n_bal_pairs_host = 0;
    std::unique_ptr<hot_pool> pool;
    bool pinned = false;

    // statistics
    uint64_t n_calls = 0, n_calls_hit = 0, n_ids = 0, n_miss = 0, ns_cpu = 0;

    // the job
    const layer * jl = nullptr;
    std::vector<entry> todo;
    std::vector<int> groups; // the first entry of each expert in todo, and the end
    std::vector<uint8_t> has_miss;
    FILE * trace = nullptr;
    int j_tok = 0;
    const float * j_x = nullptr;
    float * j_out = nullptr;
    std::vector<uint8_t> qx, qh;    // quantized inputs of gate and up, and of down
    std::vector<float> h;
    size_t qx_row = 0, qh_row = 0;
    ggml_from_float_t quantize_x = nullptr;
    std::atomic<int> next0 { 0 }, next1 { 0 }, next2 { 0 }, next3 { 0 };

    impl(const llama_model & model) : model(model) {}

    // The device's signal can arrive before the data that it wrote (seen on ANV, with a host barrier before vkCmdSetEvent), so the host
    // marks each word of the arguments and waits until the device has replaced all of them.
    static constexpr uint32_t mark = 0x7fc5a5a5; // a NaN that no input has
    uint64_t n_late = 0, ns_late = 0;

    static bool landed(const uint32_t * p, size_t n) {
        uint32_t any = 0;
        for (size_t i = 0; i < n; ++i) {
            any |= p[i] == mark;
        }
        return any == 0;
    }
    static void set_mark(uint32_t * p, size_t n) {
        std::fill(p, p + n, mark);
    }
    void wait_args(const part & p) {
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint8_t * base = (const uint8_t *) p.call.base;
        const std::pair<size_t, size_t> args[] = { { p.call.off_ids, n_used*p.n_tok }, { p.call.off_w, n_used*p.n_tok }, { p.call.off_x, n_embd*p.n_tok } };
        int64_t t0 = 0;
        for (auto [off, n] : args) {
            while (!landed((const uint32_t *) (base + off), n)) {
                if (t0 == 0) {
                    t0 = ggml_time_us();
                    n_late++;
                } else if (ggml_time_us() - t0 > 2000000) {
                    GGML_ABORT("the arguments of a split MoE layer did not arrive");
                }
                hot_pause();
                std::atomic_thread_fence(std::memory_order_acquire);
            }
        }
        if (t0 != 0) {
            ns_late += (ggml_time_us() - t0)*1000;
        }
    }
    void clear_args(const part & p) {
        uint8_t * base = (uint8_t *) p.call.base;
        set_mark((uint32_t *) (base + p.call.off_ids), n_used*p.n_tok);
        set_mark((uint32_t *) (base + p.call.off_w),   n_used*p.n_tok);
        set_mark((uint32_t *) (base + p.call.off_x),   n_embd*p.n_tok);
    }

    static void serve_fn(void * user) {
        part * p = (part *) user;
        if (p->call.no_call) {
            p->self->serve(*p);
            return;
        }
        p->self->wait_args(*p);
        p->self->serve(*p);
        p->self->clear_args(*p);
    }

    void serve(const part & p) {
        const int64_t t0 = ggml_time_us();
        layer & l = layers[p.il];
        const uint8_t * base = (const uint8_t *) p.call.base;
        const int32_t * ids = (const int32_t *) (base + p.call.off_ids);
        const float   * w   = (const float   *) (base + p.call.off_w);
        j_x   = (const float *) (base + p.call.off_x);
        j_out = (float *) ((uint8_t *) p.call.base + p.call.off_out);
        j_tok = p.n_tok;
        jl    = &l;
        todo.clear();
        for (int t = 0; t < p.n_tok; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int32_t e = ids[t*n_used + k];
                GGML_ASSERT(e >= 0 && e < n_expert);
                if (p.call.no_call) {
                    if (l.plan[e] < 0) {
                        todo.push_back({ t, e, w[t*n_used + k] });
                    }
                    continue;
                }
                l.count[e]++;
                if (l.slots[e] < 0) {
                    todo.push_back({ t, e, w[t*n_used + k] });
                }
            }
        }
        if (trace) {
            const int32_t head[2] = { p.il, p.n_tok };
            fwrite(head, 4, 2, trace);
            fwrite(ids, 4, n_used*p.n_tok, trace);
        }
        // by expert, so that the rows of an expert are read once for all the tokens that use it
        if (p.n_tok > 1) {
            std::stable_sort(todo.begin(), todo.end(), [](const entry & a, const entry & b) { return a.e < b.e; });
        }
        groups.clear();
        for (size_t i = 0; i < todo.size(); ++i) {
            if (i == 0 || todo[i].e != todo[i - 1].e) {
                groups.push_back(i);
            }
        }
        groups.push_back(todo.size());
        if (!p.call.no_call) {
            n_calls++;
            n_ids += p.n_tok*n_used;
            n_miss += todo.size();
        }
        if (todo.empty()) {
            n_calls_hit += !p.call.no_call;
            memset(j_out, 0, sizeof(float)*n_embd*p.n_tok);
            return;
        }
        if (!pinned) {
            hot_pool::pin(0);
            pinned = true;
        }
        next0 = next1 = next2 = next3 = 0;
        const size_t need_h = todo.size()*n_ff;
        if (h.size() < need_h) {
            h.resize(need_h);
        }
        const auto * tx = ggml_get_type_traits_cpu(ggml_get_type_traits_cpu(l.gate->type)->vec_dot_type);
        GGML_ASSERT(ggml_get_type_traits_cpu(l.gate->type)->vec_dot_type == ggml_get_type_traits_cpu(l.up->type)->vec_dot_type);
        qx_row = ggml_row_size(ggml_get_type_traits_cpu(l.gate->type)->vec_dot_type, n_embd);
        qh_row = ggml_row_size(ggml_get_type_traits_cpu(l.down->type)->vec_dot_type, n_ff);
        if (qx.size() < qx_row*p.n_tok)      { qx.resize(qx_row*p.n_tok); }
        if (qh.size() < qh_row*todo.size())  { qh.resize(qh_row*todo.size()); }
        has_miss.assign(p.n_tok, 0);
        for (const entry & e : todo) {
            has_miss[e.tok] = 1;
        }
        quantize_x = tx->from_float;
        pool->run([](void * a, int ith) { ((impl *) a)->work(ith); }, this);
        if (p.call.no_call) {
            us_bal += ggml_time_us() - t0;
        } else {
            ns_cpu += (ggml_time_us() - t0)*1000;
        }
    }

    void work(int ith) {
        GGML_UNUSED(ith);
        const layer & l = *jl;
        const int n_todo = todo.size();
        const auto dot_g = ggml_get_type_traits_cpu(l.gate->type)->vec_dot;
        const auto dot_u = ggml_get_type_traits_cpu(l.up->type)->vec_dot;
        const auto dot_d = ggml_get_type_traits_cpu(l.down->type)->vec_dot;

        for (int t; (t = next0.fetch_add(1, std::memory_order_relaxed)) < j_tok; ) {
            if (has_miss[t]) {
                quantize_x(j_x + t*n_embd, qx.data() + t*qx_row, n_embd);
            }
        }
        pool->barrier();
        // gate, up and swiglu
        const int n_group = (int) groups.size() - 1;
        constexpr int c1 = 32;
        const int nc = (n_ff + c1 - 1)/c1;
        for (int c; (c = next1.fetch_add(1, std::memory_order_relaxed)) < n_group*nc; ) {
            const int j  = c/nc;
            const int r0 = (c%nc)*c1;
            const int r1 = std::min<int>(r0 + c1, n_ff);
            const int32_t e = todo[groups[j]].e;
            const uint8_t * g = (const uint8_t *) l.gate->data + e*l.gate->nb[2];
            const uint8_t * u = (const uint8_t *) l.up->data   + e*l.up->nb[2];
            for (int i = groups[j]; i < groups[j + 1]; ++i) {
                const uint8_t * x = qx.data() + todo[i].tok*qx_row;
                float * out = h.data() + i*n_ff;
                float up[c1];
                for (int r = r0; r < r1; ++r) {
                    dot_g(n_embd, out + r, 0, g + r*l.gate->nb[1], 0, x, 0, 1);
                }
                for (int r = r0; r < r1; ++r) {
                    dot_u(n_embd, up + r - r0, 0, u + r*l.up->nb[1], 0, x, 0, 1);
                }
                for (int r = r0; r < r1; ++r) {
                    out[r] = out[r]/(1.0f + expf(-out[r]))*up[r - r0];
                }
            }
        }
        pool->barrier();
        const auto from_float = ggml_get_type_traits_cpu(ggml_get_type_traits_cpu(l.down->type)->vec_dot_type)->from_float;
        for (int i; (i = next2.fetch_add(1, std::memory_order_relaxed)) < n_todo; ) {
            from_float(h.data() + i*n_ff, qh.data() + i*qh_row, n_ff);
        }
        pool->barrier();
        // down: a chunk of output rows for all the experts, so that each element has one writer and a fixed order of the sum
        const int c3 = 64;
        const int n3 = (n_embd + c3 - 1)/c3;
        for (int c; (c = next3.fetch_add(1, std::memory_order_relaxed)) < n3; ) {
            const int r0 = c*c3;
            const int r1 = std::min<int>(r0 + c3, n_embd);
            for (int t = 0; t < j_tok; ++t) {
                memset(j_out + t*n_embd + r0, 0, sizeof(float)*(r1 - r0));
            }
            for (int i = 0; i < n_todo; ++i) {
                const entry & e = todo[i];
                const uint8_t * d = (const uint8_t *) l.down->data + e.e*l.down->nb[2];
                float * out = j_out + e.tok*n_embd;
                for (int r = r0; r < r1; ++r) {
                    float v;
                    dot_d(n_ff, &v, 0, d + r*l.down->nb[1], 0, qh.data() + i*qh_row, 0, 1);
                    out[r] += v*e.w;
                }
            }
        }
    }

    part * get_part(int il, int n_tok, bool balanced = false) {
        auto & p = parts[{ balanced ? -1 - il : il, n_tok }];
        if (!p) {
            p = std::make_unique<part>();
            p->self = this;
            p->il = il;
            p->n_tok = n_tok;
            ggml_hot_call & c = p->call;
            c = {};
            c.no_call = balanced;
            c.fn = serve_fn;
            c.user = p.get();
            c.base = ggml_backend_buffer_get_base(region.get());
            c.size = ggml_backend_buffer_get_size(region.get());
            const size_t n_ids_max = GGML_PAD(n_used*std::max(max_tokens, max_balanced)*4, 64);
            const size_t n_x_max   = GGML_PAD(n_embd*std::max(max_tokens, max_balanced)*4, 64);
            c.off_ids = 0;
            c.off_w   = n_ids_max;
            c.off_x   = 2*n_ids_max;
            c.off_out = 2*n_ids_max + n_x_max;
            GGML_ASSERT(c.off_out + n_x_max <= c.size);
        }
        return p.get();
    }

    // which of the experts selected by a batch go to the device: both sides should finish at the same time
    void make_plan(layer & l, const int32_t * ids, int n_tok) {
        std::vector<int> n(n_expert, 0);
        for (int i = 0; i < n_tok*n_used; ++i) {
            n[ids[i]]++;
        }
        l.plan.assign(n_expert, -1);
        std::vector<int> cold;
        int pairs = 0;
        for (int e = 0; e < n_expert; ++e) {
            if (n[e] > 0 && l.slots[e] >= 0) {
                l.plan[e] = e;
            } else if (n[e] > 0) {
                cold.push_back(e);
                pairs += n[e];
            }
        }
        std::sort(cold.begin(), cold.end(), [&](int a, int b) { return n[a] > n[b]; });
        size_t k = 0;
        int rest = pairs;
        while (k < cold.size() && (k + 1)*us_upload < rest*us_pair) {
            rest -= n[cold[k]];
            l.plan[cold[k]] = cold[k];
            k++;
        }
        n_bal++;
        n_bal_up += k;
        n_bal_host += cold.size() - k;
        n_bal_pairs += n_tok*n_used;
        n_bal_pairs_host += rest;
    }
};

llama_hot::llama_hot() = default;

std::unique_ptr<llama_hot> llama_hot::create(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
    const char * file = getenv("LLAMA_HOT");
    if (file == nullptr || model.no_alloc()) {
        return nullptr;
    }
    std::unique_ptr<llama_hot> res(new llama_hot());
    res->pimpl = std::make_unique<impl>(model);
    impl & p = *res->pimpl;
    for (ggml_backend_t b : backends) {
        if (ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            p.backend = b;
            break;
        }
    }
    if (p.backend == nullptr) {
        return nullptr;
    }
    int lo = 0, hi = 1 << 30;
    if (const char * r = getenv("LLAMA_HOT_LAYERS")) {
        if (sscanf(r, "%d-%d", &lo, &hi) == 1) {
            hi = lo;
        }
    }
    p.max_tokens = hot_env("LLAMA_HOT_MAX_TOKENS", 287);
    p.max_balanced = hot_env("LLAMA_HOT_BALANCE", 0);
    p.us_pair = hot_env("LLAMA_HOT_USE_NS", 14000)/1000.0;
    p.layers.resize(model.layers.size());

    size_t n_layers = 0;
    struct cand { double score; int il; int e; size_t size; };
    std::vector<cand> cands;
    std::map<int, std::vector<uint64_t>> prof;
    if (strcmp(file, "-") != 0) {
        std::ifstream f(file);
        if (!f) {
            throw std::runtime_error(format("cannot read LLAMA_HOT=%s", file));
        }
        for (std::string line; std::getline(f, line); ) {
            std::istringstream s(line);
            int il;
            if (s >> il) {
                for (uint64_t c; s >> c; ) {
                    prof[il].push_back(c);
                }
            }
        }
    }
    for (int il = lo; il <= hi && il < (int) model.layers.size(); ++il) {
        const auto & ml = model.layers[il];
        auto & l = p.layers[il];
        auto host = [](const ggml_tensor * t) { return t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer); };
        if (!host(ml.ffn_gate_exps) || !host(ml.ffn_up_exps) || !host(ml.ffn_down_exps)) {
            continue;
        }
        l.gate = ml.ffn_gate_exps;
        l.up   = ml.ffn_up_exps;
        l.down = ml.ffn_down_exps;
        p.n_embd   = l.gate->ne[0];
        p.n_ff     = l.gate->ne[1];
        p.n_expert = l.gate->ne[2];
        p.n_used   = model.hparams.n_expert_used(il);
        l.slots.assign(p.n_expert, -1);
        l.count.assign(p.n_expert, 0);
        double sum = 0;
        for (uint64_t c : prof[il]) {
            sum += c;
        }
        for (int e = 0; e < p.n_expert; ++e) {
            const size_t size = l.gate->nb[2] + l.up->nb[2] + l.down->nb[2];
            const double c = e < (int) prof[il].size() && sum > 0 ? prof[il][e]/sum : 0;
            // without a count: the lower experts first
            cands.push_back({ (c + 1e-9*(p.n_expert - e)/p.n_expert)/size, il, e, size });
        }
        n_layers++;
    }
    if (n_layers == 0) {
        return nullptr;
    }
    std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.score > b.score; });
    size_t budget = hot_env("LLAMA_HOT_MIB", 0)*1024*1024;
    size_t used = 0;
    for (const auto & c : cands) {
        if (used + c.size > budget) {
            continue;
        }
        used += c.size;
        p.layers[c.il].hot.push_back(c.e);
    }

    ggml_init_params params = { ggml_tensor_overhead()*(4*p.layers.size() + 8), nullptr, true };
    p.ctx.reset(ggml_init(params));
    p.ctx_views.reset(ggml_init(ggml_init_params { ggml_tensor_overhead()*8, nullptr, true }));
    int n_hot = 0;
    for (int il = 0; il < (int) p.layers.size(); ++il) {
        auto & l = p.layers[il];
        if (l.gate == nullptr) {
            continue;
        }
        std::sort(l.hot.begin(), l.hot.end());
        n_hot += l.hot.size();
        // at least one slot, so that every layer has the same graph
        const int64_t n = std::max<int64_t>(1, l.hot.size());
        for (auto [w, b] : { std::pair<const ggml_tensor *, ggml_tensor **>{ l.gate, &l.b_gate }, { l.up, &l.b_up }, { l.down, &l.b_down } }) {
            *b = ggml_new_tensor_3d(p.ctx.get(), w->type, w->ne[0], w->ne[1], n);
            ggml_format_name(*b, "%s.hot", w->name);
            p.banks[w] = *b;
            p.layer_of[w] = il;
        }
        l.map = ggml_new_tensor_1d(p.ctx.get(), GGML_TYPE_I32, p.n_expert);
        ggml_format_name(l.map, "hot_map-%d", il);
    }
    p.buf.reset(ggml_backend_alloc_ctx_tensors(p.ctx.get(), p.backend));
    if (!p.buf) {
        throw std::runtime_error("failed to allocate the hot experts");
    }
    ggml_backend_buffer_set_usage(p.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & l : p.layers) {
        if (l.gate == nullptr) {
            continue;
        }
        for (size_t s = 0; s < l.hot.size(); ++s) {
            const int32_t e = l.hot[s];
            l.slots[e] = s;
            for (auto [w, b] : { std::pair<const ggml_tensor *, ggml_tensor *>{ l.gate, l.b_gate }, { l.up, l.b_up }, { l.down, l.b_down } }) {
                ggml_backend_tensor_set(b, (const uint8_t *) w->data + e*w->nb[2], s*b->nb[2], b->nb[2]);
            }
        }
        ggml_backend_tensor_set(l.map, l.slots.data(), 0, ggml_nbytes(l.map));
    }
    if (p.max_balanced > 0) {
        p.ctx_host.reset(ggml_init(ggml_init_params { ggml_tensor_overhead()*(p.layers.size() + 1), nullptr, true }));
        for (int il = 0; il < (int) p.layers.size(); ++il) {
            if (p.layers[il].gate) {
                p.layers[il].host_map = ggml_new_tensor_2d(p.ctx_host.get(), GGML_TYPE_I32, 1, p.n_expert);
                ggml_format_name(p.layers[il].host_map, "hot_host_map-%d", il);
                const auto & l = p.layers[il];
                // GB/s of a queued copy from pinned memory (finding 32)
                p.us_upload = (l.gate->nb[2] + l.up->nb[2] + l.down->nb[2])/hot_env("LLAMA_HOT_UPLOAD_MBPS", 18800)*1.0;
            }
        }
        p.buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(p.ctx_host.get(), ggml_backend_cpu_buffer_type()));
        ggml_backend_buffer_set_usage(p.buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(p.buf_host.get(), 0);
    }
    const int n_tok_max = std::max(p.max_tokens, p.max_balanced);
    const size_t region = 2*GGML_PAD(p.n_used*n_tok_max*4, 64) + 2*GGML_PAD(p.n_embd*n_tok_max*4, 64);
    p.region.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(p.backend)), region));
    if (!p.region) {
        throw std::runtime_error("failed to allocate the host region of the split experts");
    }
    impl::set_mark((uint32_t *) ggml_backend_buffer_get_base(p.region.get()), region/4);
    if (const char * f = getenv("LLAMA_HOT_TRACE_IDS")) {
        p.trace = fopen(f, "wb");
    }
    p.pool = std::make_unique<hot_pool>(hot_env("LLAMA_HOT_THREADS", 8));
    LLAMA_LOG_WARN("%s: %zu layers, %d of %zu experts on the device, %.1f MiB, %d threads\n", __func__, n_layers, n_hot, n_layers*p.n_expert,
        ggml_backend_buffer_get_size(p.buf.get())/1048576.0, p.pool->n);
    return res;
}

llama_hot::~llama_hot() {
    if (!pimpl) {
        return;
    }
    const impl & p = *pimpl;
    LLAMA_LOG_WARN("hot: %llu calls, %.1f%% without a miss, %llu ids, %.2f%% hits, %.1f us CPU per call with misses, %llu late (%.1f us)\n", (unsigned long long) p.n_calls,
        100.0*p.n_calls_hit/std::max<uint64_t>(1, p.n_calls), (unsigned long long) p.n_ids, 100.0*(p.n_ids - p.n_miss)/std::max<uint64_t>(1, p.n_ids),
        p.ns_cpu/1e3/std::max<uint64_t>(1, p.n_calls - p.n_calls_hit), (unsigned long long) p.n_late, p.ns_late/1e3/std::max<uint64_t>(1, p.n_late));
    if (p.n_bal > 0) {
        LLAMA_LOG_WARN("hot: %llu balanced calls, mean %.1f experts uploaded, %.1f computed by the host (%.1f%% of the uses), %.2f us per use\n", (unsigned long long) p.n_bal,
            (double) p.n_bal_up/p.n_bal, (double) p.n_bal_host/p.n_bal, 100.0*p.n_bal_pairs_host/p.n_bal_pairs, (double) p.us_bal/std::max<uint64_t>(1, p.n_bal_pairs_host));
    }
    if (p.trace) {
        fclose(p.trace);
    }
    if (const char * file = getenv("LLAMA_HOT_DUMP")) {
        std::ofstream f(file);
        for (size_t il = 0; il < p.layers.size(); ++il) {
            if (p.layers[il].gate == nullptr) {
                continue;
            }
            f << il;
            for (uint64_t c : p.layers[il].count) {
                f << ' ' << c;
            }
            f << '\n';
        }
    }
}

bool llama_hot::active(const llm_graph_context & g, int32_t il) const {
    return il >= 0 && il < (int) pimpl->layers.size() && pimpl->layers[il].gate != nullptr && (g.cparams.cb_eval == nullptr || getenv("LLAMA_HOT_CB")) &&
        g.ubatch.n_tokens >= 1 && (int) g.ubatch.n_tokens <= pimpl->max_tokens && g.loras->empty();
}

ggml_tensor * llama_hot::build_call(const llm_graph_context & g, int32_t il, ggml_tensor * selected, ggml_tensor * x, ggml_tensor * weights) const {
    const auto & l = pimpl->layers[il];
    GGML_ASSERT(selected->ne[0] == pimpl->n_used && ggml_nelements(x) == pimpl->n_embd*selected->ne[1]);
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(g.ctx0, x);
    }
    ggml_tensor * args[] = { selected, l.map, x, weights };
    ggml_tensor * res = ggml_custom_4d(g.ctx0, GGML_TYPE_I32, selected->ne[0], selected->ne[1], 1, 1, args, 4, nullptr, 1,
        const_cast<char *>("ggml_internal_hot_call"));
    const ggml_hot_call * call = &pimpl->get_part(il, selected->ne[1])->call;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &call, sizeof(call));
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend);
    g.cb(res, "ffn_moe_hot_call", il);
    return res;
}

ggml_tensor * llama_hot::build_add(const llm_graph_context & g, ggml_tensor * sum, ggml_tensor * call) const {
    ggml_tensor * res = ggml_custom_inplace(g.ctx0, sum, &call, 1, nullptr, 1, const_cast<char *>("ggml_internal_hot_add"));
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &call->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(void *));
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend);
    return res;
}

ggml_tensor * llama_hot::bank(const ggml_tensor * w) const {
    return pimpl->banks.at(w);
}

int64_t llama_hot::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) const {
    const auto it = pimpl->layer_of.find(w);
    if (it == pimpl->layer_of.end() || backend != pimpl->backend) {
        return 0;
    }
    const auto & slots = pimpl->layers[it->second].slots;
    if (slots[e] < 0) {
        return 0;
    }
    int64_t n = 1;
    while (e + n <= last && slots[e + n] == slots[e] + n) {
        n++;
    }
    ggml_tensor * bank = pimpl->banks.at(w);
    ggml_reset(pimpl->ctx_views.get());
    ggml_tensor * vs = ggml_view_3d(pimpl->ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
    ggml_tensor * vd = ggml_view_3d(pimpl->ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
    ggml_backend_view_init(vs);
    ggml_backend_view_init(vd);
    ggml_backend_tensor_copy_async(backend, backend, vs, vd);
    return n;
}

bool llama_hot::balanced(const llm_graph_context & g, int32_t il) const {
    return il >= 0 && il < (int) pimpl->layers.size() && pimpl->layers[il].gate != nullptr && (g.cparams.cb_eval == nullptr || getenv("LLAMA_HOT_CB")) &&
        (int) g.ubatch.n_tokens > pimpl->max_tokens && (int) g.ubatch.n_tokens <= pimpl->max_balanced && g.loras->empty();
}

ggml_tensor * llama_hot::build_balanced(const llm_graph_context & g, int32_t il, ggml_tensor * selected, ggml_tensor * x, ggml_tensor * weights) const {
    auto & l = pimpl->layers[il];
    // read by the copy callback, before the split of the experts
    l.t_ids = ggml_cont(g.ctx0, selected);
    l.t_x   = ggml_is_contiguous(x) ? x : ggml_cont(g.ctx0, x);
    l.t_w   = weights;
    ggml_build_forward_expand(g.gf, l.t_ids);
    ggml_build_forward_expand(g.gf, l.t_x);
    const int64_t n_tok = selected->ne[1];
    ggml_tensor * slots = ggml_get_rows(g.ctx0, l.host_map, ggml_reshape_1d(g.ctx0, l.t_ids, pimpl->n_used*n_tok));
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend);
    g.cb(slots, "ffn_moe_hot_slots", il);
    ggml_build_forward_expand(g.gf, slots);
    return ggml_reshape_2d(g.ctx0, slots, pimpl->n_used, n_tok);
}

ggml_tensor * llama_hot::build_balanced_add(const llm_graph_context & g, int32_t il, ggml_tensor * sum, ggml_tensor * slots) const {
    // the inputs are arguments, so that they are alive when the callback reads them
    auto & l = pimpl->layers[il];
    ggml_tensor * args[] = { slots, l.t_ids, l.t_x, l.t_w };
    ggml_tensor * res = ggml_custom_inplace(g.ctx0, sum, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_hot_add"));
    const ggml_hot_call * call = &pimpl->get_part(il, slots->ne[1], true)->call;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &call, sizeof(call));
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend);
    return res;
}

bool llama_hot::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) const {
    impl & p = *pimpl;
    if (p.max_balanced <= 0) {
        return false;
    }
    // the map comes first, because its reader starts the split
    for (auto & l : p.layers) {
        if (l.host_map != src || src == nullptr) {
            continue;
        }
        const int n_tok = l.t_ids->ne[1];
        const ggml_hot_call & c = p.get_part(&l - p.layers.data(), n_tok, true)->call;
        uint8_t * base = (uint8_t *) c.base;
        ggml_backend_tensor_get_async(backend, l.t_ids, base + c.off_ids, 0, ggml_nbytes(l.t_ids));
        ggml_backend_tensor_get_async(backend, l.t_w,   base + c.off_w,   0, ggml_nbytes(l.t_w));
        ggml_backend_tensor_get_async(backend, l.t_x,   base + c.off_x,   0, ggml_nbytes(l.t_x));
        ggml_backend_synchronize(backend);
        p.make_plan(l, (const int32_t *) (base + c.off_ids), n_tok);
        memcpy(l.host_map->data, l.plan.data(), ggml_nbytes(l.host_map));
        ggml_backend_tensor_set_async(backend, dst, l.host_map->data, 0, ggml_nbytes(l.host_map));
        l.planned = true;
        return true;
    }
    const auto it = p.layer_of.find(src);
    if (it == p.layer_of.end() || !p.layers[it->second].planned) {
        return false;
    }
    auto & l = p.layers[it->second];
    const size_t size = src->nb[2];
    for (int64_t e = 0; e < p.n_expert; ) {
        if (l.plan[e] < 0) {
            e++;
            continue;
        }
        int64_t last = e;
        while (last + 1 < p.n_expert && l.plan[last + 1] >= 0) {
            last++;
        }
        while (e <= last) {
            int64_t n = copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                n = 1;
                while (e + n <= last && l.slots[e + n] < 0) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + e*size, e*size, n*size);
            }
            e += n;
        }
    }
    return true;
}

void llama_hot::wake() const {
    for (auto & l : pimpl->layers) {
        l.planned = false;
    }
    pimpl->pool->wake();
}
