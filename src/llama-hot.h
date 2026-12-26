#pragma once

#include "ggml-backend.h"

#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// Research (Moonshot session 11): a static split of the experts of MoE layers in host memory. The hot experts of each layer have a copy on the
// device. In small ubatches the device looks up the selected experts in its graph and computes the hot ones, while a thread pool computes the
// others from host memory. The device waits for the pool inside its command buffer, so the graph has no splits (see ggml_hot_call).
//
// LLAMA_HOT=FILE       counts of a routing profile, one line per layer: "layer count_0 .. count_n". "-": no profile, the first experts
// LLAMA_HOT_MIB=N      budget of the device copies
// LLAMA_HOT_LAYERS=a-b only these layers (default: all with experts in host memory)
// LLAMA_HOT_DUMP=FILE  write the counts of this run at exit
// LLAMA_HOT_THREADS=N, LLAMA_HOT_PIN=1 (one thread per physical core from CPU 0 on), LLAMA_HOT_MAX_TOKENS=N (default 287, one less than the offload threshold)
class llama_hot {
public:
    // nullptr if not enabled
    static std::unique_ptr<llama_hot> create(const llama_model & model, const std::vector<ggml_backend_t> & backends);
    ~llama_hot();

    bool active(const llm_graph_context & g, int32_t il) const;

    // the slots of the selected experts in the banks; the host starts with its experts when the device computes this node
    ggml_tensor * build_call(const llm_graph_context & g, int32_t il, ggml_tensor * selected, ggml_tensor * x, ggml_tensor * weights) const;
    // sum of the experts of the device plus the sum of those of the host
    ggml_tensor * build_add(const llm_graph_context & g, ggml_tensor * sum, ggml_tensor * call) const;

    ggml_tensor * bank(const ggml_tensor * w) const;

    // for large batches, as llama_moe_cache::copy_experts
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) const;

    // larger batches (LLAMA_HOT_BALANCE=N, up to N tokens): the graph is split before the experts, and the host decides from the selected experts
    // which of them the device gets (the resident ones and those with many tokens) and which it computes meanwhile
    bool balanced(const llm_graph_context & g, int32_t il) const;
    ggml_tensor * build_balanced(const llm_graph_context & g, int32_t il, ggml_tensor * selected, ggml_tensor * x, ggml_tensor * weights) const;
    ggml_tensor * build_balanced_add(const llm_graph_context & g, int32_t il, ggml_tensor * sum, ggml_tensor * slots) const;
    // the copy callback of the scheduler, false if src does not belong to a balanced layer
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) const;

    // wake the threads before a graph
    void wake() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
    llama_hot();
};
