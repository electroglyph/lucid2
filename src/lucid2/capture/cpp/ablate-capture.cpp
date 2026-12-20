// ablate-capture: run each prompt from a JSONL file through a GGUF model and dump
// last-token residual-stream activations as little-endian float32 (n_prompts x n_points x n_embd).
//
// Captured points per prompt (n_points = 2 * n_layer + 1):
//   2*il     pre-attention stream entering layer il
//   2*il+1   pre-FFN stream entering layer il
//   2*n_layer unused (zeros)
//
// Optional --capture-even-prefix <name-> and --capture-odd-prefix <name-> override tensor matching
// at runtime for architectures with non-standard graph tensor names.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct capture_state {
    int n_layer = 0;
    int n_embd  = 0;
    std::string custom_even_prefix;
    std::string custom_odd_prefix;
    std::vector<float> row;          // n_points * n_embd for the current prompt
    std::vector<uint8_t> seen;       // which points were filled
    bool logged_shape = false;
};

static int layer_of(const char * name, size_t plen) {
    char * end = nullptr;
    const long il = strtol(name + plen, &end, 10);
    return (end != name + plen && *end == '\0') ? (int) il : -1;
}

static int point_index(const char * name, const capture_state * st) {
    const int n_layer = st->n_layer;
    if (!st->custom_even_prefix.empty()) {
        const size_t n = st->custom_even_prefix.size();
        if (strncmp(name, st->custom_even_prefix.c_str(), n) == 0) {
            const int il = layer_of(name, n);
            if (il >= 0 && il < n_layer) return 2 * il;
        }
    }
    if (!st->custom_odd_prefix.empty()) {
        const size_t n = st->custom_odd_prefix.size();
        if (strncmp(name, st->custom_odd_prefix.c_str(), n) == 0) {
            const int il = layer_of(name, n);
            if (il >= 0 && il < n_layer) return 2 * il + 1;
        }
    }
    if (strncmp(name, "hc_attn_pre-", 12) == 0) {
        const int il = layer_of(name, 12); if (il < 0) return -1;
        return il < n_layer ? 2 * il : -1;
    }
    if (strncmp(name, "hc_ffn_pre-", 11) == 0) {
        const int il = layer_of(name, 11); if (il < 0) return -1;
        return il < n_layer ? 2 * il + 1 : -1;
    }
    if (strncmp(name, "attn_residual-", 14) == 0) {
        const int il = layer_of(name, 14); if (il < 0) return -1;
        return il < n_layer ? 2 * il + 1 : -1;
    }
    if (strncmp(name, "ffn_inp-", 8) == 0) {
        const int il = layer_of(name, 8); if (il < 0) return -1;
        return il < n_layer ? 2 * il + 1 : -1;
    }
    if (strncmp(name, "l_out-", 6) == 0) {
        const int il = layer_of(name, 6); if (il < 0) return -1;
        return il + 1 < n_layer ? 2 * (il + 1) : -1;
    }
    return -1;
}

static bool capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (capture_state *) user_data;
    const int idx = point_index(t->name, st);
    if (ask) {
        return idx >= 0;
    }
    if (idx < 0) {
        return true;
    }
    if (t->ne[0] != st->n_embd || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
        LOG_ERR("unexpected tensor %s: type %s ne %lld %lld %lld %lld\n", t->name, ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        return false;
    }
    if (!st->logged_shape) {
        LOG_INF("first capture %s: type %s ne %lld %lld %lld %lld nb %zu %zu %zu %zu\n", t->name, ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
        st->logged_shape = true;
    }
    const size_t offset = (t->ne[1] - 1) * t->nb[1] + (t->ne[2] - 1) * t->nb[2] + (t->ne[3] - 1) * t->nb[3];
    float * dst = st->row.data() + (size_t) idx * st->n_embd;
    if (t->type == GGML_TYPE_F32) {
        GGML_ASSERT(t->nb[0] == sizeof(float));
        ggml_backend_tensor_get(t, dst, offset, st->n_embd * sizeof(float));
    } else {
        GGML_ASSERT(t->nb[0] == sizeof(ggml_fp16_t));
        std::vector<ggml_fp16_t> tmp(st->n_embd);
        ggml_backend_tensor_get(t, tmp.data(), offset, st->n_embd * sizeof(ggml_fp16_t));
        for (int i = 0; i < st->n_embd; ++i) {
            dst[i] = ggml_fp16_to_fp32(tmp[i]);
        }
    }
    st->seen[idx] = 1;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string in_path, out_path, even_prefix, odd_prefix;
    std::vector<char *> rest;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--capture-in") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--capture-out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--capture-even-prefix") == 0 && i + 1 < argc) {
            even_prefix = argv[++i];
        } else if (strcmp(argv[i], "--capture-odd-prefix") == 0 && i + 1 < argc) {
            odd_prefix = argv[++i];
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (in_path.empty() || out_path.empty()) {
        fprintf(stderr, "need --capture-in and --capture-out\n");
        return 1;
    }

    capture_state st;
    st.custom_even_prefix = even_prefix;
    st.custom_odd_prefix  = odd_prefix;

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    params.cb_eval = capture_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("failed to init\n");
        return 1;
    }

    st.n_layer = llama_model_n_layer(model);
    st.n_embd  = llama_model_n_embd(model);
    const int n_points = 2 * st.n_layer + 1;
    st.row.resize((size_t) n_points * st.n_embd);
    st.seen.resize(n_points);
    LOG_INF("n_layer %d n_embd %d n_points %d\n", st.n_layer, st.n_embd, n_points);

    std::vector<std::string> prompts;
    {
        std::ifstream f(in_path);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty()) {
                prompts.push_back(nlohmann::json::parse(line).at("text").get<std::string>());
            }
        }
    }
    LOG_INF("%zu prompts\n", prompts.size());

    FILE * out = fopen(out_path.c_str(), "wb");
    if (!out) {
        LOG_ERR("cannot open %s\n", out_path.c_str());
        return 1;
    }

    const int64_t t0 = ggml_time_us();
    for (size_t p = 0; p < prompts.size(); ++p) {
        std::vector<llama_token> tokens = common_tokenize(ctx, prompts[p], false, true);
        if (p == 0) {
            std::string dbg;
            for (auto t : tokens) {
                dbg += std::to_string(t) + " ";
            }
            LOG_INF("prompt 0 tokens (%zu): %s\n", tokens.size(), dbg.c_str());
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fill(st.seen.begin(), st.seen.end(), 0);
        std::fill(st.row.begin(), st.row.end(), 0.0f);
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()))) {
            LOG_ERR("decode failed on prompt %zu\n", p);
            return 1;
        }
        llama_synchronize(ctx);
        if (p == 0) {
            std::string missing;
            for (int i = 0; i < n_points; ++i) {
                if (!st.seen[i]) { missing += std::to_string(i) + " "; }
            }
            if (!missing.empty()) {
                LOG_WRN("points not emitted by this graph (tolerated unless ffn_inp): %s\n", missing.c_str());
            }
        }
        for (int il = 0; il < st.n_layer; ++il) {
            const int i = 2 * il + 1;
            if (!st.seen[i]) {
                LOG_ERR("prompt %zu: ffn_inp point %d (layer %d) was not captured\n", p, i, il);
                return 1;
            }
        }
        fwrite(st.row.data(), sizeof(float), st.row.size(), out);
        if ((p + 1) % 50 == 0 || p + 1 == prompts.size()) {
            const double s = (ggml_time_us() - t0) / 1e6;
            LOG_INF("captured %zu/%zu (%.1fs)\n", p + 1, prompts.size(), s);
        }
    }
    fclose(out);

    llama_backend_free();
    return 0;
}
