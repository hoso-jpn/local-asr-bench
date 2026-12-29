// 全モデルに同じ方法で「どの段階が、CPU と GPU のどちらで動いたか」を測るための記録係。
// ggml のグラフ実行を LD_PRELOAD で外から包み、開始・終了の時刻と、計算が載った装置を書き出す。
// CrispASR と ggml のソースは変えない。
// 作り方: gcc -O2 -shared -fPIC -I<ggml/include> stage_probe.c -o stage_probe.so -ldl
// 出力（STAGE_PROBE_OUT）: 開始秒 終了秒 ノード数 GPUノード数 CPUノード数 最後のノード名（時計は CLOCK_MONOTONIC）
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ggml-backend.h"
#include "ggml.h"

static __thread int depth = 0;
static FILE *out;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int is_view_op(const struct ggml_tensor *t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE;
}

static void record(double a, double b, ggml_backend_sched_t s, ggml_backend_t be, struct ggml_cgraph *g) {
    int n = ggml_graph_n_nodes(g), gpu = 0, cpu = 0;
    for (int i = 0; i < n; i++) {
        struct ggml_tensor *t = ggml_graph_node(g, i);
        if (is_view_op(t)) continue;  // 計算を伴わない
        ggml_backend_t x = s ? ggml_backend_sched_get_tensor_backend(s, t) : be;
        if (!x) continue;
        if (strncmp(ggml_backend_name(x), "CUDA", 4) == 0) gpu++; else cpu++;
    }
    if (!out) out = fopen(getenv("STAGE_PROBE_OUT"), "w");
    const char *name = n ? ggml_graph_node(g, n - 1)->name : "";
    fprintf(out, "%.6f\t%.6f\t%d\t%d\t%d\t%s\n", a, b, n, gpu, cpu, name);
    fflush(out);
}

#define WRAP(fn, htype, sched, backend, sync)                                        \
    enum ggml_status fn(htype h, struct ggml_cgraph *g) {                             \
        static enum ggml_status (*real)(htype, struct ggml_cgraph *);                 \
        if (!real) real = (enum ggml_status(*)(htype, struct ggml_cgraph *))dlsym(RTLD_NEXT, #fn); \
        if (depth || !getenv("STAGE_PROBE_OUT")) return real(h, g);                   \
        depth++;                                                                      \
        double a = now();                                                             \
        enum ggml_status r = real(h, g);                                              \
        sync(h);                                                                      \
        double b = now();                                                             \
        record(a, b, sched, backend, g);                                              \
        depth--;                                                                      \
        return r;                                                                     \
    }

WRAP(ggml_backend_sched_graph_compute, ggml_backend_sched_t, h, NULL, ggml_backend_sched_synchronize)
WRAP(ggml_backend_sched_graph_compute_async, ggml_backend_sched_t, h, NULL, ggml_backend_sched_synchronize)
WRAP(ggml_backend_graph_compute, ggml_backend_t, NULL, h, ggml_backend_synchronize)
WRAP(ggml_backend_graph_compute_async, ggml_backend_t, NULL, h, ggml_backend_synchronize)
