/* Private pthread adapter shared by cgo and the Python ctypes helper.
 * Python builds this header as a separate DSO. No dependency on liblynx. */
#ifndef LYNX_BINDING_WORKERS_H
#define LYNX_BINDING_WORKERS_H
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#include <process.h>
typedef int lynx_pid_t;
#define lynx_getpid() _getpid()
#else
#include <sys/types.h>
#include <unistd.h>
typedef pid_t lynx_pid_t;
#define lynx_getpid() getpid()
#endif

#ifdef LYNX_WORKER_DSO
#define BINDING_API __attribute__((visibility("default")))
#else
#define BINDING_API static
#endif

typedef void (*binding_task)(void *, uint32_t, size_t, size_t);
typedef struct binding_pool binding_pool;
typedef struct {
    pthread_t thread;
    binding_pool *pool;
    uint32_t id;
} binding_worker;

struct binding_pool {
    pthread_mutex_t dispatch, lock;
    pthread_cond_t start, done;
    lynx_pid_t owner_pid;
    uint32_t created, active, pending;
    uint64_t epoch;
    int stop;
    binding_task task;
    void *arg;
    size_t count;
    binding_worker threads[];
};

static void binding_run(binding_pool *p, uint32_t id) {
    size_t chunk = p->count / p->active, extra = p->count % p->active;
    size_t begin = id * chunk + (id < extra ? id : extra);
    size_t end = begin + chunk + (id < extra);
    if (end > begin) p->task(p->arg, id, begin, end);
}

static void *binding_loop(void *ctx) {
    binding_worker *w = (binding_worker *)ctx;
    binding_pool *p = w->pool;
    uint64_t epoch = 0;
    pthread_mutex_lock(&p->lock);
    for (;;) {
        while (epoch == p->epoch && !p->stop) pthread_cond_wait(&p->start, &p->lock);
        if (p->stop) break;
        epoch = p->epoch;
        if (w->id >= p->active) continue;
        pthread_mutex_unlock(&p->lock);
        binding_run(p, w->id);
        pthread_mutex_lock(&p->lock);
        if (--p->pending == 0) pthread_cond_signal(&p->done);
    }
    pthread_mutex_unlock(&p->lock);
    return NULL;
}

BINDING_API void binding_parallel_for(void *ctx, uint32_t workers, size_t count,
                                      binding_task task, void *arg) {
    if (!task || count == 0) return;
    binding_pool *p = (binding_pool *)ctx;
    if (!p || p->created == 0 || workers <= 1 || count <= 1 || lynx_getpid() != p->owner_pid) {
        task(arg, 0, 0, count);
        return;
    }
    uint32_t eff = workers;
    if (eff > p->created + 1) eff = p->created + 1;
    if ((size_t)eff > count) eff = (uint32_t)count;
    if (eff <= 1) {
        task(arg, 0, 0, count);
        return;
    }
    /* Lynx may request fewer workers for short runs. Concurrent users of
     * the same plan serialize only their parallel sections. */
    pthread_mutex_lock(&p->dispatch);
    pthread_mutex_lock(&p->lock);
    p->active = eff;
    p->pending = eff - 1;
    p->count = count;
    p->arg = arg;
    p->task = task;
    ++p->epoch;
    pthread_cond_broadcast(&p->start);
    pthread_mutex_unlock(&p->lock);
    binding_run(p, 0);
    pthread_mutex_lock(&p->lock);
    while (p->pending) pthread_cond_wait(&p->done, &p->lock);
    p->arg = NULL;
    p->task = NULL;
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->dispatch);
}

BINDING_API void binding_pool_destroy(binding_pool *p) {
    if (!p || lynx_getpid() != p->owner_pid) return;
    pthread_mutex_lock(&p->lock);
    p->stop = 1;
    pthread_cond_broadcast(&p->start);
    pthread_mutex_unlock(&p->lock);
    for (uint32_t i = 0; i < p->created; ++i) pthread_join(p->threads[i].thread, NULL);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->start);
    pthread_mutex_destroy(&p->lock);
    pthread_mutex_destroy(&p->dispatch);
    free(p);
}

BINDING_API binding_pool *binding_pool_create(uint32_t workers) {
    if (workers < 2 || workers > 256) return NULL;
    binding_pool *p = (binding_pool *)calloc(1, sizeof(*p) + (workers - 1) * sizeof(binding_worker));
    if (!p) return NULL;
    p->owner_pid = lynx_getpid();
    if (pthread_mutex_init(&p->dispatch, NULL)) goto fail;
    if (pthread_mutex_init(&p->lock, NULL)) goto dispatch;
    if (pthread_cond_init(&p->start, NULL)) goto lock;
    if (pthread_cond_init(&p->done, NULL)) goto start;
    for (uint32_t i = 1; i < workers; ++i) {
        binding_worker *w = &p->threads[i - 1];
        w->pool = p;
        w->id = i;
        if (pthread_create(&w->thread, NULL, binding_loop, w)) {
            binding_pool_destroy(p);
            return NULL;
        }
        ++p->created;
    }
    return p;
start:
    pthread_cond_destroy(&p->start);
lock:
    pthread_mutex_destroy(&p->lock);
dispatch:
    pthread_mutex_destroy(&p->dispatch);
fail:
    free(p);
    return NULL;
}
#undef lynx_getpid
#undef BINDING_API
#endif
