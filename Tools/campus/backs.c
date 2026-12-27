// Looks around from many places and finds triangles whose back is the nearest thing there (backs.py explains why).
//
// Every place gets a cube of six pictures, RES a multiple of 16 wide. Each picture has two depth buffers: one for what the renderer draws (fronts, and both sides
// of two-sided materials), one for the backs that it leaves out. Where a back is nearer than everything that is drawn, one looks through it.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  // Groups are levels of detail: of a section of a chunk or, with an instance, of a prop. They are drawn while the box is `near` to `far` away.
  const float *box; const float *range; const int32_t *first; int groups;       // first: groups + 1 clusters
  const float *clusterBox; const int64_t *clusterFirst;                          // clusters + 1 triangles
  const float *tri; const uint8_t *mode;                                         // mode 0: one side, 1: both sides, 2: not looked at
} Meshes;

typedef struct { int32_t place; float x, y, z, view; } Hole;                      // a direction in which there is nothing at all, and how much of the view

typedef struct {
  const Meshes *world, *props; const float *inst; const int32_t *instGroup; const float *instBox; int instances;   // instGroup: first group and count
  const float *eyes; const float *reach; const float *limit; int places, res; float eps; int64_t worldTris, tris;
  float *view, *sum, *best; int32_t *bestPlace, *count;
  int next; pthread_mutex_t lock;
  const float *down; Hole *holes; int most, found;                               // voids.py
} Job;

static const float AXES[6][9] = {{1,0,0, 0,0,1, 0,1,0}, {-1,0,0, 0,0,-1, 0,1,0}, {0,1,0, 1,0,0, 0,0,1}, {0,-1,0, 1,0,0, 0,0,-1}, {0,0,1, -1,0,0, 0,1,0}, {0,0,-1, 1,0,0, 0,1,0}};
static const float NEAR = 0.03f;

static inline void fill(const float p[3][3], int R, float *depth, int32_t *who, int32_t id) {
  // In double precision: cut at the near plane, a roof is 200,000 pixels wide, and its front and back have to come to the same depth.
  double x[3], y[3], w[3];
  for (int j = 0; j < 3; j++) { w[j] = 1.0 / p[j][2]; x[j] = (p[j][0] * w[j] * 0.5 + 0.5) * R; y[j] = (p[j][1] * w[j] * 0.5 + 0.5) * R; }
  double area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
  if (fabs(area) < 1e-7) return;
  int xa = (int)fmax(0, ceil(fmin(x[0], fmin(x[1], x[2])) - 0.5)), xb = (int)fmin(R - 1, floor(fmax(x[0], fmax(x[1], x[2])) - 0.5));
  int ya = (int)fmax(0, ceil(fmin(y[0], fmin(y[1], y[2])) - 0.5)), yb = (int)fmin(R - 1, floor(fmax(y[0], fmax(y[1], y[2])) - 0.5));
  if (xa > xb || ya > yb) return;
  // Barycentric coordinates are linear in the picture, and so is 1 / depth.
  double k = 1 / area, ax = -(y[2] - y[1]) * k, ay = (x[2] - x[1]) * k, bx = -(y[0] - y[2]) * k, by = (x[0] - x[2]) * k;
  double px = xa + 0.5, py = ya + 0.5;
  double a0 = ((x[1] - px) * (y[2] - py) - (x[2] - px) * (y[1] - py)) * k, b0 = ((x[2] - px) * (y[0] - py) - (x[0] - px) * (y[2] - py)) * k;
  double q0 = w[2] + a0 * (w[0] - w[2]) + b0 * (w[1] - w[2]), qx = ax * (w[0] - w[2]) + bx * (w[1] - w[2]), qy = ay * (w[0] - w[2]) + by * (w[1] - w[2]);
  float fa = (float)ax, fb = (float)bx, fq = (float)qx;
  for (int j = ya; j <= yb; j++) {
    float a1 = (float)(a0 + ay * (j - ya)), b1 = (float)(b0 + by * (j - ya)), q1 = (float)(q0 + qy * (j - ya));
    float *d = depth + j * R; int32_t *o = who + j * R;
    for (int i = xa; i <= xb; i++) {
      float t = (float)(i - xa), a = a1 + fa * t, b = b1 + fb * t, q = q1 + fq * t;
      if (a < -1e-4f || b < -1e-4f || a + b > 1.0001f) continue;
      if (q > d[i]) { d[i] = q; o[i] = id; }
    }
  }
}

static inline void draw(const float v[3][3], int R, float *drawn, float *back, int32_t *who, int mode, int32_t id) {
  float e1[3] = {v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]}, e2[3] = {v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]};
  float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
  int front = mode == 1 || n[0] * v[0][0] + n[1] * v[0][1] + n[2] * v[0][2] < 0;
  // Smaller than a third of a pixel: nobody would see it
  float size = fmaxf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2], 0), far2 = v[0][0] * v[0][0] + v[0][1] * v[0][1] + v[0][2] * v[0][2];
  if (size * R * R * R * R < 0.02f * far2 * far2) return;
  int N = R * R;
  for (int f = 0; f < 6; f++) {
    const float *a = AXES[f];
    float p[3][3]; int out = 15, close = 0;
    for (int j = 0; j < 3; j++) {
      float z = v[j][0] * a[0] + v[j][1] * a[1] + v[j][2] * a[2], x = v[j][0] * a[3] + v[j][1] * a[4] + v[j][2] * a[5], y = v[j][0] * a[6] + v[j][1] * a[7] + v[j][2] * a[8];
      p[j][0] = x; p[j][1] = y; p[j][2] = z;
      out &= (x > z) | ((x < -z) << 1) | ((y > z) << 2) | ((y < -z) << 3);
      close += z < NEAR;
    }
    if (out || close == 3) continue;
    float *d = (front ? drawn : back) + f * N; int32_t *o = who + (front ? 6 : 0) * (long)N + f * N;
    if (!close) { fill((const float(*)[3])p, R, d, o, id); continue; }
    float q[4][3]; int m = 0;
    for (int j = 0; j < 3; j++) {
      const float *s = p[j], *t = p[(j + 1) % 3]; int in = s[2] >= NEAR, also = t[2] >= NEAR;
      if (in) memcpy(q[m++], s, 12);
      if (in != also) { float k = (NEAR - s[2]) / (t[2] - s[2]); for (int c = 0; c < 2; c++) q[m][c] = s[c] + (t[c] - s[c]) * k; q[m++][2] = NEAR; }
    }
    if (m >= 3) fill((const float(*)[3])q, R, d, o, id);
    if (m == 4) { float r[3][3]; memcpy(r[0], q[0], 12); memcpy(r[1], q[2], 24); fill((const float(*)[3])r, R, d, o, id); }
  }
}

static inline float gap(const float *box, const float *e) {
  float d = 0;
  for (int q = 0; q < 3; q++) { float k = fmaxf(0, fmaxf(box[q] - e[q], e[q] - box[3 + q])); d += k * k; }
  return sqrtf(d);
}

// The farthest thing drawn in each tile of the six pictures, as 1 / depth (0: nothing yet).
enum { TILE = 16 };
static void farthest(const float *drawn, int R, float *tiles) {
  int T = R / TILE;
  for (int f = 0; f < 6; f++) for (int j = 0; j < T; j++) for (int i = 0; i < T; i++) {
    float m = 1e9f;
    for (int y = 0; y < TILE && m > 0; y++) { const float *d = drawn + (long)f * R * R + (long)(j * TILE + y) * R + i * TILE; for (int x = 0; x < TILE; x++) m = fminf(m, d[x]); }
    tiles[(f * T + j) * T + i] = m;
  }
}

/// Is everything in this box behind what has been drawn already?
static inline int hidden(const float *box, const float *E, const float *tiles, int R) {
  int T = R / TILE;
  float c[8][3];
  for (int k = 0; k < 8; k++) for (int q = 0; q < 3; q++) c[k][q] = box[(k >> q & 1) * 3 + q] - E[q];
  for (int f = 0; f < 6; f++) {
    const float *a = AXES[f];
    float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, z0 = 1e9f; int out = 15, close = 0;
    for (int k = 0; k < 8; k++) {
      float z = c[k][0] * a[0] + c[k][1] * a[1] + c[k][2] * a[2], x = c[k][0] * a[3] + c[k][1] * a[4] + c[k][2] * a[5], y = c[k][0] * a[6] + c[k][1] * a[7] + c[k][2] * a[8];
      out &= (x > z) | ((x < -z) << 1) | ((y > z) << 2) | ((y < -z) << 3);
      close += z < 0.1f;
      if (z >= 0.1f) { x0 = fminf(x0, x / z); x1 = fmaxf(x1, x / z); y0 = fminf(y0, y / z); y1 = fmaxf(y1, y / z); z0 = fminf(z0, z); }
    }
    if (out || close == 8) continue;
    if (close) return 0;
    int i0 = (int)fmaxf(0, (x0 * 0.5f + 0.5f) * T), i1 = (int)fminf(T - 1, (x1 * 0.5f + 0.5f) * T), j0 = (int)fmaxf(0, (y0 * 0.5f + 0.5f) * T), j1 = (int)fminf(T - 1, (y1 * 0.5f + 0.5f) * T);
    float w = 1 / z0;
    for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) if (tiles[(f * T + j) * T + i] < w) return 0;
  }
  return 1;
}

/// Finds the directions in which one sees nothing, neither a front nor a back. Only those count that go down more steeply than `down` (a sine): the others may well
/// pass above everything.
static void nothing(Job *J, int place, const float *drawn, const float *back, uint8_t *empty) {
  int R = J->res; long N = (long)R * R;
  for (int f = 0; f < 6; f++) {
    const float *b = back + f * N, *d = drawn + f * N, *a = AXES[f];
    int any = 0;
    for (long c = 0; c < N; c++) any |= empty[c] = b[c] <= 0 && d[c] <= 0;
    if (!any) continue;
    for (int v = 0; v < R; v += TILE) for (int u = 0; u < R; u += TILE) {
      float s[3] = {0, 0, 0}, view = 0; int n = 0;
      for (int j = v > 1 ? v : 1; j < v + TILE && j < R - 1; j++) for (int i = u > 1 ? u : 1; i < u + TILE && i < R - 1; i++) {
        long c = (long)j * R + i;
        if (!empty[c]) continue;
        int m = 0;
        for (int q = -1; q <= 1; q++) for (int p = -1; p <= 1; p++) m += empty[c + q * R + p];
        if (m < 7) continue;
        float x = (i + 0.5f) / R * 2 - 1, y = (j + 0.5f) / R * 2 - 1, l = sqrtf(1 + x * x + y * y), g[3];
        for (int q = 0; q < 3; q++) g[q] = (a[q] + x * a[3 + q] + y * a[6 + q]) / l;
        if (g[1] >= J->down[place]) continue;
        float w = 4.0f / N / (l * l * l);
        for (int q = 0; q < 3; q++) s[q] += w * g[q];
        view += w; n++;
      }
      if (n < 6) continue;
      float l = sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
      pthread_mutex_lock(&J->lock);
      if (J->found < J->most) J->holes[J->found] = (Hole){place, s[0] / l, s[1] / l, s[2] / l, view};
      J->found++;
      pthread_mutex_unlock(&J->lock);
    }
  }
}

typedef struct { float d; int32_t kind, id; } Item;
static int nearer(const void *a, const void *b) { float x = ((const Item *)a)->d, y = ((const Item *)b)->d; return x < y ? -1 : x > y; }

static void *work(void *arg) {
  Job *J = arg;
  int R = J->res; long N = (long)R * R;
  float *tiles = malloc(6 * (R / TILE) * (R / TILE) * 4);
  Item *items = malloc((J->world->first[J->world->groups] + (long)J->instances + 1) * sizeof(Item));
  float *drawn = malloc(6 * N * 4), *back = malloc(6 * N * 4), *weight = calloc(J->tris, 4);
  int32_t *who = malloc(12 * N * 4), *hit = malloc(6 * N * 4);
  uint8_t *seen = malloc(N);
  for (;;) {
    pthread_mutex_lock(&J->lock); int k = J->next++; pthread_mutex_unlock(&J->lock);
    if (k >= J->places) break;
    const float *E = J->eyes + 3 * k; float reach = J->reach[k];
    memset(drawn, 0, 6 * N * 4); memset(back, 0, 6 * N * 4); memset(who, 255, 12 * N * 4);
    const Meshes *W = J->world, *P = J->props;
    int n = 0;
    for (int g = 0; g < W->groups; g++) {
      float d = gap(W->box + 6 * g, E);
      if (d < W->range[2 * g] || d >= W->range[2 * g + 1] || d > reach) continue;
      for (int c = W->first[g]; c < W->first[g + 1]; c++) { float e = gap(W->clusterBox + 6 * c, E); if (e <= reach) items[n++] = (Item){e, 0, c}; }
    }
    for (int i = 0; i < J->instances; i++) { float d = gap(J->instBox + 6 * i, E); if (d <= reach) items[n++] = (Item){d, 1, i}; }
    qsort(items, n, sizeof(Item), nearer);
    // From near to far. Now and then, look what is hidden by now.
    float next = 6; int known = 0;
    for (int h = 0; h < n; h++) {
      float d = items[h].d; int id = items[h].id;
      if (d > next) { farthest(drawn, R, tiles); known = 1; next = d * 1.5f; }
      if (known && hidden(items[h].kind ? J->instBox + 6 * id : W->clusterBox + 6 * id, E, tiles, R)) continue;
      if (!items[h].kind) {
        for (int64_t t = W->clusterFirst[id]; t < W->clusterFirst[id + 1]; t++) {
          if (W->mode[t] == 2) continue;
          const float *p = W->tri + 9 * t; float v[3][3];
          for (int j = 0; j < 3; j++) for (int q = 0; q < 3; q++) v[j][q] = p[3 * j + q] - E[q];
          draw((const float(*)[3])v, R, drawn, back, who, W->mode[t], (int32_t)t);
        }
        continue;
      }
      const float *M = J->inst + 12 * id;
      for (int g = J->instGroup[2 * id]; g < J->instGroup[2 * id] + J->instGroup[2 * id + 1]; g++) {
        if (d < P->range[2 * g] || d >= P->range[2 * g + 1]) continue;
        for (int64_t t = P->clusterFirst[P->first[g]]; t < P->clusterFirst[P->first[g + 1]]; t++) {
          if (P->mode[t] == 2) continue;
          const float *p = P->tri + 9 * t; float v[3][3];
          for (int j = 0; j < 3; j++) for (int q = 0; q < 3; q++) v[j][q] = M[4 * q] * p[3 * j] + M[4 * q + 1] * p[3 * j + 1] + M[4 * q + 2] * p[3 * j + 2] + M[4 * q + 3] - E[q];
          draw((const float(*)[3])v, R, drawn, back, who, P->mode[t], (int32_t)(J->worldTris + t));
        }
      }
    }
    float total = 0; int hits = 0;
    for (int f = 0; f < 6; f++) {
      const float *b = back + f * N, *d = drawn + f * N; const int32_t *o = who + f * N;
      for (long c = 0; c < N; c++) seen[c] = b[c] > 0 && (d[c] <= 0 || 1 / b[c] < 1 / d[c] - J->eps);
      for (int j = 1; j < R - 1; j++) for (int i = 1; i < R - 1; i++) {
        long c = (long)j * R + i;
        if (!seen[c]) continue;
        // Slits of a single pixel are gaps between neighbours, not backs.
        int m = 0;
        for (int q = -1; q <= 1; q++) for (int p = -1; p <= 1; p++) m += seen[c + q * R + p];
        if (m < 6) continue;
        float x = (i + 0.5f) / R * 2 - 1, y = (j + 0.5f) / R * 2 - 1, l = 1 + x * x + y * y, w = 4.0f / N / (l * sqrtf(l));
        int32_t t = o[c];
        if (weight[t] == 0) hit[hits++] = t;
        weight[t] += w; total += w;
      }
    }
    J->view[k] = total;
    if (J->holes && total < J->limit[k]) nothing(J, k, drawn, back, seen);
    pthread_mutex_lock(&J->lock);
    for (int h = 0; h < hits; h++) {
      int32_t t = hit[h]; float w = weight[t];
      if (total < J->limit[k]) { J->sum[t] += w; J->count[t]++; if (w > J->best[t]) { J->best[t] = w; J->bestPlace[t] = k; } }
      weight[t] = 0;
    }
    pthread_mutex_unlock(&J->lock);
  }
  free(drawn); free(back); free(weight); free(who); free(hit); free(seen); free(tiles); free(items);
  return NULL;
}

// Results per triangle, those of the props behind those of the world: the solid angle (steradians) in which its back shows, summed over all
// places and the most from one of them. Places from which more than `limit` is a back lie inside something and do not count.
// With `holes` (room for `most`, or NULL) also the directions with nothing in them; `found` tells how many there were.
void hf_backs(const float *box, const float *range, const int32_t *first, int groups, const float *clusterBox, const int64_t *clusterFirst, const float *tri, const uint8_t *mode, int64_t tris,
              const float *pRange, const int32_t *pFirst, int pGroups, const int64_t *pClusterFirst, const float *pTri, const uint8_t *pMode, int64_t pTris,
              const float *inst, const int32_t *instGroup, const float *instBox, int instances, const float *eyes, const float *reach, const float *limit, int places, int res, float eps, int threads,
              float *view, float *sum, float *best, int32_t *bestPlace, int32_t *count, const float *down, Hole *holes, int most, int32_t *found) {
  Meshes W = {box, range, first, groups, clusterBox, clusterFirst, tri, mode}, P = {NULL, pRange, pFirst, pGroups, NULL, pClusterFirst, pTri, pMode};
  Job J = {&W, &P, inst, instGroup, instBox, instances, eyes, reach, limit, places, res, eps, tris, tris + pTris, view, sum, best, bestPlace, count, 0, .down = down, .holes = holes, .most = most};
  pthread_mutex_init(&J.lock, NULL);
  pthread_t th[32];
  if (threads > 32) threads = 32;
  for (int i = 0; i < threads; i++) pthread_create(&th[i], NULL, work, &J);
  for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
  pthread_mutex_destroy(&J.lock);
  if (found) *found = J.found;
}
