// Ray casting, rasterising, noise and distance fields for the character baker. Compiled on first use by native.py.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float x, y, z; } V3;
static inline V3 v3(float x, float y, float z) { V3 r = {x, y, z}; return r; }
static inline V3 add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V3 sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V3 mul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline V3 norm(V3 a) { float l = sqrtf(dot(a, a)); return l > 1e-20f ? mul(a, 1 / l) : a; }

// ---- threads ----
typedef void (*Body)(void *ctx, long begin, long end);
typedef struct { Body body; void *ctx; long n, chunk; long *next; } Task;
static void *run(void *p) {
  Task *t = p;
  for (;;) {
    long b = __atomic_fetch_add(t->next, t->chunk, __ATOMIC_RELAXED);
    if (b >= t->n) return 0;
    long e = b + t->chunk < t->n ? b + t->chunk : t->n;
    t->body(t->ctx, b, e);
  }
}
static void parallel(Body body, void *ctx, long n, long chunk) {
  enum { N = 7 };
  long next = 0;
  Task t = {body, ctx, n, chunk, &next};
  pthread_t th[N];
  for (int i = 0; i < N; i++) pthread_create(&th[i], 0, run, &t);
  for (int i = 0; i < N; i++) pthread_join(th[i], 0);
}

// ---- bounding volume hierarchy over triangles ----
typedef struct { float lo[3], hi[3]; int left, count; } Node;   // count > 0: leaf that starts at left; otherwise children left and left + 1
typedef struct { Node *nodes; int used, ntri; int *order; V3 *p; } BVH;

typedef struct { float lo[3], hi[3], c[3]; } Box;
static void grow(float *lo, float *hi, const float *a, const float *b) {
  for (int k = 0; k < 3; k++) { if (a[k] < lo[k]) lo[k] = a[k]; if (b[k] > hi[k]) hi[k] = b[k]; }
}
static float half_area(const float *lo, const float *hi) {
  float a = hi[0] - lo[0], b = hi[1] - lo[1], c = hi[2] - lo[2];
  return a * b + b * c + c * a;
}
static void split(BVH *b, Box *box, int node, int begin, int end) {
  Node *n = &b->nodes[node];
  float cl[3] = {1e30f, 1e30f, 1e30f}, ch[3] = {-1e30f, -1e30f, -1e30f};
  for (int k = 0; k < 3; k++) { n->lo[k] = 1e30f; n->hi[k] = -1e30f; }
  for (int i = begin; i < end; i++) { Box *q = &box[b->order[i]]; grow(n->lo, n->hi, q->lo, q->hi); grow(cl, ch, q->c, q->c); }
  int count = end - begin, axis = 0;
  for (int k = 1; k < 3; k++) if (ch[k] - cl[k] > ch[axis] - cl[axis]) axis = k;
  float ext = ch[axis] - cl[axis];
  if (count <= 4 || ext < 1e-9f) { n->left = begin; n->count = count; return; }
  enum { B = 16 };
  float lo[B][3], hi[B][3]; int c[B] = {0};
  for (int i = 0; i < B; i++) for (int k = 0; k < 3; k++) { lo[i][k] = 1e30f; hi[i][k] = -1e30f; }
  for (int i = begin; i < end; i++) {
    Box *q = &box[b->order[i]];
    int s = (int)((q->c[axis] - cl[axis]) / ext * B); if (s > B - 1) s = B - 1;
    c[s]++; grow(lo[s], hi[s], q->lo, q->hi);
  }
  float best = 1e30f, right[B]; int cut = -1;
  float l[3] = {1e30f, 1e30f, 1e30f}, h[3] = {-1e30f, -1e30f, -1e30f}; int m = 0;
  for (int i = B - 1; i > 0; i--) { grow(l, h, lo[i], hi[i]); m += c[i]; right[i] = m ? half_area(l, h) * m : 0; }
  for (int k = 0; k < 3; k++) { l[k] = 1e30f; h[k] = -1e30f; }
  m = 0;
  for (int i = 0; i < B - 1; i++) {
    grow(l, h, lo[i], hi[i]); m += c[i];
    if (!m || m == count) continue;
    float cost = half_area(l, h) * m + right[i + 1];
    if (cost < best) { best = cost; cut = i; }
  }
  int mid;
  if (cut < 0) mid = (begin + end) / 2;
  else {
    int i = begin, j = end - 1;
    while (i <= j) {
      int s = (int)((box[b->order[i]].c[axis] - cl[axis]) / ext * B); if (s > B - 1) s = B - 1;
      if (s <= cut) i++; else { int t = b->order[i]; b->order[i] = b->order[j]; b->order[j--] = t; }
    }
    mid = i;
  }
  int kids = b->used; b->used += 2;
  n->left = kids; n->count = 0;
  split(b, box, kids, begin, mid);
  split(b, box, kids + 1, mid, end);
}

void *bvh_build(const float *v, const int *t, int ntri) {
  BVH *b = calloc(1, sizeof *b);
  b->ntri = ntri;
  b->nodes = malloc(sizeof(Node) * (2 * (size_t)ntri + 2));
  b->order = malloc(sizeof(int) * ntri);
  b->p = malloc(sizeof(V3) * 3 * (size_t)ntri);
  Box *box = malloc(sizeof(Box) * ntri);
  for (int i = 0; i < ntri; i++) {
    b->order[i] = i;
    for (int k = 0; k < 3; k++) { box[i].lo[k] = 1e30f; box[i].hi[k] = -1e30f; }
    for (int c = 0; c < 3; c++) { const float *q = v + 3 * t[3 * i + c]; grow(box[i].lo, box[i].hi, q, q); }
    for (int k = 0; k < 3; k++) box[i].c[k] = (box[i].lo[k] + box[i].hi[k]) * 0.5f;
  }
  b->used = 1;
  if (ntri) split(b, box, 0, 0, ntri); else { b->nodes[0].count = 0; b->used = 0; }
  for (int i = 0; i < ntri; i++) for (int c = 0; c < 3; c++) { const float *q = v + 3 * t[3 * b->order[i] + c]; b->p[3 * i + c] = v3(q[0], q[1], q[2]); }
  free(box);
  return b;
}
void bvh_free(void *h) { BVH *b = h; free(b->nodes); free(b->order); free(b->p); free(b); }

static inline float slab(const Node *n, V3 o, V3 inv, float tmax) {
  float a = (n->lo[0] - o.x) * inv.x, b = (n->hi[0] - o.x) * inv.x, lo = fminf(a, b), hi = fmaxf(a, b);
  a = (n->lo[1] - o.y) * inv.y; b = (n->hi[1] - o.y) * inv.y; lo = fmaxf(lo, fminf(a, b)); hi = fminf(hi, fmaxf(a, b));
  a = (n->lo[2] - o.z) * inv.z; b = (n->hi[2] - o.z) * inv.z; lo = fmaxf(lo, fminf(a, b)); hi = fminf(hi, fmaxf(a, b));
  return hi >= fmaxf(lo, 0) && lo < tmax ? lo : 1e30f;
}
// mode 0: nearest hit, 1: any hit. facing 1 accepts only triangles whose front looks at the ray origin.
static int trace(const BVH *b, V3 o, V3 d, float tmax, int any, int facing, float *t, float *u, float *w) {
  if (!b->used) return -1;
  V3 inv = v3(1 / (fabsf(d.x) > 1e-12f ? d.x : 1e-12f), 1 / (fabsf(d.y) > 1e-12f ? d.y : 1e-12f), 1 / (fabsf(d.z) > 1e-12f ? d.z : 1e-12f));
  int stack[96], sp = 0, hit = -1;
  stack[sp++] = 0;
  while (sp) {
    const Node *n = &b->nodes[stack[--sp]];
    if (slab(n, o, inv, tmax) > 1e29f) continue;
    if (n->count) {
      for (int i = n->left; i < n->left + n->count; i++) {
        V3 a = b->p[3 * i], e1 = sub(b->p[3 * i + 1], a), e2 = sub(b->p[3 * i + 2], a), q = cross(d, e2);
        float det = dot(e1, q);
        if (facing ? det < 1e-16f : fabsf(det) < 1e-16f) continue;
        float f = 1 / det; V3 s = sub(o, a);
        float uu = f * dot(s, q); if (uu < -1e-5f || uu > 1.00001f) continue;
        V3 r = cross(s, e1);
        float vv = f * dot(d, r); if (vv < -1e-5f || uu + vv > 1.00001f) continue;
        float tt = f * dot(e2, r);
        if (tt > 0 && tt < tmax) { tmax = tt; hit = i; if (u) { *u = uu; *w = vv; } if (any) return hit; }
      }
    } else {
      float l = slab(&b->nodes[n->left], o, inv, tmax), r = slab(&b->nodes[n->left + 1], o, inv, tmax);
      int first = l < r ? n->left : n->left + 1, second = l < r ? n->left + 1 : n->left;
      if (fmaxf(l, r) < 1e29f) stack[sp++] = second;
      if (fminf(l, r) < 1e29f) stack[sp++] = first;
    }
  }
  if (t) *t = tmax;
  return hit;
}

typedef struct { const BVH *b; const V3 *o, *d; const float *tmax; int facing; float *t, *uv; int *tri; } Cast;
static void cast_body(void *c, long i, long e) {
  Cast *k = c;
  for (; i < e; i++) {
    int h = trace(k->b, k->o[i], k->d[i], k->tmax[i], 0, k->facing, &k->t[i], &k->uv[2 * i], &k->uv[2 * i + 1]);
    k->tri[i] = h < 0 ? -1 : k->b->order[h];
  }
}
void bvh_cast(void *h, long n, const float *o, const float *d, const float *tmax, int facing, float *t, float *uv, int *tri) {
  Cast c = {h, (const V3 *)o, (const V3 *)d, tmax, facing, t, uv, tri};
  parallel(cast_body, &c, n, 4096);
}

// Closest point on a triangle, Ericson.
static float closest(V3 p, V3 a, V3 b, V3 c, float *u, float *w) {
  V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) { *u = *w = 0; return dot(ap, ap); }
  V3 bp = sub(p, b); float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) { *u = 1; *w = 0; return dot(bp, bp); }
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { float v = d1 / (d1 - d3); *u = v; *w = 0; V3 q = sub(p, add(a, mul(ab, v))); return dot(q, q); }
  V3 cp = sub(p, c); float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) { *u = 0; *w = 1; return dot(cp, cp); }
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { float v = d2 / (d2 - d6); *u = 0; *w = v; V3 q = sub(p, add(a, mul(ac, v))); return dot(q, q); }
  float va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float v = (d4 - d3) / ((d4 - d3) + (d5 - d6)); *u = 1 - v; *w = v; V3 q = sub(p, add(b, mul(sub(c, b), v))); return dot(q, q); }
  float den = 1 / (va + vb + vc); *u = vb * den; *w = vc * den;
  V3 q = sub(p, add(a, add(mul(ab, *u), mul(ac, *w)))); return dot(q, q);
}
typedef struct { const BVH *b; const V3 *p; float limit; float *dist, *uv; int *tri; } Nearest;
static void near_body(void *c, long i, long e) {
  Nearest *k = c; const BVH *b = k->b;
  for (; i < e; i++) {
    V3 p = k->p[i]; float best = k->limit * k->limit; int hit = -1, stack[96], sp = 0;
    if (b->used) stack[sp++] = 0;
    while (sp) {
      const Node *n = &b->nodes[stack[--sp]];
      float dx = fmaxf(fmaxf(n->lo[0] - p.x, p.x - n->hi[0]), 0), dy = fmaxf(fmaxf(n->lo[1] - p.y, p.y - n->hi[1]), 0), dz = fmaxf(fmaxf(n->lo[2] - p.z, p.z - n->hi[2]), 0);
      if (dx * dx + dy * dy + dz * dz >= best) continue;
      if (n->count) {
        for (int j = n->left; j < n->left + n->count; j++) {
          float u, w, d = closest(p, b->p[3 * j], b->p[3 * j + 1], b->p[3 * j + 2], &u, &w);
          if (d < best) { best = d; hit = j; k->uv[2 * i] = u; k->uv[2 * i + 1] = w; }
        }
      } else {
        const Node *l = &b->nodes[n->left], *r = l + 1;
        float cl = 0, cr = 0;
        for (int a = 0; a < 3; a++) { float q = ((float *)&p)[a]; float x = (l->lo[a] + l->hi[a]) * 0.5f - q, y = (r->lo[a] + r->hi[a]) * 0.5f - q; cl += x * x; cr += y * y; }
        if (cl < cr) { stack[sp++] = n->left + 1; stack[sp++] = n->left; } else { stack[sp++] = n->left; stack[sp++] = n->left + 1; }
      }
    }
    k->dist[i] = sqrtf(best); k->tri[i] = hit < 0 ? -1 : b->order[hit];
  }
}
void bvh_nearest(void *h, long n, const float *p, float limit, float *dist, float *uv, int *tri) {
  Nearest c = {h, (const V3 *)p, limit, dist, uv, tri};
  parallel(near_body, &c, n, 2048);
}

// ---- ambient occlusion ----
static inline uint32_t hash(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; return x ^ (x >> 16); }
typedef struct { const BVH *b; const V3 *p, *n; int rays; float radius, bias; float *out; } AO;
static void ao_body(void *c, long i, long e) {
  AO *k = c;
  for (; i < e; i++) {
    V3 n = k->n[i], t = norm(fabsf(n.x) < 0.7f ? cross(n, v3(1, 0, 0)) : cross(n, v3(0, 1, 0))), b = cross(n, t), o = add(k->p[i], mul(n, k->bias));
    float r0 = hash((uint32_t)i * 2 + 1) * 2.3283064e-10f, r1 = hash((uint32_t)i * 2 + 77777) * 2.3283064e-10f, open = 0;
    for (int s = 0; s < k->rays; s++) {
      float x = (s + r0) / k->rays, a = 6.2831853f * fmodf(s * 0.61803399f + r1, 1.0f), r = sqrtf(x);
      V3 d = add(add(mul(t, r * cosf(a)), mul(b, r * sinf(a))), mul(n, sqrtf(1 - x)));
      float dist; int h = trace(k->b, o, d, k->radius, 0, 0, &dist, 0, 0);
      if (h < 0) open += 1; else { float q = dist / k->radius; open += q * q; }
    }
    k->out[i] = open / k->rays;
  }
}
void bvh_ao(void *h, long n, const float *p, const float *nor, int rays, float radius, float bias, float *out) {
  AO c = {h, (const V3 *)p, (const V3 *)nor, rays, radius, bias, out};
  parallel(ao_body, &c, n, 512);
}

// ---- rasteriser in texture space. uv in pixels, y down. A pixel belongs to the triangle that covers its centre. ----
void raster(int w, int h, int ntri, const float *uv, int *tri, float *bary) {
  for (long i = 0; i < (long)w * h; i++) tri[i] = -1;
  for (int t = 0; t < ntri; t++) {
    const float *a = uv + 6 * t, *b = a + 2, *c = a + 4;
    float det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (fabsf(det) < 1e-9f) continue;
    int x0 = (int)floorf(fminf(a[0], fminf(b[0], c[0])) - 0.5f), x1 = (int)ceilf(fmaxf(a[0], fmaxf(b[0], c[0])));
    int y0 = (int)floorf(fminf(a[1], fminf(b[1], c[1])) - 0.5f), y1 = (int)ceilf(fmaxf(a[1], fmaxf(b[1], c[1])));
    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (x1 > w - 1) x1 = w - 1; if (y1 > h - 1) y1 = h - 1;
    float inv = 1 / det;
    for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
      float px = x + 0.5f - a[0], py = y + 0.5f - a[1];
      float u = (px * (c[1] - a[1]) - py * (c[0] - a[0])) * inv, v = (py * (b[0] - a[0]) - px * (b[1] - a[1])) * inv;
      if (u < -1e-5f || v < -1e-5f || u + v > 1.00001f) continue;
      long i = (long)y * w + x;
      tri[i] = t; bary[2 * i] = u; bary[2 * i + 1] = v;
    }
  }
}

// Nearest covered pixel for every pixel within a margin: index of the source, or itself.
void spread(int w, int h, const uint8_t *mask, int margin, int *src) {
  long n = (long)w * h;
  for (long i = 0; i < n; i++) src[i] = mask[i] ? (int)i : -1;
  int *tmp = malloc(sizeof(int) * n);
  for (int pass = 0; pass < margin; pass++) {
    memcpy(tmp, src, sizeof(int) * n);
    long changed = 0;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
      long i = (long)y * w + x;
      if (tmp[i] >= 0) continue;
      int best = -1; long bd = 1L << 60;
      for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
        int xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        int s = tmp[(long)yy * w + xx];
        if (s < 0) continue;
        long ex = s % w - x, ey = s / w - y, d = ex * ex + ey * ey;
        if (d < bd) { bd = d; best = s; }
      }
      if (best >= 0) { src[i] = best; changed++; }
    }
    if (!changed) break;
  }
  free(tmp);
}

// ---- noise ----
static inline float grad(uint32_t h, float x, float y, float z) {
  h &= 15; float u = h < 8 ? x : y, v = h < 4 ? y : h == 12 || h == 14 ? x : z;
  return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}
static inline uint32_t cell(int x, int y, int z, uint32_t s) { return hash((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ (uint32_t)z * 83492791u ^ s * 2654435761u); }
static float perlin(float x, float y, float z, uint32_t s) {
  float fx = floorf(x), fy = floorf(y), fz = floorf(z);
  int X = (int)fx, Y = (int)fy, Z = (int)fz; x -= fx; y -= fy; z -= fz;
  float u = x * x * x * (x * (x * 6 - 15) + 10), v = y * y * y * (y * (y * 6 - 15) + 10), w = z * z * z * (z * (z * 6 - 15) + 10), r[8];
  for (int i = 0; i < 8; i++) r[i] = grad(cell(X + (i & 1), Y + (i >> 1 & 1), Z + (i >> 2), s), x - (i & 1), y - (i >> 1 & 1), z - (i >> 2));
#define L(a, b, t) ((a) + ((b) - (a)) * (t))
  return L(L(L(r[0], r[1], u), L(r[2], r[3], u), v), L(L(r[4], r[5], u), L(r[6], r[7], u), v), w);
}
typedef struct { const V3 *p; float f; int oct; float gain; uint32_t seed; int mode; float *out; } Noise;
static void noise_body(void *c, long i, long e) {
  Noise *k = c;
  for (; i < e; i++) {
    V3 p = mul(k->p[i], k->f);
    if (k->mode == 0) {                     // fractal gradient noise, about -1..1
      float a = 1, s = 0, t = 0;
      for (int o = 0; o < k->oct; o++) { s += a * perlin(p.x, p.y, p.z, k->seed + o); t += a; a *= k->gain; p = mul(p, 2.03f); }
      k->out[i] = s / t * 1.55f;
    } else {                                // cellular: distance to the nearest point, second minus first, random value of the cell
      int X = (int)floorf(p.x), Y = (int)floorf(p.y), Z = (int)floorf(p.z);
      float d1 = 9, d2 = 9, id = 0;
      for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
        uint32_t h = cell(X + dx, Y + dy, Z + dz, k->seed), h2 = hash(h + 1), h3 = hash(h + 2);
        float qx = X + dx + h * 2.3283064e-10f - p.x, qy = Y + dy + h2 * 2.3283064e-10f - p.y, qz = Z + dz + h3 * 2.3283064e-10f - p.z, d = qx * qx + qy * qy + qz * qz;
        if (d < d1) { d2 = d1; d1 = d; id = hash(h + 3) * 2.3283064e-10f; } else if (d < d2) d2 = d;
      }
      k->out[3 * i] = sqrtf(d1); k->out[3 * i + 1] = sqrtf(d2) - sqrtf(d1); k->out[3 * i + 2] = id;
    }
  }
}
void noise3(long n, const float *p, float freq, int octaves, float gain, uint32_t seed, int mode, float *out) {
  Noise c = {(const V3 *)p, freq, octaves, gain, seed, mode, out};
  parallel(noise_body, &c, n, 8192);
}

// ---- distance to 2D line segments: x0 y0 x1 y1 s0 width. Returns distance minus width, position along the line, index ----
typedef struct { const float *p; long m; const float *s; float *d, *a; int *id; const int *bins, *start; float ox, oy, cell; int bx, by; } Seg;
static void seg_body(void *c, long i, long e) {
  Seg *k = c;
  for (; i < e; i++) {
    float x = k->p[2 * i], y = k->p[2 * i + 1], best = 1e9f, at = 0; int id = -1;
    int cx = (int)floorf((x - k->ox) / k->cell), cy = (int)floorf((y - k->oy) / k->cell);
    if (cx >= 0 && cy >= 0 && cx < k->bx && cy < k->by) {
      int q = cy * k->bx + cx;
      for (int j = k->start[q]; j < k->start[q + 1]; j++) {
        const float *s = k->s + 6 * k->bins[j];
        float dx = s[2] - s[0], dy = s[3] - s[1], l = dx * dx + dy * dy, t = l > 1e-16f ? ((x - s[0]) * dx + (y - s[1]) * dy) / l : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        float ex = x - s[0] - t * dx, ey = y - s[1] - t * dy, d = sqrtf(ex * ex + ey * ey) - s[5];
        if (d < best) { best = d; at = s[4] + t * sqrtf(l); id = k->bins[j]; }
      }
    }
    k->d[i] = best; k->a[i] = at; k->id[i] = id;
  }
}
// Exact within reach of a segment; farther away the distance is 1e9.
void segments(long n, const float *p, long m, const float *s, float reach, float *d, float *a, int *id) {
  float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f};
  for (long i = 0; i < m; i++) for (int k = 0; k < 4; k++) { float q = s[6 * i + k]; if (q < lo[k & 1]) lo[k & 1] = q; if (q > hi[k & 1]) hi[k & 1] = q; }
  float cellsize = fmaxf(reach, fmaxf(hi[0] - lo[0], hi[1] - lo[1]) / 400 + 1e-6f);
  float ox = lo[0] - 2 * reach - cellsize, oy = lo[1] - 2 * reach - cellsize;
  int bx = (int)((hi[0] - ox + 2 * reach) / cellsize) + 3, by = (int)((hi[1] - oy + 2 * reach) / cellsize) + 3;
  int *count = calloc((size_t)bx * by + 1, sizeof(int)), *bins = 0;
  for (int pass = 0; pass < 2; pass++) {
    for (long i = 0; i < m; i++) {
      const float *q = s + 6 * i; float r = reach + q[5];
      int x0 = (int)((fminf(q[0], q[2]) - r - ox) / cellsize), x1 = (int)((fmaxf(q[0], q[2]) + r - ox) / cellsize);
      int y0 = (int)((fminf(q[1], q[3]) - r - oy) / cellsize), y1 = (int)((fmaxf(q[1], q[3]) + r - oy) / cellsize);
      if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (x1 >= bx) x1 = bx - 1; if (y1 >= by) y1 = by - 1;
      for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
        if (!pass) count[(long)y * bx + x + 1]++; else bins[count[(long)y * bx + x]++] = (int)i;
      }
    }
    if (!pass) { for (long i = 0; i < (long)bx * by; i++) count[i + 1] += count[i]; bins = malloc(sizeof(int) * (count[(long)bx * by] + 1)); }
    else { for (long i = (long)bx * by; i > 0; i--) count[i] = count[i - 1]; count[0] = 0; }
  }
  Seg c = {p, m, s, d, a, id, bins, count, ox, oy, cellsize, bx, by};
  parallel(seg_body, &c, n, 8192);
  free(count); free(bins);
}
