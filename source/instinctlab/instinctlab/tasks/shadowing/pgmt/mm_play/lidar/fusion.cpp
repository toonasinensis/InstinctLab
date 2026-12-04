#include <cmath>

enum Layer { HEIGHT, VAR, CONFIDENCE, AGE, ALTERNATIVE, SUPPORT, SUPPORT_AGE };
enum Accumulator { SUM_HEIGHT, SUM_VAR, INLIERS, OUTLIERS, SUM_Z, SUM_Z2, PENALTY };

static inline int cell(float x, float y, double ox, double oy, double res, int w) {
    double col = (x - ox) / res;
    double row = (y - oy) / res;
    if (!(col >= 0 && col < w && row >= 0 && row < w)) return -1;
    return int(row) * w + int(col);
}

static void add_point(int i,
        const float* points, float sx, float sy, float sz, double ox,
        double oy, double res, int w, float dt,
        const float* map, float* sums) {
    float x = points[3*i], y = points[3*i+1], z = points[3*i+2];
    float dx = x - sx, dy = y - sy, dz = z - sz;
    float distance = sqrtf(dx*dx + dy*dy + dz*dz);
    float ceiling = fminf(1.0f, 0.2f + 0.3f * fmaxf(0, hypotf(dx, dy) - 1));
    if (!std::isfinite(distance) || distance < 0.3f || dz > ceiling) return;

    int k = cell(x, y, ox, oy, res, w);
    int count = w*w;
    if (k >= 0) {
        const float* prior = map + k;
        float* update = sums + k;
        float h = prior[HEIGHT*count];
        float v = prior[VAR*count] + dt * 0.001f;
        float noise = fmaxf(0.0001f, 0.05f * dz * dz);
        bool known = prior[CONFIDENCE*count] >= 0.5f;
        if (known && fabsf(z - h) > 2.0f * v) {
            update[OUTLIERS*count] += 1.0f;
            update[SUM_Z*count] += dz;
            update[SUM_Z2*count] += dz*dz;
        } else {
            float new_h = known ? (h * noise + z * v) / (v + noise) : z;
            float new_v = known ? (v * noise) / (v + noise) : noise;
            update[SUM_HEIGHT*count] += new_h;
            update[SUM_VAR*count] += new_v;
            update[INLIERS*count] += 1.0f;
        }
    }

    float length = fminf(distance, 2.0f);
    float rx = dx / distance, ry = dy / distance, rz = dz / distance;
    int previous = -1;
    float step = float(res) * 0.70710678f;
    for (float s = step; s < length && distance - s > 0.31623f; s += step) {
        int q = cell(sx + rx*s, sy + ry*s, ox, oy, res, w);
        if (q < 0 || q == previous || q == k) continue;
        previous = q;
        const float* prior = map + q;
        if (prior[CONFIDENCE*count] < 0.5f || prior[AGE*count] + dt < 0.5f) continue;
        float h = prior[HEIGHT*count];
        if (h <= sz + rz*s + 0.01f - fminf(prior[VAR*count], 1.0f)*0.05f) continue;
        float nx = 0, ny = 0;
        if (q % w < w-1 && map[CONFIDENCE*count + q+1] >= 0.5f)
            nx = float((h - map[q+1]) / res);
        if (q / w < w-1 && map[CONFIDENCE*count + q+w] >= 0.5f)
            ny = float((h - map[q+w]) / res);
        float incidence = fabsf(nx*rx + ny*ry + rz) / sqrtf(nx*nx + ny*ny + 1);
        if (incidence >= 0.5f)
            sums[PENALTY*count + q] += 0.02f / length;
    }
}

static void average_cell(int i, int count, float dt, float sensor_z,
                         const float* sums, float* map) {
    map += i;
    sums += i;
    float hits = sums[INLIERS*count];
    if (hits > 0) {
        map[HEIGHT*count] = sums[SUM_HEIGHT*count] / hits;
        map[VAR*count] = sums[SUM_VAR*count] / hits;
        map[CONFIDENCE*count] = map[VAR*count] <= 1.0f ? 1 : 0;
        map[AGE*count] = 0;
        map[SUPPORT*count] = 0;
        return;
    }
    if (map[CONFIDENCE*count] < 0.5f) return;
    map[AGE*count] += dt;
    map[CONFIDENCE*count] -= sums[PENALTY*count];
    if (map[CONFIDENCE*count] < 0.5f) {
        map[CONFIDENCE*count] = 0;
        map[SUPPORT*count] = 0;
        return;
    }
    map[SUPPORT_AGE*count] += dt;
    if (map[SUPPORT_AGE*count] > 3.0f) map[SUPPORT*count] = 0;
    float rejected = sums[OUTLIERS*count];
    map[VAR*count] = fminf(1.0f, map[VAR*count] + dt * 0.001f +
                          (rejected > 0 ? 0.01f : 0.0f));
    if (rejected == 0) return;

    float mean = sums[SUM_Z*count] / rejected;
    float spread = sums[SUM_Z2*count] / rejected - mean*mean;
    if (spread > 0.04f * 0.04f) {
        map[SUPPORT*count] = 0;
        return;
    }
    float h = mean + sensor_z;
    float old = map[ALTERNATIVE*count];
    float support = fabsf(h - old) <= 0.08f ? map[SUPPORT*count] : 0;
    map[ALTERNATIVE*count] = (old*support + h) / (support + 1);
    map[SUPPORT*count] = support + 1;
    map[SUPPORT_AGE*count] = 0;
    if (support + 1 >= 3) {
        map[HEIGHT*count] = map[ALTERNATIVE*count];
        map[VAR*count] = 0.01f;
        map[AGE*count] = 0;
        map[CONFIDENCE*count] = 1;
        map[SUPPORT*count] = 0;
    }
}

extern "C" void fuse(const float* points, int n, const float* sensor, double ox, double oy,
                     double res, int w, float dt, float* map, float* sums) {
    for (int i = 0; i < n; ++i) {
        add_point(i, points, sensor[0], sensor[1], sensor[2], ox, oy, res, w, dt, map, sums);
    }
    for (int i = 0; i < w*w; ++i) {
        average_cell(i, w*w, dt, sensor[2], sums, map);
    }
}
