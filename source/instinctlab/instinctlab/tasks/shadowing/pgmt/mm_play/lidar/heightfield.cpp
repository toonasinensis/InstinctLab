#include <algorithm>
#include <cmath>
#include <limits>

static bool clip_axis(double origin, double direction, double low, double high,
                      double& entry, double& exit) {
    if (std::abs(direction) < 1e-15) return origin >= low && origin <= high;
    double a = (low - origin) / direction;
    double b = (high - origin) / direction;
    entry = std::max(entry, std::min(a, b));
    exit = std::min(exit, std::max(a, b));
    return entry <= exit;
}

static double triangle(double u, double v, double du, double dv, double z, double dz,
                       double h00, double hu, double hv, double length, bool lower) {
    double denominator = dz - hu * du - hv * dv;
    if (std::abs(denominator) < 1e-14) return -1;
    double t = (h00 + hu * u + hv * v - z) / denominator;
    if (t < -1e-10 || t > length + 1e-10) return -1;
    double diagonal = (u - v) + t * (du - dv);
    if (lower ? diagonal < -1e-10 : diagonal > 1e-10) return -1;
    return std::max(0., t);
}

static double cast(const float* heights, int nx, int ny, const double* size,
                   const double* p, const double* d, double limit) {
    const double inf = std::numeric_limits<double>::infinity();
    double base_entry = -inf, base_exit = inf;
    double base_hit = -1;
    if (clip_axis(p[0], d[0], -size[0], size[0], base_entry, base_exit) &&
        clip_axis(p[1], d[1], -size[1], size[1], base_entry, base_exit) &&
        clip_axis(p[2], d[2], -size[3], 0., base_entry, base_exit)) {
        double candidate = base_entry >= 0 ? base_entry : base_exit;
        if (candidate >= 0 && candidate < limit) {
            base_hit = candidate;
            limit = candidate;
        }
    }
    double entry = 0., exit = limit;
    if (!clip_axis(p[0], d[0], -size[0], size[0], entry, exit) ||
        !clip_axis(p[1], d[1], -size[1], size[1], entry, exit) ||
        !clip_axis(p[2], d[2], -size[3], size[2], entry, exit)) return -1;
    const double sx = (nx - 1) / (2 * size[0]), sy = (ny - 1) / (2 * size[1]);
    const double du = d[0] * sx, dv = d[1] * sy;
    const double x0 = (p[0] + size[0]) * sx, y0 = (p[1] + size[1]) * sy;
    int i = std::clamp(int(std::floor(x0 + entry * du)), 0, nx - 2);
    int j = std::clamp(int(std::floor(y0 + entry * dv)), 0, ny - 2);
    const int ix = du > 0 ? 1 : -1, iy = dv > 0 ? 1 : -1;
    const double step_x = du == 0 ? inf : std::abs(1 / du);
    const double step_y = dv == 0 ? inf : std::abs(1 / dv);
    double next_x = du == 0 ? inf : ((du > 0 ? i+1 : i) - x0) / du;
    double next_y = dv == 0 ? inf : ((dv > 0 ? j+1 : j) - y0) / dv;

    double t = entry;
    while (i >= 0 && i < nx-1 && j >= 0 && j < ny-1 && t <= exit) {
        const float* cell = heights + j*nx + i;
        double h00 = cell[0] * size[2], h10 = cell[1] * size[2];
        double h01 = cell[nx] * size[2], h11 = cell[nx+1] * size[2];
        double u = x0 + t * du - i, v = y0 + t * dv - j;
        double z = p[2] + t * d[2];
        double surface = u >= v ? h00 + (h10-h00)*u + (h11-h10)*v
                                : h00 + (h11-h01)*u + (h01-h00)*v;
        if (entry > 0 && t == entry && z < surface) return entry;
        double end = std::min({exit, next_x, next_y});
        double a = triangle(u, v, du, dv, z, d[2], h00, h10-h00, h11-h10, end-t, true);
        double b = triangle(u, v, du, dv, z, d[2], h00, h11-h01, h01-h00, end-t, false);
        if (a >= 0 || b >= 0) return t + (a < 0 ? b : (b < 0 ? a : std::min(a, b)));
        if (end >= exit - 1e-10) {
            double end_u = u + (end - t) * du, end_v = v + (end - t) * dv;
            double boundary_height = end_u >= end_v ? h00 + (h10-h00)*end_u + (h11-h10)*end_v
                                                    : h00 + (h11-h01)*end_u + (h01-h00)*end_v;
            if (p[2] + end*d[2] <= boundary_height && end < limit) return end;
            break;
        }
        if (next_x <= end) { i += ix; next_x += step_x; }
        if (next_y <= end) { j += iy; next_y += step_y; }
        t = end;
    }
    return base_hit;
}

extern "C" void intersect_heightfield(const float* heights, int nx, int ny, const double* size,
                                      const double* origin, const double* beams, int count,
                                      int geom_id, double range, int* ids, double* distances) {
    for (int i = 0; i < count; ++i) {
        double limit = distances[i] < 0 ? range : std::min(range, distances[i]);
        double distance = cast(heights, nx, ny, size, origin, beams + 3*i, limit);
        if (distance >= 0 && distance < limit) {
            ids[i] = geom_id;
            distances[i] = distance;
        }
    }
}
