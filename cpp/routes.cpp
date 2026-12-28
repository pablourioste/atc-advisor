// The search of the paths of other aircraft, in C++17 with threads (SI units).
//
// The same as `RouteBook.ahead` (prediction/route_book.py) and `RouteMemory.ahead` (prediction/routes.py): read them
// there. Python stays as the reference, and tests/test_native_routes.py compares both. If one changes, the other must
// change too. Build it with: python cpp/build.py

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

namespace {

constexpr double PI = 3.141592653589793, TAU = 2 * PI, EARTH = 6371000.0, DAY = 86400.0;
constexpr double CELL = 0.18 * PI / 180;
constexpr int ROWS = 12, HORIZONS = 5;
constexpr float NONE = std::numeric_limits<float>::quiet_NaN();

double circle(double a) {  // the % of Python: always in [0, 360)
    double r = std::fmod(a, TAU);
    return r < 0 ? r + TAU : r;
}

int64_t cell_of(double lat, double lon) {
    return int64_t(std::floor(lat / CELL)) * 100000 + int64_t(std::floor(circle(lon + PI) / CELL));
}

struct Frame {  // windows.to_frame
    double lat0, lon0, course, sin0, cos0;
    Frame(double lat, double lon, double track) : lat0(lat), lon0(lon), course(track), sin0(std::sin(lat)), cos0(std::cos(lat)) {}
    void place(double lat, double lon, double &x, double &y) const {
        double dlon = lon - lon0, a = std::sin((lat - lat0) / 2), b = std::sin(dlon / 2), c = std::cos(lat);
        double distance = 2 * EARTH * std::asin(std::sqrt(a * a + cos0 * c * b * b));
        double bearing = std::atan2(std::sin(dlon) * c, cos0 * std::sin(lat) - sin0 * c * std::cos(dlon));
        x = distance * std::cos(bearing - course), y = distance * std::sin(bearing - course);
    }
};

double interpolate(double at, const double *x, const double *y, int n) {
    int j = int(std::upper_bound(x, x + n, at) - x) - 1;
    if (j < 0) return y[0];
    if (j >= n - 1) return y[n - 1];
    return y[j] + (y[j + 1] - y[j]) / (x[j + 1] - x[j]) * (at - x[j]);
}

template <class Work> void share(int count, int threads, Work work) {  // each thread takes the next examples
    std::vector<std::thread> all;
    threads = std::max(1, std::min(threads, count));
    for (int t = 0; t < threads; t++)
        all.emplace_back([=] { for (int n = t; n < count; n += threads) work(n); });
    for (auto &t : all) t.join();
}

struct Book {
    const float *lat, *lon, *alt;
    const int32_t *leg, *date, *end, *number, *by_cell;
    const int64_t *cells;
    int64_t size;

    struct Found {
        double side, u;
        int32_t row;
        double x[ROWS], y[ROWS];
    };

    // Fill `out` (places, horizons, 2) with the flights whose piece after one of `rows` passes by here.
    void read(const std::vector<int32_t> &rows, const Frame &here, const double *ahead, double beside, double angle, int places, float *out) const {
        std::vector<Found> good;
        for (int32_t row : rows) {
            Found f;
            f.row = row;
            int last = end[row] - 1;
            for (int k = 0; k < 2; k++) here.place(lat[std::min(row + k, last)], lon[std::min(row + k, last)], f.x[k], f.y[k]);
            double dx = f.x[1] - f.x[0], dy = f.y[1] - f.y[0], length = std::max(dx * dx + dy * dy, 1.0);
            f.u = -(f.x[0] * dx + f.y[0] * dy) / length;
            f.side = std::abs(f.x[0] * dy - f.y[0] * dx) / std::sqrt(length);
            if (f.u > -0.01 && f.u < 1.01 && f.side < beside && std::abs(std::atan2(dy, dx)) < angle) good.push_back(f);
        }
        std::stable_sort(good.begin(), good.end(), [](const Found &a, const Found &b) { return a.side < b.side; });
        std::vector<int32_t> seen;
        for (Found &f : good) {
            if (std::find(seen.begin(), seen.end(), leg[f.row]) != seen.end()) continue;  // each flight once, the closest first
            if (int(seen.size()) == places) break;
            float *to = out + seen.size() * HORIZONS * 2;
            seen.push_back(leg[f.row]);
            int last = end[f.row] - 1;
            double along[ROWS] = {0.0};
            for (int k = 2; k < ROWS; k++) here.place(lat[std::min(f.row + k, last)], lon[std::min(f.row + k, last)], f.x[k], f.y[k]);
            for (int k = 1; k < ROWS; k++) along[k] = along[k - 1] + std::hypot(f.x[k] - f.x[k - 1], f.y[k] - f.y[k - 1]);
            double x0 = f.x[0] + f.u * (f.x[1] - f.x[0]), y0 = f.y[0] + f.u * (f.y[1] - f.y[0]);
            for (int h = 0; h < HORIZONS; h++) {
                double at = f.u * along[1] + ahead[h];
                if (at > along[ROWS - 1]) continue;
                to[2 * h] = float(interpolate(at, along, f.x, ROWS) - x0);
                to[2 * h + 1] = float(interpolate(at, along, f.y, ROWS) - y0);
            }
        }
    }

    void example(const double *now, double altitude, const double *ahead, int32_t mine, int places, float *own, float *others) const {
        double la = now[1], lo = now[2], c = std::cos(la), s = std::sin(now[3]), k = std::cos(now[3]);
        int wide = int(std::ceil(1 / c));
        int64_t today = int64_t(std::floor(now[0] / DAY));
        std::vector<int64_t> around;
        for (int a = -1; a <= 1; a++)
            for (int b = -wide; b <= wide; b++) around.push_back(cell_of(la + a * CELL, lo + b * CELL));
        std::sort(around.begin(), around.end());
        around.erase(std::unique(around.begin(), around.end()), around.end());
        std::vector<int32_t> same, rest;
        for (int64_t cell : around) {
            auto [low, high] = std::equal_range(cells, cells + size, cell);
            for (auto p = low; p != high; p++) {
                int32_t row = by_cell[p - cells], after = std::min(row + 1, end[row] - 1);
                if (date[row] == today) continue;
                double east = (circle(double(lon[after]) - lon[row] + PI) - PI) * c, north = double(lat[after]) - lat[row];
                if (!(east * s + north * k > 0)) continue;
                if (number[row] == mine) same.push_back(row);
                else if (std::abs(alt[row] - altitude) < 1500.0) rest.push_back(row);
            }
        }
        Frame here(la, lo, now[3]);
        read(same, here, ahead, 8000.0, 12 * PI / 180, places, own);
        read(rest, here, ahead, 2500.0, 4 * PI / 180, places, others);
    }
};

}  // namespace

// `now`: (examples, 4) time, latitude, longitude, course. `ahead`: (examples, 5) metres to read each path at.
EXPORT void atc_book(const float *lat, const float *lon, const float *alt, const int32_t *leg, const int32_t *date, const int32_t *end,
                     const int32_t *number, const int32_t *by_cell, const int64_t *cells, int64_t size, int examples, const double *now,
                     const double *altitude, const double *ahead, const int32_t *mine, int places, int threads, float *own, float *others) {
    Book book{lat, lon, alt, leg, date, end, number, by_cell, cells, size};
    int64_t each = int64_t(places) * HORIZONS * 2;
    std::fill(own, own + examples * each, NONE), std::fill(others, others + examples * each, NONE);
    share(examples, threads, [=](int n) {
        book.example(now + 4 * n, altitude[n], ahead + HORIZONS * n, mine[n], places, own + n * each, others + n * each);
    });
}

// `rows`: (positions, 7) of all the tracks, one after the other. `track`: which one, and `start`: where each one begins.
// `near`: the positions around each example, from `first[n]` to `first[n + 1]`.
EXPORT void atc_memory(const double *rows, const double *along, const int32_t *track, const int64_t *start, const int32_t *who, int examples,
                       const double *now, const double *altitude, const double *ahead, const int32_t *me, const int64_t *first,
                       const int64_t *near, double angle, double height, int places, int threads, double *out) {
    int64_t each = int64_t(places) * HORIZONS * 2;
    std::fill(out, out + examples * each, std::numeric_limits<double>::quiet_NaN());
    share(examples, threads, [=](int n) {
        struct Point { double away; int64_t row; };
        const double time = now[4 * n], course = now[4 * n + 3];
        Frame here(now[4 * n + 1], now[4 * n + 2], course);
        std::vector<Point> points;
        for (int64_t k = first[n]; k < first[n + 1]; k++) {
            const double *r = rows + 7 * near[k];
            double turn = std::abs(circle(r[5] - course + PI) - PI), x, y;
            if (!(turn < angle && std::abs(r[3] - altitude[n]) < height && r[0] < time) || who[track[near[k]]] == me[n]) continue;
            here.place(r[1], r[2], x, y);
            points.push_back({std::hypot(x, y), near[k]});
        }
        // Each aircraft once, from its closest point. Then the latest first.
        std::stable_sort(points.begin(), points.end(), [=](const Point &a, const Point &b) {
            return track[a.row] != track[b.row] ? track[a.row] < track[b.row] : a.away < b.away; });
        points.erase(std::unique(points.begin(), points.end(), [=](const Point &a, const Point &b) { return track[a.row] == track[b.row]; }), points.end());
        std::stable_sort(points.begin(), points.end(), [=](const Point &a, const Point &b) { return rows[7 * a.row] > rows[7 * b.row]; });
        double *to = out + n * each;
        const double *reach = ahead + HORIZONS * n;
        int found = 0;
        std::vector<double> x, y, s;
        for (const Point &p : points) {
            int64_t from = p.row, stop = start[track[from] + 1], known = from;
            x.clear(), y.clear(), s.clear();
            // Only what happened before `time`, and no further than the last horizon needs.
            for (; known < stop && rows[7 * known] < time; known++) {
                double a, b;
                here.place(rows[7 * known + 1], rows[7 * known + 2], a, b);
                x.push_back(a), y.push_back(b), s.push_back(along[known] - along[from]);
                if (s.back() > reach[HORIZONS - 1]) break;
            }
            if (s.size() < 2 || s.back() < reach[0]) continue;
            for (int h = 0; h < HORIZONS; h++) {
                if (reach[h] > s.back()) continue;
                to[2 * h] = interpolate(reach[h], s.data(), x.data(), int(s.size())) - x[0];
                to[2 * h + 1] = interpolate(reach[h], s.data(), y.data(), int(s.size())) - y[0];
            }
            to += HORIZONS * 2;
            if (++found == places) break;
        }
    });
}
