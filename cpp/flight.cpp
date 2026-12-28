// The flight of one aircraft that obeys orders, in C++17 (SI units).
//
// The same equations, limits and decisions as point_mass.py, predicted_flight.py and the `Follower` of
// optimization/resolver.py: read them there. Python stays as the reference, and tests/test_native.py compares both.
// If one changes, the other must change too. Build it with: python cpp/build.py

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

namespace {

constexpr double PI = 3.141592653589793, TAU = 2 * PI, NONE = std::numeric_limits<double>::quiet_NaN();
constexpr double G = 9.80665, R = 287.05287, GAMMA = 1.4, T0 = 288.15, P0 = 101325.0, LAPSE = 0.0065, TROPOPAUSE = 11000.0;
constexpr double FT = 0.3048, FPM = 0.3048 / 60, FLOOR = 10000 * FT;
constexpr double AHEAD = 40.0, LATE = 120.0, SLOWEST = 0.7;  // predicted_flight.py

struct Unable {};

bool given(double v) { return !std::isnan(v); }
double clip(double v, double limit) { return std::min(std::max(v, -limit), limit); }
double circle(double a) {  // the % of Python: always in [0, 360)
    double r = std::fmod(a, TAU);
    return r < 0 ? r + TAU : r;
}
double heading_change(double start, double end) {
    double change = circle(end - start + PI) - PI;
    return change <= -PI + 1e-9 ? change + TAU : change;
}

double temperature(double z) { return T0 - LAPSE * std::min(z, TROPOPAUSE); }
double pressure(double z) {
    double t = temperature(z), p = P0 * std::pow(t / T0, G / (R * LAPSE));
    return z > TROPOPAUSE ? p * std::exp(-G * (z - TROPOPAUSE) / (R * t)) : p;
}
double speed_of_sound(double z) { return std::sqrt(GAMMA * R * temperature(z)); }
double cas_to_tas(double cas, double z) {
    double impact = P0 * (std::pow(1 + 0.2 * std::pow(cas / std::sqrt(GAMMA * R * T0), 2), 3.5) - 1);
    return std::sqrt(5 * (std::pow(impact / pressure(z) + 1, 2.0 / 7) - 1)) * speed_of_sound(z);
}

struct Cell {
    int i;
    double u;
    Cell(double value, double start, double step, int size) {
        double position = (value - start) / step;
        if (!std::isfinite(position)) throw Unable();
        i = int(std::min(std::max(std::trunc(position), 0.0), size - 2.0));
        u = std::min(std::max(position - i, 0.0), 1.0);
    }
};

struct Type {
    double area, cd0, k, ceiling, max_mach, max_cas, descent_rate, first_height;
    int heights, machs, fuels;
    const double *climb, *idle, *fuel;

    // Altitude is almost always the one of the last question.
    mutable double z = NONE, density = 0, sound = 0;
    void at(double altitude) const {
        if (altitude == z) return;
        z = altitude, sound = speed_of_sound(z), density = pressure(z) / (R * temperature(z));
    }
    double fuel_flow(double thrust) const {
        Cell c(thrust, 0.0, 500.0, fuels);
        return (1 - c.u) * fuel[c.i] + c.u * fuel[c.i + 1];
    }
    double table(const double *t, const Cell &a, const Cell &b) const {
        const double *low = t + a.i * machs + b.i, *high = low + machs;
        return (1 - a.u) * (1 - b.u) * low[0] + (1 - a.u) * b.u * low[1] + a.u * (1 - b.u) * high[0] + a.u * b.u * high[1];
    }
    double drag(double mass, double v, double altitude, double bank) const {
        at(altitude);
        double q_area = 0.5 * density * v * v * area, cl = mass * G / std::cos(bank) / q_area;
        return (cd0 + k * cl * cl) * q_area;
    }
    // Drag, and specific excess power at idle and at maximum climb thrust.
    void forces(double mass, double v, double altitude, double bank, double out[3]) const {
        out[0] = drag(mass, v, altitude, bank);
        Cell a(altitude, first_height, 100.0, heights), b(v / sound, 0.30, 0.02, machs);
        double scale = v / (mass * G);
        out[1] = (table(idle, a, b) - out[0]) * scale, out[2] = (table(climb, a, b) - out[0]) * scale;
    }
    void speed_limits(double mass, double altitude, double &slow, double &fast) const {
        at(altitude);
        slow = std::sqrt(2 * mass * G / (density * area * std::sqrt(cd0 / k)));
        fast = std::min(max_mach * sound, cas_to_tas(max_cas, altitude));
    }
    bool can_reach(double mass, double v, double altitude) const {
        if (!(FLOOR <= altitude && altitude <= ceiling)) return false;
        double f[3];
        forces(mass, v, altitude, 0.0, f);
        return f[2] >= 300 * FPM;
    }
};

struct Pilot {
    double bank, roll_rate, vertical_acceleration, acceleration, climb_share, long_descent, long_way;
    double heading_time, roll_time, speed_time, altitude_time, vertical_time;
};

struct Vec {
    double x, y, z;
};

struct Route {
    int n = 0;
    const double *t = nullptr;
    const Vec *p = nullptr;
    std::vector<Vec> v;

    Route(int n, const double *t, const double *points) : n(n), t(t), p(reinterpret_cast<const Vec *>(points)) {
        for (int k = 0; k + 1 < n; k++) {
            double dt = t[k + 1] - t[k];
            v.push_back({(p[k + 1].x - p[k].x) / dt, (p[k + 1].y - p[k].y) / dt, (p[k + 1].z - p[k].z) / dt});
        }
        if (n) v.push_back({v.back().x, v.back().y, 0.0});
    }
    Vec at(double when, Vec *speed = nullptr) const {
        int k = std::max(0, int(std::upper_bound(t, t + n, when) - t) - 1);
        double rest = when - t[k];
        if (speed) *speed = v[k];
        return {p[k].x + rest * v[k].x, p[k].y + rest * v[k].y, p[k].z + rest * v[k].z};
    }
    double nearest(double x, double y, double start) const {
        double best = INFINITY, found = start;
        for (int k = 0; k < n; k++) {
            double end = k + 1 < n ? t[k + 1] : INFINITY, speed_sq = v[k].x * v[k].x + v[k].y * v[k].y;
            if (end < start || speed_sq == 0) continue;
            double when = t[k] + ((x - p[k].x) * v[k].x + (y - p[k].y) * v[k].y) / speed_sq;
            when = std::min(std::max({when, start, t[k]}), end);
            double gap = std::hypot(p[k].x + (when - t[k]) * v[k].x - x, p[k].y + (when - t[k]) * v[k].y - y);
            if (gap < best || (gap == best && when < found)) best = gap, found = when;
        }
        return found;
    }
};

struct State {
    double x, y, z, v, heading, mass, w, bank;
};

struct Goal {  // nan is "not given"
    double heading, altitude, mach, speed;
};

struct Flight {
    const Type &type;
    const Pilot &pilot;
    const Route &route;
    double east, north, max_step;
    State s;
    Goal goal;
    double clock, before;
    bool on_route, joining, own_level, able;

    double nose(double vx, double vy) const { return circle(std::atan2(vx - east, vy - north)); }

    // --- point_mass.py ---

    double wanted_speed(double z) const { return given(goal.mach) ? goal.mach * speed_of_sound(z) : goal.speed; }
    double protected_speed(double z, double mass) const {
        double slow, fast;
        type.speed_limits(mass, z, slow, fast);
        return std::min(std::max(wanted_speed(z), slow), fast);
    }

    State derivative(const State &q) const {
        double turn = heading_change(q.heading, goal.heading);
        double bank_goal = clip(std::atan(q.v * turn / (pilot.heading_time * G)), pilot.bank);
        double roll = clip((bank_goal - q.bank) / pilot.roll_time, pilot.roll_rate);
        double a_goal = clip((protected_speed(q.z, q.mass) - q.v) / pilot.speed_time, pilot.acceleration);
        double dz = goal.altitude - q.z, gentle = std::sqrt(pilot.vertical_acceleration * std::fabs(dz));
        double w_goal = std::copysign(std::min(std::fabs(dz) / pilot.altitude_time, gentle), dz);
        w_goal = std::max(w_goal, -std::max(type.descent_rate, -dz > pilot.long_way ? pilot.long_descent : 0.0));

        double f[3];
        type.forces(q.mass, q.v, q.z, q.bank, f);
        double drag = f[0], idle = f[1], climb = f[2], spent = q.v * a_goal / G;
        if (w_goal > 0) {
            double share = a_goal > 0 ? pilot.climb_share * climb : 0.0;
            w_goal = std::min(w_goal, std::max({0.0, climb - spent, share}));
        } else {
            double share = a_goal < 0 ? pilot.climb_share * idle : 0.0;
            w_goal = std::max(w_goal, std::min({0.0, idle - spent, share}));
        }
        double a = std::min(std::max(a_goal, (idle - q.w) * G / q.v), (climb - q.w) * G / q.v);
        double w_dot = clip((w_goal - q.w) / pilot.vertical_time, pilot.vertical_acceleration);
        double thrust = drag + (q.w + q.v * a / G) * q.mass * G / q.v, level = std::sqrt(q.v * q.v - q.w * q.w);
        return {level * std::sin(q.heading) + east, level * std::cos(q.heading) + north, q.w, a,
                G * std::tan(q.bank) / q.v, -type.fuel_flow(thrust), w_dot, roll};
    }

    bool steady() const {
        if (!(std::fabs(s.bank) < 1e-6 && std::fabs(s.w) < 1e-5 && std::fabs(s.z - goal.altitude) < 1e-4 &&
              std::fabs(heading_change(s.heading, goal.heading)) < 1e-6 && std::fabs(s.v - protected_speed(s.z, s.mass)) < 1e-5))
            return false;
        double f[3];
        type.forces(s.mass, s.v, s.z, 0.0, f);
        return f[2] >= 0;
    }

    static State shifted(const State &q, const State &k, double h) {
        return {q.x + h * k.x, q.y + h * k.y, q.z + h * k.z, q.v + h * k.v, q.heading + h * k.heading, q.mass + h * k.mass, q.w + h * k.w, q.bank + h * k.bank};
    }

    void fly(double dt) {
        int steps = int(std::ceil(dt / max_step));
        double h = dt / steps;
        for (int n = 0; n < steps; n++) {
            if (steady()) {
                double burnt = type.fuel_flow(type.drag(s.mass, s.v, s.z, 0.0)) * h;
                s.x += (s.v * std::sin(s.heading) + east) * h, s.y += (s.v * std::cos(s.heading) + north) * h, s.mass -= burnt;
                continue;
            }
            State a = derivative(s), b = derivative(shifted(s, a, h / 2)), c = derivative(shifted(s, b, h / 2)), d = derivative(shifted(s, c, h));
            State sum = shifted(shifted(shifted(a, b, 2), c, 2), d, 1);
            s = shifted(s, sum, h / 6);
        }
        s.heading = circle(s.heading);
        if (!std::isfinite(s.x + s.y + s.z + s.v)) throw Unable();
    }

    void base_clear(const Goal &c) {
        if (given(c.heading)) goal.heading = c.heading;
        if (given(c.altitude)) goal.altitude = c.altitude;
        if (given(c.speed)) goal.speed = c.speed, goal.mach = NONE;
        if (given(c.mach)) goal.mach = c.mach, goal.speed = NONE;
        if (given(c.speed) || given(c.mach)) {
            double slow, fast, v = wanted_speed(s.z);
            type.speed_limits(s.mass, s.z, slow, fast);
            if (!(slow <= v && v <= fast * (1 + 1e-9))) throw Unable();
        }
        if (given(c.altitude) && !type.can_reach(s.mass, protected_speed(c.altitude, s.mass), c.altitude)) throw Unable();
    }

    // --- predicted_flight.py ---

    void clear(const Goal &c) {
        if (!route.n) return base_clear(c);
        if (!able) throw Unable();
        if (given(c.heading) && !on_route && c.heading == nose(route.v[0].x, route.v[0].y)) {
            clock = route.nearest(s.x, s.y, std::max(0.0, clock - LATE)), joining = true;
            return;
        }
        base_clear(c);
        if (given(c.heading)) on_route = joining = false;
        if (given(c.altitude)) own_level = false;
        if ((given(c.mach) || given(c.speed)) && !given(before)) before = s.v;
    }

    void place_on_route(double when) {
        Vec v, p = route.at(when, &v);
        s.x = p.x, s.y = p.y, s.heading = nose(v.x, v.y), s.bank = 0.0, clock = when;
        if (own_level) s.z = p.z, s.w = v.z;
    }

    void advance(double dt) {
        if (!route.n) return fly(dt);
        if (on_route && own_level && !given(before)) return place_on_route(clock + dt);
        double start = clock, speed = s.v;
        if (on_route) goal.heading = s.heading;
        if (joining) {
            start = clock = route.nearest(s.x, s.y, clock);
            Vec aim = route.at(clock + AHEAD);
            double tx = aim.x - s.x, ty = aim.y - s.y, scale = s.v / std::hypot(tx, ty);
            goal.heading = nose(tx * scale, ty * scale);
        }
        if (own_level) s.w = 0.0, goal.altitude = s.z;
        fly(dt);
        double slow, fast;
        type.speed_limits(s.mass, s.z, slow, fast);
        if (!(s.v > SLOWEST * slow)) throw Unable();
        clock = start + (joining ? 0.0 : dt);
        if (on_route) {
            if (given(before)) {
                Vec v;
                route.at(start, &v);
                clock += dt * ((speed + s.v) / 2 - before) / std::max(std::hypot(v.x, v.y), 1.0);
            }
            return place_on_route(clock);
        }
        if (own_level) {
            Vec v, p = route.at(joining ? route.nearest(s.x, s.y, clock) : clock, &v);
            s.z = p.z, s.w = v.z;
        }
    }
};

struct Order {
    double start, hold, x, y;
    Goal clearance;
};

// --- `Follower` of optimization/resolver.py ---

struct Follower {
    Flight &flight;
    std::vector<Order> waiting;
    double route, time = 0.0;
    size_t next = 0;
    const Order *vector = nullptr;

    void obey(double dt) {
        while (next < waiting.size() && waiting[next].start - time < dt / 2) {
            const Order &order = waiting[next++];
            flight.clear(order.clearance);
            if (given(order.hold)) vector = &order;
        }
        if (!vector || !(vector->start + vector->hold - time < dt / 2)) return;
        const State &s = flight.s;
        double dx = vector->x - s.x, dy = vector->y - s.y, track = std::atan2(dx, dy);
        double across = flight.east * std::cos(track) - flight.north * std::sin(track);
        double heading = circle(track - std::asin(std::max(-1.0, std::min(1.0, across / s.v))));
        double turn = std::fabs(heading_change(s.heading, route));
        double lead = s.v * s.v / (G * std::tan(flight.pilot.bank)) * std::tan(turn / 2) + 5 * s.v * turn;
        if (std::hypot(dx, dy) <= lead + s.v * dt) vector = nullptr, heading = route;
        flight.clear({heading, NONE, NONE, NONE});
    }
};

}  // namespace

// Fill `path` with (x, y, altitude) at each step. Return 0, or 1 if the aircraft is unable to do it.
//   type:   area, cd0, k, ceiling, max_mach, max_cas, descent_rate, first height, and the sizes of the tables
//   flight: 8 of the state; heading, altitude, mach, speed of the target; wind; max_step; clock, before; 4 flags
//   orders: (count, 8): start, hold, x and y of the return, and heading, altitude, mach, speed. nan is "not given"
EXPORT int atc_fly(const double *type, const double *climb, const double *idle, const double *fuel, const double *pilot,
                   const double *flight, int points, const double *times, const double *route, int count, const double *orders,
                   int steps, double dt, double *path) {
    try {
        Type kind{type[0], type[1], type[2], type[3], type[4], type[5], type[6], type[7], int(type[8]), int(type[9]), int(type[10]), climb, idle, fuel};
        const Pilot &hands = *reinterpret_cast<const Pilot *>(pilot);
        Route way(points, times, route);
        const double *f = flight;
        Flight a{kind, hands, way, f[12], f[13], f[14], {f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]}, {f[8], f[9], f[10], f[11]},
                 f[15], f[16], f[17] != 0, f[18] != 0, f[19] != 0, f[20] != 0};
        Follower follower{a, {}, f[8]};
        for (int n = 0; n < count; n++) {
            const double *o = orders + 8 * n;
            follower.waiting.push_back({o[0], o[1], o[2], o[3], {o[4], o[5], o[6], o[7]}});
        }
        std::stable_sort(follower.waiting.begin(), follower.waiting.end(), [](const Order &p, const Order &q) { return p.start < q.start; });
        for (int n = 0; n < steps; n++) {
            if (n) a.advance(dt), follower.time += dt;
            path[3 * n] = a.s.x, path[3 * n + 1] = a.s.y, path[3 * n + 2] = a.s.z;
            follower.obey(dt);
        }
        return 0;
    } catch (const Unable &) {
        return 1;
    }
}
