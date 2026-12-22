// Deck top surface of the skateboard, the same surface as tools/pop_flick.py (MuJoCo study) uses.
//
// The deck is described along its centreline arc length s (0 at the centre, +-HALF_LEN at the tips):
//   * centreline: flat to |s| = kick_start, then a kick_r radius arc into a straight kick at kick_ang,
//   * concave:    circular, radius r_conc, full to |s| = conc_full, smoothly faded out by conc_zero,
//   * outline:    half-width w(s) from the deck DXF (table in config/pop_geometry.txt).
// Everything is in the deck link frame: x forward (nose), y left, z up, origin at the deck centre (mid-plane).
//
// Header-only so the plugin and the test program share exactly one copy.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace skateboard_sim
{
using Vec3 = std::array<double, 3>;

inline Vec3 sub(const Vec3 &a, const Vec3 &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 cross(const Vec3 &a, const Vec3 &b)
{
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// Linear interpolation like numpy.interp (clamped at both ends). xs must be increasing.
inline double interp(double x, const std::vector<double> &xs, const std::vector<double> &ys)
{
  if (x <= xs.front()) return ys.front();
  if (x >= xs.back()) return ys.back();
  const auto it = std::upper_bound(xs.begin(), xs.end(), x);
  const size_t i = static_cast<size_t>(it - xs.begin());
  const double t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[i - 1] + t * (ys[i] - ys[i - 1]);
}

class DeckSurface
{
public:
  double t_deck{0}, half_len{0}, r_conc{0}, kick_start{0}, kick_r{0}, kick_ang{0}, conc_full{0}, conc_zero{0};
  double pitch0{0};       // tail-strike attitude, nose up (rad)
  Vec3 tail_tip{0, 0, 0}; // bottom corner of the deck at the tail end (deck frame)

  // Load config/pop_geometry.txt (written by tools/export_pop_geometry.py).
  void load(const std::string &path)
  {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open deck geometry file " + path);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream ss(line);
      std::string key;
      ss >> key;
      if (key == "ref") continue;
      std::vector<double> v;
      double d;
      while (ss >> d) v.push_back(d);
      if (key == "hw_s") hw_s_ = v;
      else if (key == "hw_w") hw_w_ = v;
      else if (key == "tail_tip" && v.size() == 3) tail_tip = {v[0], v[1], v[2]};
      else if (v.size() == 1) {
        if (key == "t_deck") t_deck = v[0];
        else if (key == "half_len") half_len = v[0];
        else if (key == "r_conc") r_conc = v[0];
        else if (key == "kick_start") kick_start = v[0];
        else if (key == "kick_r") kick_r = v[0];
        else if (key == "kick_ang") kick_ang = v[0];
        else if (key == "conc_full") conc_full = v[0];
        else if (key == "conc_zero") conc_zero = v[0];
        else if (key == "pitch0") pitch0 = v[0];
      }
    }
    if (hw_s_.size() < 2 || hw_s_.size() != hw_w_.size() || half_len <= 0)
      throw std::runtime_error("deck geometry file " + path + " is incomplete");
    // x(s) lookup table, same resolution as pop_flick.py (4001 samples): used to find s from x
    const int n = 4001;
    s_tab_.resize(n);
    x_tab_.resize(n);
    for (int i = 0; i < n; ++i) {
      s_tab_[i] = -half_len + 2.0 * half_len * i / (n - 1);
      double x, z, phi;
      centreline(s_tab_[i], x, z, phi);
      x_tab_[i] = x;
    }
  }

  // centreline point (x, z) and tangent angle phi at arc length s
  void centreline(double s, double &x, double &z, double &phi) const
  {
    const double a = std::fabs(s);
    const double sg = (s > 0) - (s < 0);
    const double s1 = kick_start + kick_r * kick_ang;
    if (a <= kick_start) {
      x = a; z = 0; phi = 0;
    } else if (a <= s1) {
      const double p = (a - kick_start) / kick_r;
      x = kick_start + kick_r * std::sin(p); z = kick_r * (1 - std::cos(p)); phi = p;
    } else {
      const double x1 = kick_start + kick_r * std::sin(kick_ang), z1 = kick_r * (1 - std::cos(kick_ang));
      x = x1 + (a - s1) * std::cos(kick_ang); z = z1 + (a - s1) * std::sin(kick_ang); phi = kick_ang;
    }
    x *= sg;
    phi *= sg;
  }

  double concave_fade(double s) const
  {
    double u = (std::fabs(s) - conc_full) / (conc_zero - conc_full);
    u = std::clamp(u, 0.0, 1.0);
    return 1 - (3 * u * u - 2 * u * u * u);
  }

  Vec3 mid_surface(double s, double y) const
  {
    double x, z, phi;
    centreline(s, x, z, phi);
    const double zc = concave_fade(s) * (r_conc - std::sqrt(r_conc * r_conc - y * y));
    return {x - zc * std::sin(phi), y, z + zc * std::cos(phi)};
  }

  Vec3 surface_normal(double s, double y) const
  {
    const double h = 1e-5;
    const Vec3 ds = sub(mid_surface(s + h, y), mid_surface(s - h, y));
    const Vec3 dy = sub(mid_surface(s, y + h), mid_surface(s, y - h));
    Vec3 n = cross(ds, dy);
    const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    return {n[0] / l, n[1] / l, n[2] / l};
  }

  double half_width(double s) const { return interp(std::fabs(s), hw_s_, hw_w_); }

  // Top-surface point and outward normal above deck-frame (x, y). False if (x, y) is outside the outline.
  bool top_point(double xd, double yd, Vec3 &point, Vec3 &normal) const
  {
    if (xd < x_tab_.front() || xd > x_tab_.back()) return false;
    const double s = interp(xd, x_tab_, s_tab_);
    if (std::fabs(yd) > half_width(s)) return false;
    normal = surface_normal(s, yd);
    const Vec3 m = mid_surface(s, yd);
    const double off = t_deck / 2;
    point = {m[0] + off * normal[0], m[1] + off * normal[1], m[2] + off * normal[2]};
    return true;
  }

private:
  std::vector<double> hw_s_, hw_w_, s_tab_, x_tab_;
};

}  // namespace skateboard_sim
