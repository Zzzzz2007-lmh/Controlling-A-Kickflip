// Checks the C++ deck surface against the reference points exported from the Python model.
// Build: done by CMake (deck_surface_check). Run: deck_surface_check config/pop_geometry.txt
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/deck_surface.hpp"

int main(int argc, char **argv)
{
  if (argc < 2) {
    std::printf("usage: deck_surface_check pop_geometry.txt\n");
    return 2;
  }
  skateboard_sim::DeckSurface deck;
  deck.load(argv[1]);
  std::ifstream f(argv[1]);
  std::string line;
  int n = 0, outline_mismatch = 0;
  double max_dp = 0, max_dn = 0;
  while (std::getline(f, line)) {
    if (line.rfind("ref ", 0) != 0) continue;
    std::istringstream ss(line.substr(4));
    double x, y;
    ss >> x >> y;
    std::vector<double> v;
    double d;
    while (ss >> d) v.push_back(d);
    skateboard_sim::Vec3 p, nn;
    const bool ok = deck.top_point(x, y, p, nn);
    if (v.size() != 6) {               // "none": the Python model says the point is off the deck
      if (ok) ++outline_mismatch;
      continue;
    }
    if (!ok) { ++outline_mismatch; continue; }
    ++n;
    for (int i = 0; i < 3; ++i) {
      max_dp = std::max(max_dp, std::fabs(p[i] - v[i]));
      max_dn = std::max(max_dn, std::fabs(nn[i] - v[3 + i]));
    }
  }
  std::printf("pitch0 %.4f deg, tail tip (%.4f, %.4f, %.4f)\n", deck.pitch0 * 180 / M_PI,
              deck.tail_tip[0], deck.tail_tip[1], deck.tail_tip[2]);
  std::printf("%d points: max |dp| %.2e m, max |dn| %.2e, outline mismatches %d\n", n, max_dp, max_dn,
              outline_mismatch);
  return (max_dp < 1e-4 && max_dn < 1e-3 && outline_mismatch <= 2) ? 0 : 1;
}
