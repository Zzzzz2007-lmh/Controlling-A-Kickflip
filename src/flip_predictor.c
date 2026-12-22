/* Fast torque-free predictor for the weight-shift controller (flip_control.Predictor in C, loaded with ctypes).

   For K weight plans at once: from attitude R0 (deck -> world), world angular momentum L and present pair positions
   u0, the pairs move toward u_cmd[k] at the rope speed `rate` (u per s) while the deck rotates torque-free with the
   inertia I(u) (bilinear in the table); midpoint (2nd order) steps of about dt. Writes the attitude at `horizon`
   for each plan to R_out (K x 3 x 3, row-major). Same maths as the numpy version, ~100x faster: the ROS node has
   to plan every 10 ms while Gazebo shares the CPU. */
#include <math.h>

static void inertia(const double *tab, int N, const double *uin, double I[9])
{
  const int n = N - 1;
  double u[2], f[2], a[2];
  int i[2];
  for (int k = 0; k < 2; ++k) {
    u[k] = uin[k] < -1 ? -1 : (uin[k] > 1 ? 1 : uin[k]);
    f[k] = (u[k] + 1) / 2 * n;
    i[k] = (int)floor(f[k]);
    if (i[k] < 0) i[k] = 0;
    if (i[k] > n - 1) i[k] = n - 1;
    a[k] = f[k] - i[k];
  }
  double v[6];
  const double *t00 = tab + ((i[0] * N) + i[1]) * 6, *t10 = tab + (((i[0] + 1) * N) + i[1]) * 6;
  const double *t01 = tab + ((i[0] * N) + i[1] + 1) * 6, *t11 = tab + (((i[0] + 1) * N) + i[1] + 1) * 6;
  for (int c = 0; c < 6; ++c)
    v[c] = (1 - a[0]) * (1 - a[1]) * t00[c] + a[0] * (1 - a[1]) * t10[c] + (1 - a[0]) * a[1] * t01[c] +
           a[0] * a[1] * t11[c];
  I[0] = v[0]; I[4] = v[1]; I[8] = v[2];
  I[1] = I[3] = v[3];
  I[2] = I[6] = v[4];
  I[5] = I[7] = v[5];
}

static void solve3(const double A[9], const double b[3], double x[3])
{
  const double c0 = A[4] * A[8] - A[5] * A[7], c1 = A[5] * A[6] - A[3] * A[8], c2 = A[3] * A[7] - A[4] * A[6];
  const double det = A[0] * c0 + A[1] * c1 + A[2] * c2;
  double inv[9];
  inv[0] = c0; inv[1] = A[2] * A[7] - A[1] * A[8]; inv[2] = A[1] * A[5] - A[2] * A[4];
  inv[3] = c1; inv[4] = A[0] * A[8] - A[2] * A[6]; inv[5] = A[2] * A[3] - A[0] * A[5];
  inv[6] = c2; inv[7] = A[1] * A[6] - A[0] * A[7]; inv[8] = A[0] * A[4] - A[1] * A[3];
  for (int r = 0; r < 3; ++r) x[r] = (inv[3 * r] * b[0] + inv[3 * r + 1] * b[1] + inv[3 * r + 2] * b[2]) / det;
}

/* body angular velocity: I(u)^-1 R^T L */
static void omega(const double R[9], const double L[3], const double *tab, int N, const double u[2], double w[3])
{
  double Lb[3], I[9];
  for (int c = 0; c < 3; ++c) Lb[c] = R[c] * L[0] + R[3 + c] * L[1] + R[6 + c] * L[2];
  inertia(tab, N, u, I);
  solve3(I, Lb, w);
}

/* R <- R exp(phi) (Rodrigues) */
static void rot_step(const double R[9], const double phi[3], double out[9])
{
  const double th = sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]);
  double a, b;
  if (th < 1e-9) { a = 1.0; b = 0.5; }
  else { a = sin(th) / th; b = (1 - cos(th)) / (th * th); }
  const double K[9] = {0, -phi[2], phi[1], phi[2], 0, -phi[0], -phi[1], phi[0], 0};
  double KK[9], E[9];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      KK[3 * r + c] = K[3 * r] * K[c] + K[3 * r + 1] * K[3 + c] + K[3 * r + 2] * K[6 + c];
  for (int k = 0; k < 9; ++k) E[k] = (k % 4 == 0 ? 1.0 : 0.0) + a * K[k] + b * KK[k];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      out[3 * r + c] = R[3 * r] * E[c] + R[3 * r + 1] * E[3 + c] + R[3 * r + 2] * E[6 + c];
}

void predict(const double *R0, const double *L, const double *u0, const double *u_cmd, int K, double horizon,
             double dt, const double *rate, const double *tab, int N, double *R_out)
{
  int n = (int)ceil(horizon / dt);
  if (n < 1) n = 1;
  const double h = horizon / n;
  for (int k = 0; k < K; ++k) {
    double R[9], u[2] = {u0[0], u0[1]};
    for (int i = 0; i < 9; ++i) R[i] = R0[i];
    if (horizon > 0) {
      for (int s = 0; s < n; ++s) {
        double step[2], w1[3], w2[3], Rm[9], um[2], phi[3];
        for (int j = 0; j < 2; ++j) {
          const double lim = rate[j] * h, d = u_cmd[2 * k + j] - u[j];
          step[j] = d < -lim ? -lim : (d > lim ? lim : d);
          um[j] = u[j] + step[j] / 2;
        }
        omega(R, L, tab, N, u, w1);
        for (int j = 0; j < 3; ++j) phi[j] = w1[j] * (h / 2);
        rot_step(R, phi, Rm);
        omega(Rm, L, tab, N, um, w2);
        for (int j = 0; j < 3; ++j) phi[j] = w2[j] * h;
        double Rn[9];
        rot_step(R, phi, Rn);
        for (int i = 0; i < 9; ++i) R[i] = Rn[i];
        u[0] += step[0];
        u[1] += step[1];
      }
    }
    for (int i = 0; i < 9; ++i) R_out[9 * k + i] = R[i];
  }
}
