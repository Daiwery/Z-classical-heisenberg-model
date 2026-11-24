#include "Z1.h"
#include "chebyshev.h"

/* The maximum absolute error of each approximation is 1e-4. */
namespace mu_approx {
// clang-format off
const auto mu1_chebyshev_series = ChebyshevSeries<float, 17>({ 
0.18703921616794988,
0.0,
-0.1653586153090057,
0.0,
-0.020983215977905888,
0.0,
-0.001478371647340981,
0.0,
0.0006603657019333646,
0.0,
0.00020927750221129833,
0.0,
-4.6829783008338284e-05,
0.0,
-4.4059590350562956e-05,
0.0,
-4.765261115375937e-06,
});

const auto mu2_chebyshev_series = ChebyshevSeries<float, 17>({ 
0.7763049682575547,
0.0,
0.2029188639391858,
0.0,
0.025854580992429103,
0.0,
-0.002830326322934789,
0.0,
-0.0024538333633540885,
0.0,
-0.0001857908239492032,
0.0,
0.00031600776178441873,
0.0,
0.00011910126651704626,
0.0,
-1.7783436181790108e-05,
});
const auto mu3_chebyshev_series = ChebyshevSeries<float, 33>({
0.537540661352909,
0.0,
0.36186934638638646,
0.0,
0.09457935363404413,
0.0,
0.011213300214333402,
0.0,
-0.003629580996287762,
0.0,
-0.0019428043375408583,
0.0,
-1.1241551859958494e-06,
0.0,
0.00030809706285324427,
0.0,
9.70684352230284e-05,
});
// clang-format on
}  // namespace mu_approx

float mu1(float m) { return mu_approx::mu1_chebyshev_series.eval({ m }); }
float mu2(float m) { return mu_approx::mu2_chebyshev_series.eval({ m }); }
float mu3(float m) { return mu_approx::mu3_chebyshev_series.eval({ m }); }
