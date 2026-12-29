"""Writes tests/std_values.txt: what the standard library should give, worked out
independently with NumPy and SciPy. Format: tolerance | expression | values."""
import math, numpy as np
from scipy import stats as st, special as sp, linalg as la, integrate, optimize
rows = []
def t(expr, want, tol=1e-9):
    rows.append(f"{tol} | {expr} | " + " ".join(repr(float(x)) for x in np.asarray(want, float).ravel()))
def lit(a):
    a = np.asarray(a).tolist()
    return str(a)
v = np.array([3., 1., 4., 1.5, 9., 2.6]); w = np.array([2., 7., 1., 8., 2.8, 1.8])
V, W = lit(v), lit(w)
X = np.array([[1., 2.], [2., 1.5], [3., 5.], [4., 3.], [5.5, 8.]]); XS = lit(X); y = np.array([1., 2., 2.5, 4., 5.]); Y = lit(y)
A = np.array([[4., 1., 0.5], [1., 3., 0.2], [0.5, 0.2, 2.]]); AS = lit(A)
B = np.array([[1., 2.], [3., -1.]]); BS = lit(B)
u3, w3 = np.array([1., 2., 3.]), np.array([-1., 0.5, 2.]); U3, W3 = lit(u3), lit(w3)
# built-in functions
for x in [-6, -2.6, -2.4, -0.3, 0, 1e-8, 0.7, 2.49, 2.51, 5]: t(f"erf({x})", sp.erf(x), 1e-14)
for x in [-1, 0.5, 2, 2.4]: t(f"erfc({x})", sp.erfc(x), 1e-14)
for x in [3, 6, 15, 25]: t(f"erfc({x}) / {float(sp.erfc(x))!r}", 1, 1e-12)
for x in [0.01, 0.4, 1, 1.5, 2, 3.7, 10, 150.5, -0.5, -3.3]: t(f"lgamma({x})", sp.gammaln(x), 1e-11)
for p in [1e-12, 1e-4, 0.02, 0.03, 0.3, 0.5, 0.77, 0.999]: t(f"probit({p})", st.norm.ppf(p), 1e-10)
for a, x in [(0.5, 0.2), (0.5, 3), (3, 2), (3, 9), (50, 45), (50, 60), (2000, 2010), (1e5, 1e5), (2, 0)]: t(f"gammainc({a}, {x})", sp.gammainc(a, x), 1e-9)
for x, a, b in [(0.3, 2, 3), (0.9, 2, 3), (0.5, 0.5, 0.5), (0.01, 5, 0.3), (0.5, 300, 310), (0, 1, 2), (1, 1, 2)]: t(f"betainc({x}, {a}, {b})", sp.betainc(a, b, x), 1e-11)
t(f"eigvals({AS})", np.linalg.eigvalsh(A)[::-1]); t(f"cholesky({AS})", np.linalg.cholesky(A))
t(f"eigvecs({AS}) @ (transpose(eigvecs({AS})) * (eigvals({AS}) @ [[1, 1, 1]]))", A)
t(f"sort({V})", np.sort(v)); t(f"cumsum({V})", np.cumsum(v)); t(f"prod({V})", v.prod())
t(f"[argmax({V}), argmin({V}), size({XS}), rows({XS}), cols({XS})]", [4, 1, 10, 5, 2])
t(f"row({XS}, 2)", X[2]); t(f"col({XS}, 1)", X[:, 1]); t(f"slice({V}, 1, 3)", v[1:4]); t(f"stack({BS}, {XS})", np.vstack([B, X]))
t("[asin(0.3), acos(0.3), sinh(0.3), cosh(0.3), atan2(-1, -2), mod(-7, 3), mod(7, -3), mod(5.5, 2), ceil(1.2), round(2.5), pi, tau]",
  [math.asin(.3), math.acos(.3), math.sinh(.3), math.cosh(.3), math.atan2(-1, -2), -7 % 3, 7 % -3, 1.5, 2, 3, math.pi, math.tau])
t("identity(2) + ones(2, 2) - zeros(2, 2)", [2, 1, 1, 2]); t("range(3) + ones(3)", [1, 2, 3])
# num
t("[num.square(3), num.cube(-2), num.sign(-4), num.sign(0), num.step(0), num.clamp(5, 0, 2), num.lerp(2, 6, 0.25), num.smoothstep(0.25), num.hypot(3, 4), num.cbrt(-27)]",
  [9, -8, -1, 0, 1, 2, 3, 0.15625, 5, -3])
t("[num.log(8, 2), num.log2(10), num.log10(1000), num.frac(-1.25), num.round_to(7.3, 0.5), num.safe_div(1, 0, 9), num.safe_div(6, 3, 9), num.radians(90), num.degrees(pi)]",
  [3, math.log2(10), 3, .75, 7.5, 9, 2, math.pi / 2, 180])
t("[num(num.is_whole(3)), num(num.is_whole(3.5)), num(num.is_even(4)), num(num.is_even(-3)), num(num.divides(3, 12)), num(num.divides(5, 12))]", [1, 0, 1, 0, 1, 0])
t("[num.gcd(1071, 462), num.gcd(0, 5), num.gcd(832040, 514229), num.lcm(4, 6)]", [21, 5, 1, 12])
t("[num.gamma(5), num.gamma(0.5), num.gamma(-0.5), num.gamma(-1.5), num.beta(2, 3.5), num.factorial(10), num.choose(52, 5)]",
  [24, sp.gamma(.5), sp.gamma(-.5), sp.gamma(-1.5), sp.beta(2, 3.5), 3628800, 2598960])
t(f"[num.logsumexp({V}), num.logsumexp([1000, 1000]), num.polyval([2, -1, 3], 4), num.relative_error(9, 10)]", [sp.logsumexp(v), 1000 + math.log(2), 31, .1])
# logic
T = "[true, false, true]"
t(f"[num(logic.nand(true, true)), num(logic.nor(false, false)), num(logic.iff(true, false)), logic.count({T}), num(logic.majority({T})), num(logic.exactly({T}, 2)), num(logic.at_least({T}, 3)), num(logic.parity({T}))]",
  [0, 1, 0, 2, 1, 1, 0, 0])
# seq
t("seq.linspace(1, 2, 5)", np.linspace(1, 2, 5)); t(f"seq.diff({V})", np.diff(v))
d = v - v.mean(); e = v[0]
for x in v: e = .3 * x + .7 * e
top = np.maximum.accumulate(v)
t(f"[seq.first({V}), seq.last({V}), seq.autocorrelation({V}, 2), seq.ewma({V}, 0.3), num(seq.is_increasing({V})), num(seq.is_increasing([1, 2, 3])), seq.max_drawdown({V})]",
  [3, 2.6, (d[2:] * d[:-2]).sum() / (d * d).sum(), e, 0, 1, (top - v).max()])
# stats
t(f"[stats.variance({V}), stats.sd({V}), stats.standard_error({V}), stats.covariance({V}, {W}), stats.correlation({V}, {W})]",
  [v.var(ddof=1), v.std(ddof=1), st.sem(v), np.cov(v, w)[0, 1], np.corrcoef(v, w)[0, 1]])
t(f"[stats.quantile({V}, 0), stats.quantile({V}, 0.33), stats.quantile({V}, 1), stats.median({V}), stats.iqr({V}), stats.mad({V}), stats.spread({V}), stats.rms({V})]",
  [1, np.quantile(v, .33), 9, np.median(v), st.iqr(v), st.median_abs_deviation(v), 8, math.sqrt((v**2).mean())])
t(f"[stats.geometric_mean({V}), stats.harmonic_mean({V}), stats.weighted_mean({V}, {W}), stats.moment({V}, 3), stats.skewness({V}), stats.excess_kurtosis({V})]",
  [st.gmean(v), st.hmean(v), np.average(v, weights=w), st.moment(v, 3), st.skew(v), st.kurtosis(v)])
t(f"stats.zscores({V})", st.zscore(v, ddof=1))
lr = st.linregress(v, w)
t(f"[stats.t_statistic({V}, 2), stats.welch_t({V}, {W}), stats.slope({V}, {W}), stats.intercept({V}, {W})]",
  [st.ttest_1samp(v, 2).statistic, st.ttest_ind(v, w, equal_var=False).statistic, lr.slope, lr.intercept])
t(f"stats.column_means({XS})", X.mean(0)); t(f"stats.centered({XS})", X - X.mean(0)); t(f"stats.covariance_matrix({XS})", np.cov(X.T))
# linalg
t("linalg.unit(3, 1)", [0, 1, 0]); t(f"linalg.trace({AS})", 9); t(f"linalg.diagonal({AS})", np.diag(A)); t(f"linalg.diagonal_matrix({U3})", np.diag(u3))
t(f"linalg.outer({U3}, [1, 5])", np.outer(u3, [1, 5])); t(f"linalg.cross({U3}, {W3})", np.cross(u3, w3)); t(f"linalg.normalize({U3})", u3 / la.norm(u3))
t(f"linalg.cosine({U3}, {W3})", u3 @ w3 / la.norm(u3) / la.norm(w3)); t(f"linalg.project({U3}, {W3})", w3 * (u3 @ w3) / (w3 @ w3))
t(f"linalg.beside({BS}, [5, 6])", np.column_stack([B, [5, 6]])); t(f"linalg.quadratic_form({U3}, {AS})", u3 @ A @ u3); t(f"linalg.power({BS}, 5)", np.linalg.matrix_power(B, 5))
t(f"linalg.expm({BS})", la.expm(B)); t("linalg.expm([[0, 20], [-20, 0]])", la.expm(np.array([[0, 20.], [-20, 0]])), 1e-8)
t(f"[num(linalg.is_symmetric({AS})), num(linalg.is_symmetric({BS}))]", [1, 0])
s = np.linalg.svd(X, compute_uv=False); t(f"linalg.singular_values({XS})", s); t(f"[linalg.spectral_norm({XS}), linalg.condition({XS})]", [s[0], s[0] / s[1]])
t(f"linalg.least_squares({XS}, {Y})", np.linalg.lstsq(X, y, rcond=None)[0]); t(f"linalg.ridge({XS}, {Y}, 0.5)", la.solve(X.T @ X + .5 * np.eye(2), X.T @ y)); t(f"linalg.pseudo_inverse({XS})", np.linalg.pinv(X))
ev, U = np.linalg.eigh(np.cov(X.T)); U = U[:, ::-1]; U = U * np.sign(U[np.abs(U).argmax(0), [0, 1]])
t(f"linalg.principal_axes({XS})", U); t(f"linalg.explained_variance({XS})", ev[::-1] / ev.sum())
# calc and opt
t("[calc.derivative(sin, 1), calc.derivative(t -> t^3, 2), calc.derivative(x -> x^2, 1000)]", [math.cos(1), 12, 2000], 1e-4)
t("calc.second_derivative(exp, 1)", math.e, 1e-5); t("calc.gradient(v -> v[0]^2 * v[1], [3, 5])", [30, 9], 1e-6)
t("[calc.integrate(sin, 0, pi, 20), calc.integrate(t -> exp(-t^2), -1, 2, 40)]", [2, integrate.quad(lambda x: math.exp(-x * x), -1, 2)[0]], 1e-6)
t("[calc.euler((t, y) -> y, 1, 0, 1, 10), calc.sum(k -> 1 / k^2, 1, 50)]", [1.1**10, sum(1 / k**2 for k in range(1, 51))])
t("calc.rk4((t, y) -> [y[1], -y[0]], [0, 1], 0, 2, 40)", [math.sin(2), math.cos(2)], 1e-6)
t("[opt.fixed_point(cos, 1, 100), opt.newton(x -> x^2 - 2, 1, 7), opt.bisect(x -> x^3 - 5, 0, 5, 50), opt.minimize(x -> (x - 1.3)^2, -4, 9, 80)]", [optimize.brentq(lambda x: math.cos(x) - x, 0, 1, xtol=1e-14), math.sqrt(2), 5**(1 / 3), 1.3], 1e-6)
t("opt.descend(v -> (v[0] - 1)^2 + 2 * (v[1] + 2)^2, [0, 0], 0.2, 80)", [1, -2], 1e-6); t("opt.momentum(v -> (v[0] - 1)^2 + 2 * (v[1] + 2)^2, [0, 0], 0.05, 0.6, 150)", [1, -2], 1e-6)
# prob
t("[prob.normal_pdf(1, 0.5, 2), prob.normal_cdf(1, 0.5, 2), prob.normal_quantile(0.2, 0.5, 2), prob.lognormal_pdf(2, 0.1, 0.5), prob.lognormal_cdf(2, 0.1, 0.5), prob.lognormal_quantile(0.3, 0.1, 0.5)]",
  [st.norm.pdf(1, .5, 2), st.norm.cdf(1, .5, 2), st.norm.ppf(.2, .5, 2)] + [f(z, .5, scale=math.exp(.1)) for f, z in [(st.lognorm.pdf, 2), (st.lognorm.cdf, 2), (st.lognorm.ppf, .3)]])
t("prob.normal_cdf(-20, 0, 1) * 1e88", st.norm.cdf(-20) * 1e88, 1e-8)
t("[prob.exponential_pdf(0.4, 3), prob.exponential_pdf(-1, 3), prob.exponential_cdf(0.4, 3), prob.exponential_quantile(0.4, 3), prob.weibull_cdf(2, 1.5, 3), prob.weibull_cdf(-2, 1.5, 3), prob.weibull_quantile(0.6, 1.5, 3)]",
  [st.expon.pdf(.4, scale=1 / 3), 0, st.expon.cdf(.4, scale=1 / 3), st.expon.ppf(.4, scale=1 / 3), st.weibull_min.cdf(2, 1.5, scale=3), 0, st.weibull_min.ppf(.6, 1.5, scale=3)])
t("[prob.pareto_quantile(0.3, 2.5, 4), prob.logistic_quantile(0.3, 1, 2), prob.cauchy_quantile(0.3, 1, 2), prob.triangular_quantile(0.1, 1, 2, 5), prob.triangular_quantile(0.8, 1, 2, 5)]",
  [st.pareto.ppf(.3, 2.5, scale=4), st.logistic.ppf(.3, 1, 2), st.cauchy.ppf(.3, 1, 2), st.triang.ppf(.1, .25, 1, 4), st.triang.ppf(.8, .25, 1, 4)])
t("[prob.gamma_pdf(2, 3, 1.5), prob.gamma_cdf(2, 3, 1.5), prob.chi2_cdf(5, 4), prob.beta_pdf(0.3, 2, 5), prob.beta_cdf(0.3, 2, 5), prob.t_cdf(1.3, 7), prob.t_cdf(-2, 3), prob.f_cdf(2, 3, 9)]",
  [st.gamma.pdf(2, 3, scale=1 / 1.5), st.gamma.cdf(2, 3, scale=1 / 1.5), st.chi2.cdf(5, 4), st.beta.pdf(.3, 2, 5), st.beta.cdf(.3, 2, 5), st.t.cdf(1.3, 7), st.t.cdf(-2, 3), st.f.cdf(2, 3, 9)])
t("[prob.binomial_pmf(3, 10, 0.4), prob.binomial_cdf(3, 10, 0.4), prob.binomial_cdf(10, 10, 0.4), prob.binomial_cdf(0, 10, 0.4), prob.poisson_pmf(3, 2.5), prob.poisson_cdf(3, 2.5)]",
  [st.binom.pmf(3, 10, .4), st.binom.cdf(3, 10, .4), 1, st.binom.cdf(0, 10, .4), st.poisson.pmf(3, 2.5), st.poisson.cdf(3, 2.5)])
t("[prob.entropy([0.5, 0.5, 0]), prob.kl_divergence([0.5, 0.5], [0.9, 0.1]), prob.bayes(0.01, 0.9, 0.05)]", [math.log(2), st.entropy([.5, .5], [.9, .1]), .009 / (.009 + .0495)])
# ml
r = v - w; h = np.where(abs(r) <= 2, r * r / 2, 2 * (abs(r) - 1))
t(f"[ml.mse({V}, {W}), ml.rmse({V}, {W}), ml.mae({V}, {W}), ml.huber({V}, {W}, 2), ml.r_squared({V}, {W})]", [(r * r).mean(), math.sqrt((r * r).mean()), abs(r).mean(), h.mean(), 1 - (r * r).sum() / ((w - w.mean())**2).sum()])
t("ml.log_loss([0.9, 0.2], [true, false])", -(math.log(.9) + math.log(.8)) / 2); t(f"ml.softmax({V})", sp.softmax(v)); t(f"[ml.cross_entropy({V}, 2), ml.accuracy([1, 2, 3, 4], [1, 2, 0, 4])]", [-sp.log_softmax(v)[2], .75])
t("[ml.softplus(-3), ml.softplus(800), ml.leaky_relu(-2, 0.1), ml.gelu(0.7), ml.silu(0.7)]", [math.log1p(math.exp(-3)), 800, -.2, .7 * st.norm.cdf(.7), .7 * sp.expit(.7)]); t(f"ml.dense({BS}, [1, 2], [3, 4])", B @ [3, 4] + [1, 2])
# geom
t(f"[geom.distance({U3}, {W3}), geom.angle({U3}, {W3}), geom.circle_area(2), geom.sphere_volume(2), geom.triangle_area(3, 4, 5)]", [la.norm(u3 - w3), math.acos(u3 @ w3 / la.norm(u3) / la.norm(w3)), 4 * math.pi, 32 / 3 * math.pi, 6])
t("geom.rotation(pi / 2) @ [1, 0]", [0, 1]); t("geom.haversine(0, 0, 0, pi / 2, 2)", math.pi)
# finance
C = lambda S, K, r, s, T: S * st.norm.cdf((math.log(S / K) + (r + s * s / 2) * T) / s / T**.5) - K * math.exp(-r * T) * st.norm.cdf((math.log(S / K) + (r - s * s / 2) * T) / s / T**.5)
P = lambda S, K, r, s, T: C(S, K, r, s, T) - S + K * math.exp(-r * T)
t("[finance.compound(100, 0.05, 10), finance.present_value(100, 0.05, 10), finance.loan_payment(1000, 0.01, 12), finance.npv(0.1, [-100, 60, 70])]", [100 * 1.05**10, 100 / 1.05**10, 1000 * .01 / (1 - 1.01**-12), -100 + 60 / 1.1 + 70 / 1.21])
t(f"[finance.sharpe({V}, 0.5), finance.black_scholes_call(100, 95, 0.03, 0.2, 0.5), finance.black_scholes_put(100, 95, 0.03, 0.2, 0.5)]", [(v.mean() - .5) / v.std(ddof=1), C(100, 95, .03, .2, .5), P(100, 95, .03, .2, .5)])
open(__file__.replace("make_std_values.py", "std_values.txt"), "w").write("\n".join(rows) + "\n")
print(len(rows), "rows")
