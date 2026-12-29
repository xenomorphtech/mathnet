# start
mathnet: a shared network of formulas. You add named formulas and contracts; it checks
contracts by random sampling (evidence, not symbolic proof). Names never change or go away.

  mathnet init                      # makes ./network.mnet; skip this if $MATHNET is set: it is
                                    # the shared network you should use
  mathnet prove - <<'EOF'           # all or nothing: added only if every contract passes
  input x ~ uniform(-1, 1)          # also normal(mean, sd) integer(lo, hi); bernoulli(p) is a bool
  input A[3,3] ~ normal(0, 1)       # matrix; b[3] is a column vector; any distribution
  let y = x - x^3 / 6               # may use earlier names only
  contract y: always abs(y - sin(x)) < 0.01 over 100k
  EOF
  mathnet observe "y - sin(x)"      # statistics of any expression; --runs 1000000 for more digits
  mathnet probe "always y < 1 with x = 0.5"      # does a claim hold? adds nothing
  mathnet search "largest c in 0..2 where CLAIM" # finds the boundary value of formula c
  mathnet list | show NAME

Every `let` needs a contract to be proven, and may rely only on inputs and proven formulas.
CLAIM is one of
  always BOOL                       # true in every run
  P(BOOL) >= 0.99    E(REAL) < 1    SD(REAL) < 0.1     # also > <= ; bound is a number
Append `over 100k` or `over 1M` for more runs (default and minimum 20k). A formula can have
several contracts, also added later. A bound must hold for the whole 99% interval, not just
the estimate: for P leave a margin of about 1.3 / sqrt(runs), i.e. 0.01 at 20k, 0.004 at 100k.
Sharing a network? Prefix your names (ann.x, ann.loss): a taken name cannot be redefined.
Operators: + - * / ^ (elementwise)  @ (matrix)  < <= > >= == !=  and or not xor =>
`and or xor not` also work on the bits of whole numbers (not: 32 bits). `^` is a power.
select(cond, a, b) instead of if, also elementwise. [a, b] is a vector, [[a, b], [c, d]] a matrix;
v[0] A[0,1] count from 0. pi, tau. Undefined (1/0) never passes. uniform excludes its upper end.
Exit code: 0 ok, 1 a claim failed, 2 mistake in the command. --json for machine output.

More, only if you need it: mathnet guide TOPIC
  functions   def, functions as arguments, loops (repeat)
  probes      conditions, sweeps, queue
  search      minimize or maximize; commit the result
  proposals   add untested formulas, test and promote them
  builtins    every built-in function
  std         library of 174 functions: stats, linalg, calculus, solvers, distributions, ml
  server      make many commands fast
  render      draw part of the network

# functions
def rmse(a, b) = sqrt(mean((a - b)^2))     # body: its parameters and earlier functions only
let e = rmse(u, v)                         # the def needs no contract, the let does
Functions can be arguments, by name or in place; the latter may use any formula:
  calc.integrate(t -> k * t^2, 0, 1, 20)     (a, b) -> a + b
Loops have a fixed, known length. Each variable is NAME = START -> NEXT:
  repeat(6, r = 1 -> (r + x / r) / 2)        # 6 steps
  repeat(i in 1..5, f = 1 -> f * i)          # both ends included
  repeat(e in v, s = 0 -> s + e)             # elements of a vector
  repeat(9, a = 0 -> b, b = 1 -> a + b)      # all step together; the value is the first
Stop early by holding the value: x -> select(done, x, next)
To tune a count or rate later, make it a formula: let n = 6, then repeat(n, ...).

# probes
probe "CLAIM [with CONDITIONS] [over N]" asks without adding, in this order. Conditions replace
an existing formula or input everywhere the claim depends on it:
  with x = 0.5      with x ~ uniform(-2, 2)      with rate = 0.1, noise = 0
A range asks once per value and shows where the answer changes (several make a grid):
  with t in 0..2 step 0.25
observe EXPR --with "x = 0.5" gives statistics under conditions.
probe --queue leaves it for a worker; work answers queued ones; probes lists them.

# search
search "smallest n in 1..50 where CLAIM"              # or largest
search "rate in 0.01..1.5 minimizing E(loss)"         # or maximizing; E, P or SD
search "smallest steps in 1..60, rate in 0.1..1.5 where CLAIM"    # several at once: the first
      is minimized, the others only have to make it work; also "a in 0..1, b in 0..1 minimizing E(loss)"
search "..." --commit-as v2                           # add v2.rate and what depends on it, proven
The searched name must be an existing formula or input holding one number, e.g. let rate = 0.3.
Add `with ...` for conditions, `step S` for a grid. Whole numbers are used if the formula is
one now. It reports the edge of the range and claims that change more than once.
If a boundary value is rejected when committed, it only just qualified: ask for some margin.

# proposals
propose FILE|- adds without checking. test [NAME...] checks contracts and records the result;
test --promote also verifies those that pass. promote NAME... verifies.
Statuses: input, proposed, passed, refuted, verified. list --status refuted shows failures.
Nothing can be edited: after a refuted `f`, propose a better one under a new name.
audit re-checks everything verified on a fresh sample.

# server
mathnet serve &      keeps the network in memory; other commands find and use it by themselves
mathnet stop
From other machines: serve --listen 0.0.0.0:7117 there; here MATHNET=tcp://HOST:7117 and
MATHNET_TOKEN=(contents of NETWORK.token). Files you name are read and written here.
Worth it from thousands of formulas or many agents. Batching statements in one prove also helps.

# render
render NAME -o out.svg [--up 3] [--down 1] [--ops] [--with "x = 0.5"]
Boxes show mean, sd and a histogram. --up and --down: steps towards inputs and users.
--ops draws single operations. With conditions, changed formulas also show their usual mean.
