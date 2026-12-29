# mathnet

A shared, append-only network of formulas that many agents can extend at once.

    cargo build --release
    export MATHNET=my.mnet MATHNET_AGENT=alice
    mathnet init                       # --proven-only refuses proposals entirely
    mathnet prove examples/demo.mn     # goes in only if every contract passes
    mathnet propose -e 'let z = t^2
    contract z: always z >= 0'         # goes in untested
    mathnet test --promote             # test proposals, verify the ones that pass
    mathnet observe z "z - t"          # statistics of formulas or any expression
    mathnet render z --up 3 -o z.svg   # draw a region; --ops shows each operation
    mathnet audit                      # re-check everything verified, fresh sample

Add `--json` for machine output. Exit codes: 0 ok, 1 a contract failed, 2 error.

## Server

    mathnet serve &        # keeps the network in memory
    mathnet stop

While it runs, every other command on that network uses it automatically (except
`work --watch`, which keeps its own copy). The output is the same either way. The file
stays the source of truth: the server writes each commit to disk before answering, and
picks up what others append directly, so killing it loses nothing.

Programs can skip the command line and keep a connection open to `<network file>.sock`
(absolute path, symlinks resolved), one JSON object per line:

    {"args": ["prove", "-"], "source": "let y = 1 ...", "agent": "alice"}
    {"code": 0, "out": "...", "err": "", "file": null}

Only your own user can connect. Restart the server after rebuilding mathnet.

### Speed

The server remembers samples by the content of what was computed: a hash of the whole
formula under a node, down to its inputs, without formula names. Whatever changes higher
up, everything below stays valid, so a new formula or probe on top of a large network only
computes its own part. What gets kept is decided on the second use, so the first two
queries over a new part of the network are the slow ones. `serve --cache MB` sets the
memory for this (default 1024, 0 for none). Conditions (`with`) recompute from the changed formula upwards.

Samples that took a while to compute are also kept in the directory `NETWORK.cache`, so
they survive a restart or a crash; `serve --cache-disk MB` limits its size (default 4096, 0
for none). It can be deleted whenever the server is not running. A different build of
mathnet starts it afresh, since it may compute slightly different values. Keep it as
private as the network file: whoever can write to it can change results.

`cargo run --release --example bench` measures sampling itself.

### Dedicated hardware

On the machine that does the work:

    mathnet init
    mathnet serve --listen 0.0.0.0:7117      # writes network.mnet.token on first use

On each VM, with only the `mathnet` program installed:

    export MATHNET=tcp://HOST:7117 MATHNET_TOKEN=... MATHNET_AGENT=vm1

Commands then work as usual, and all sampling happens on the server. Files named in a
command (`prove file.mn`, `render -o out.svg`) are read and written on the VM; clients
cannot reach any file on the server except by appending to the network. `init`, `serve`,
`stop` and `work --watch` are only for the server machine.

`deploy/` has what runs on our server: `mathnet.service`, and `add-vm.sh LOGIN@VM`, which
installs mathnet on a VM together with an SSH tunnel to it, so the port stays private.

The connection is not encrypted, and anyone with the token can append and use CPU, so keep
the port on a private network or a VPN. To change the token, delete the token file and
restart. Agent names are taken on trust.

## Window

    cd gui && cargo run --release -- my.mnet   # without a file: $MATHNET

Shows the whole network as a graph that follows what agents add. Click a formula for its
values, contracts and neighbours; drag to pan, scroll to zoom, F to fit.
Double-click a formula for the operations inside it, back to the nearest other formulas.
"Run once" draws random inputs and plays the values through the graph; drawing a single
input again shows what depends on it. "All at once" computes each run in full and changes every
card together, up to 30 runs a second. Values can be shown in hex, in
decimal, or bit by bit as full and empty squares. Ctrl + and Ctrl - change the text size.
Right-click a card to keep its values in a floating window.
A probe is a window with formulas of your own, one per line, each in its own column. Edit them, or
set any input or formula they are built from, and see the results next to those of the run. It can
sample any number of runs too, and takes claims as `mathnet probe` does
(`always y < 2 with x = 0.5 over 100k`), with the same results. Probes are never added to the
network. The window only reads the network, and needs the file itself, so it does not work over `tcp://`. It is a separate
crate, so `mathnet` does not depend on it.

## Windows

Both programs run on Windows, except `serve`: use network files directly, or a server on Linux
over `tcp://`. Started without a file, the window asks for one. To build on Linux, with the
`mingw-w64` package and `rustup target add x86_64-pc-windows-gnu`:

    cargo build --release --target x86_64-pc-windows-gnu     # and the same in gui/

Do not let Windows and Linux machines write to one network file on a shared drive: they do not
see each other's locks.

## For agents

`mathnet guide` prints a manual of about 700 tokens, and `mathnet guide TOPIC` the details of
one subject. Telling an agent to start with `mathnet guide` is enough; it does not need this
file.

## Language

    input x ~ uniform(-1, 1)           # also normal, integer, bernoulli
    input A[3,3] ~ normal(0, 1)
    let y = sin(x)^2 + det(A)
    contract y: always y < 1000 over 20k
    contract y: P(y > 0) >= 0.4 over 100k
    contract y: E(y) < 1               # mean; SD(y) for deviation

- Boolean: `and or xor not => == != < <= > >= all any select(cond, a, b)`
- Bits: `and or xor not` of whole numbers from 0 up to 2^53, elementwise (`a xor b`; `not` flips 32
  bits). Anything else is undefined. `^` is a power, not xor.
- Linear: `A @ B`, `transpose inv det solve dot norm sum mean`, `[a, b]` (column),
  `[[a, b], [c, d]]`, `A[row, col]` from 0. `+ - * /` are elementwise.
- Non-linear: `^ exp ln sqrt sin cos tan atan tanh sigmoid relu abs floor min max`
  `asin acos sinh cosh atan2 mod ceil round erf erfc lgamma probit gammainc betainc`
- Vectors: `prod sort cumsum argmin argmax`, `range(n) ones(r, c) zeros(r, c) identity(n)`,
  `size rows cols`, `row(A, i) col(A, i) slice(v, from, to) stack(A, B)`, `cholesky`,
  `eigvals eigvecs` (symmetric matrices, largest first)
- `approx(a, b, tolerance)`, `num(bool)`, `pi`, `tau`

Functions are written out wherever they are called:

    def rmse(a, b) = sqrt(mean((a - b)^2))
    let e = rmse(w_fit, w_true)

A body can use its parameters and earlier functions, nothing else, so there is no
recursion. Parameters take any type or shape that works in the body, and can be functions
themselves, given by name or written in place:

    let area = calc.integrate(t -> t^2 * k, 0, 1, 20)
    let r = opt.newton(cos, 1, 6)
 A function claims
nothing and has no status; contracts go on the formulas that use it.

Loops have a known length and are written out step by step:

    let root = repeat(6, r = 1 -> (r + x / r) / 2)              # r starts at 1
    let fact = repeat(i in 1..5, f = 1 -> f * i)                # both ends included
    let total = repeat(e in v, s = 0 -> s + e)                  # over the elements
    let w = repeat(50, w = [0, 0] -> w + m, m = [0, 0] -> 0.9 * m - 0.1 * grad(w))

All variables step together, using the values from before the step, and the result is
the first one. Counts, ranges and indices like `v[i + 1]` must be known numbers, not
random ones. One batch can take 100,000 steps. To stop early, keep the value once it is
good enough: `x -> select(done, x, next)`.

The network itself has no loops or jumps: a formula can only use names that already
exist, and `select` is a value, not a branch.

## Standard library

`mathnet init` puts 174 functions into the network (`--bare` leaves them out):

| Group | For example |
|---|---|
| `num.` | `clamp gcd factorial choose log2 polyval logsumexp safe_div` |
| `logic.` | `majority count exactly at_least parity iff` |
| `seq.` | `linspace diff ewma autocorrelation max_drawdown` |
| `stats.` | `variance sd median quantile correlation skewness slope covariance_matrix` |
| `linalg.` | `trace outer least_squares ridge singular_values condition expm principal_axes` |
| `calc.` | `derivative gradient integrate rk4 sum` |
| `opt.` | `newton bisect minimize descend momentum fixed_point` |
| `prob.` | pdf, cdf and quantile functions; `entropy kl_divergence bayes` |
| `ml.` | `mse huber softmax cross_entropy gelu r_squared` |
| `geom.` `finance.` | `rotation haversine`, `npv loan_payment black_scholes_call` |

    mathnet list --prefix stats.        # browse
    mathnet show stats.quantile         # read a definition
    mathnet std                         # add missing ones to an older network

They are ordinary functions, copied into the network so that a newer mathnet cannot
change what your formulas mean. A quantile function turns a uniform input into another
distribution: `let wait = prob.exponential_quantile(u, 4)`. Methods in `opt.` and `calc.`
take a fixed number of steps and do not check that they converged; add a contract.

The tests compare every one with SciPy (`tests/make_std_values.py`).

## Probes

A probe asks a question. It is recorded so others can see the answer, but it never
changes a formula or its status, and does not wait for the disk like a commit does.

    mathnet probe "always y < 2"
    mathnet probe "P(y > 1) >= 0.9 with x = 0.5, b ~ uniform(0, 1) over 100k"
    mathnet probe --queue "E(y) < 1 with x = x + 0.1"   # leave it for a worker
    mathnet work --watch                                # answer queued probes
    mathnet probes --open
    mathnet probe "always y < 2 with x in 0..1 step 0.1"  # one probe per value
    mathnet render y --with "x = 0.5" -o y.svg          # watch it ripple
    mathnet observe y --with "x = 0.5"                  # look, without a claim

`with` replaces a formula everywhere the claim is built from it, so whatever used to
feed that formula no longer matters. The new value can be a number, an expression or a
distribution. It applies by name: a formula that spells out the same expression itself
is not affected. Conditions that cannot influence the claim are an error.

A sweep shows between which points the answer changes. It says nothing about values
between two points that agree. Several ranges make a grid, up to 1000 points.

In a drawing, `given` formulas were set by a condition and `altered` ones are built
from them. Their verified status does not carry over, so it is not shown.

## Search

    mathnet search "smallest steps in 1..50 where always approx(r, sqrt(a), 1e-6)"
    mathnet search "largest rate in 0..2 where P(err < 0.1) >= 0.98 with noise = 0"
    mathnet search "rate in 0.01..1.5 minimizing E(err)"        # or maximizing; P, E, SD
    mathnet search "rate in 0.01..1.5 minimizing E(err)" --commit-as tuned

Several formulas can vary at once, up to six:

    mathnet search "smallest steps in 1..60, rate in 0.1..1.5 where P(err < 0.1) >= 0.98"
    mathnet search "rate in 0.1..1.5, keep in 0..0.9 minimizing E(err)"

With `smallest` or `largest` that applies to the first; the others only have to make the
claim hold. This is a guided search, mostly with 2,000 runs per try and full runs for the
best candidates: it can miss a better combination, and it assumes that if the claim cannot
hold for one value of the first formula, it cannot for harder ones either.

For one formula, search tries 21 values across the range and then closes in on the best one. It can miss
something narrower than that spacing. Without `step`, it uses whole numbers if the
formula is one now (or an `integer` input), and otherwise thousandths of the range.

`--commit-as tuned` adds `tuned.rate = ...` and a `tuned.` version of each formula
between it and the claim; the originals stay. It goes in only if, on a sample the search
never saw, the claim holds (or the statistic beats the current version) and every
contract already verified for those formulas still holds. If the winner only just
qualified it may be rejected: ask for a wider margin or more runs.

## Rules

- A name is defined once and never changes. Repeating the same definition is a no-op.
- A verified formula has at least one contract and is built only from inputs and
  verified formulas.
- Contracts are checked on their own random sample. Exploring with `observe`, `probe` or
  `search` never shows it.
- Undefined results (1/0, ln(-1), overflow) never satisfy a contract.

## What "verified" means

It is statistical evidence, not a symbolic proof. `always` over 20,000 runs shows a
failure rate below about 0.02% (99% confidence) under the declared input
distributions; a rarer counterexample can still exist. `P`, `E` and `SD` bounds must
hold with a ~99.5% confidence margin, not just in the observed sample. Contracts are
only as strong as they are written: `always y == y` passes for most things.

## Layout

`net` columns of node components · `parse` language · `eval` sampling · `verify`
contracts · `store` shared log · `render` SVG · `commands` · `server`. The file is JSON lines, one commit per
line. It is trusted: someone who edits it by hand can bypass verification (`audit`
catches false claims).

## License

GNU General Public License, version 3 or (at your option) any later version. See
[LICENSE](LICENSE).
