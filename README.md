# Understanding Modern LLMs - coursebook

An evolving Quarto website built from the learning sessions, with typeset mathematics, expandable worked solutions, executable Python examples, and interactive figures. Units may be recorded in parts; clearly mark their current scope and in-progress status.

No Quarto account is required. Install the open-source Quarto CLI locally, or let the GitHub Actions workflow render the source.

## Local use

Requirements: Quarto 1.11.9 or a compatible later release. The publishing build renders HTML only.

~~~sh
quarto render --to html
quarto preview
~~~

The rendered website is written to the _book directory. The entry point is _book/index.html. If an older local build contains understanding-modern-llms.pdf, remove that generated file before serving or uploading the output directory.

Lesson sources live in units/. A .qmd file is Markdown with Quarto metadata and optional computational features. This book does not execute Python or R during rendering; check the Python worked examples separately.

## Updating the book

1. Update the chapter source and typeset worked solutions.
2. Check worked calculations and code, render HTML, and inspect equations, links, expandable solutions, and interactive figures at desktop and tablet widths.
3. Commit and push to main.

The GitHub Actions workflow builds HTML and deploys _book to GitHub Pages.

The learner currently uses the website only. Keep the PDF download and PDF rendering disabled; a PDF can be generated at the end of the project if requested. No PDF artifact should be included in the published output.

## Content boundaries

Only the edited coursebook and selected lesson assets belong here. The parent workspace's planning notes, learner profile, chat records, and account configuration are not part of this repository.

Publish the correct worked calculations without personal error or correction narratives. Handwritten-exercise photographs are excluded from the book and its current published assets.

## Hosting

Public URL: https://dragos-fotache.github.io/llm-coursebook/

Open the website in Safari on an iPad. Use Share > Add to Home Screen for a shortcut.

The interactive loss plot is a standalone export of the graph used during unit 1. Its browser-local saved state does not change the coursebook source or send information to the learning chat.

The editable plot fragment is assets/loss-surface-source.html; assets/loss-surface.html is its standalone export. The optional scripts/generate_figures.py regenerates the static SVG figures with NumPy and Matplotlib. These figures are checked in, so the publishing build needs neither Python package.

The optional scripts/generate_graphs.py regenerates unit 2's SVG computational graphs with Graphviz. These assets are also checked in; publishing does not require Graphviz.

Unit 3's assets/scalar_autodiff.py is the standalone worked implementation. Keep it consistent with the complete code listing in the chapter. assets/backward-trace.html is a standalone interactive trace of the shared graph; it runs entirely in the browser and includes an intentionally early-callback order for comparison.

Unit 4 is complete. Exercise 7 covers sum and mean reductions and their effect on shared-weight gradients. The final checkpoint combines the reduction, squared error, elementwise tanh, and batched affine rules in one worked backward pass.

assets/bias-broadcast.html is a browser-local interactive view of the covered three-example bias-replication exercise. assets/activation-backward.html links the four-entry activation calculation to its diagonal Jacobian; it highlights matching entries, allows forward activation values and incoming gradients to be changed, and resets to exercise 6. Both figures use no external scripts or saved state.

Unit 5 is complete. It covers the two-layer backward derivation and forward-cache analysis (Exercise 1), the explicit NumPy implementation and shape checks (Exercise 2), the single-example trace versus batched gradients (Exercise 3), and the closing line-by-line backward-pass checkpoint. assets/mlp_numpy.py is the standalone NumPy module matching the chapter's worked listing.

Unit 6 is complete. It covers central finite differences and the truncation-versus-roundoff trade-off (Exercise 1), full 13-parameter numerical checking and tolerances (Exercise 2), independent comparison against PyTorch autograd along with gradient accumulation and `torch.no_grad()` (Exercise 3), and the closing checkpoint on bug-signature diagnosis, verification scope, and the descent half-space. assets/verify_gradients.py is the standalone verification script, and assets/finite-diff-tradeoff.html is a browser-local interactive log-log plot comparing W1[0, 0] and W2[0, 0] across 16 step sizes (no external scripts or saved state).

Unit 7 is complete. It covers full-batch gradient descent on y = sin(x), the step-0 local linear prediction ratio, and all-zero initialization (Exercise 1); odd-symmetry bias invariance and two-layer linear collapse (Exercise 2); controlled learning-rate and tanh-saturation experiments (Exercise 3); and the closing diagnostic checkpoint separating derivative bugs, optimization instability, and activation saturation. assets/train_experiments.py reproduces all chapter measurements using assets/mlp_numpy.py, and assets/training-experiments.html is a browser-local interactive explorer of the exact float64 training runs (no external scripts or saved state).


Milestone 2, Unit 1 (`units/08-discrete-probability-and-sequences.qmd`) is complete. It covers discrete categorical distributions over a finite vocabulary, joint/marginal/conditional tables, conditioning asymmetry, and independence (Exercise 1); exact chain-rule sequence factorization, first-order Markov (bigram) evaluation, triple-sum normalization, and variable-length divergence (Exercise 2); and `<BOS>`/`<EOS>` geometric-series normalization across all finite lengths (Unit checkpoint). assets/eos-normalization.html is a browser-local interactive explorer of geometric length decay, the no-`<EOS>` divergence case, and live sequence probabilities (no external scripts or saved state).
