# Additional baselines: mathematical fidelity and adaptations

The objectives are implemented, reference-tested and evaluated in the
versioned reference benchmark: all 30 declared
50K-update CUDA runs and 120 new FID measurements completed. All checkpoints
passed identity/finite-weight/native-CUDA checks, and all FIDs independently
match SciPy recomputation (maximum absolute difference 6.96e-11).
See [the comparison report](../benchmarks/rtx4090_50k/README.md)
and [protocol metadata](../benchmarks/rtx4090_50k/protocol.json).
These quality results are distinct from the mathematical implementation tests.
The historical benchmark combines an initial four-method study and the added baseline conditions.

The original change to MeanFlow's time sampling was a project design choice,
not an experimentally supported improvement at the time. The completed
sampler-only A/B now finds lower project-sampler FID at 1 NFE and lower original-
sampler FID at 4/16/64 NFE, on both datasets in all paired seeds. Comparing a new
full recipe to the old recipe cannot isolate the sampler's effect.

## Common notation

We use data at time 0 and noise at time 1:

$$z_t=(1-t)x+t\epsilon,\qquad v_c=\epsilon-x,\qquad h=t-r.$$

The network predicts an average field u(z,r,t). A backward jump is
z_r = z_t - h u(z_t,r,t). The material derivative is

$$D_q u=\partial_tu+J_z u\,q,\qquad r\text{ held fixed}.$$

sg denotes stop-gradient. All formulas below are training objectives; inference
uses the average field itself. No derivative is evaluated during generation.

## MeanFlow and the sampler control

MeanFlow's target is sg(v_c - h D_{v_c}u). Both the historical implementation
and the new reference-objective condition use that identity. Let

$$e=\left\|u-\mathrm{sg}(v_c-hD_{v_c}u)\right\|_2^2.$$

The original CIFAR objective uses e / sg((e+0.001)^0.75), with a sum over image
dimensions in e. The old project code instead uses a dimension-wise mean before
weighting, power 0.5 and the same additive constant. Those are different losses.

The original CIFAR v0 sampler draws a,b independently from
sigmoid(N(-2, 2^2)), orders t=max(a,b), r=min(a,b), and then sets r=t with
Bernoulli probability 0.25. Its diagonal t remains the ordered maximum. The
old sampler draws from five continuous gap bins, with separately sampled
diagonal rows; nonzero gaps smaller than 1/32 are absent.

The meanflow_original_time condition changes only this sampler, preserving
the old mean-error loss, optimizer, EMA, initialization and image/noise stream.
The meanflow_reference condition additionally uses the original summed loss,
Adam 6e-4, betas (0.9,0.999), no decay, EMA 0.99995 and 10K-step warm-up.
It is named reference objective, not full original MeanFlow.

Actual tests execute the pinned author's sampler and forward-loss functions:
CPU sampler draws match bit for bit for seeds 0/1/2; float64 loss and stopped
parameter gradients agree on explicit affine fields. A separate test compares
legacy training against the pre-extension source, and checks the sampler-only
data/noise stream and initialization.

MeanFlow still differs from the original experiments in architecture, parameter
count, batch size, training horizon, augmentation and dropout. Our EMA updates
every step in float32; the checked PyTorch author code updates periodically
(16 steps, decay raised to that interval, float64 intermediate). The project
does not reproduce that EMA implementation or select among multiple EMA rates.

## Shortcut Models

The released implementation uses forward time tau=1-t and a finest step 1/128.
We reverse its velocity sign to use the common backward convention. Its
interpolant includes residual noise:

$$z_\tau=[1-(1-10^{-5})\tau]\epsilon+\tau x.$$

FM targets in our convention are (1-1e-5)epsilon-x. Bootstrap targets are two
sequential EMA-teacher half steps:

$$a=u_{\rm EMA}(z_t,(r+t)/2,t),$$
$$z_m=\mathrm{clip}(z_t-(h/2)a,-4,4),$$
$$b=u_{\rm EMA}(z_m,r,(r+t)/2),\qquad
u_{\rm target}=\mathrm{sg}\{\mathrm{clip}((a+b)/2,-4,4)\}.$$

The loss is per-dimension mean squared error. Quarter-batch bootstrapping
matches the paper; the pinned code's general default uses one eighth.
Its dyadic grid is retained. FM rows query the finest step embedding,
log2(1/(1/128))=7; they do not query a separate zero-gap embedding.

The first quarter of endpoint images is reused in the bootstrap and FM portions,
as in the author code. The raw forward time and log2 inverse step index enter
our existing Fourier time embedding. This preserves the native conditioning
coordinates and shared parameter count, not the author's full DiT architecture.
At inference all chosen NFEs are powers of two within the native grid.

The tests execute the actual pinned JAX target function on explicit inputs and
compare state, velocity target, time/index coordinates, full loss and parameter
gradient with the PyTorch port. They include both native clamps. Native JAX
float32 is compared at 1e-5 tolerance; random streams across frameworks are not
claimed identical.

## AlphaFlow

Use the official unconditional half-FM configuration: independent diagonal
times and ordered off-diagonal pairs, all from logit-normal(-0.4,1). For an
off-diagonal interval set

$$t'=t-\alpha h,\qquad z'=z_t-\alpha h v_c,$$
$$u_{\rm target}=\mathrm{sg}\left[
\mathrm{clip}\{\alpha v_c+(1-\alpha)u_\theta(z',r,t'),-4,4\}\right].$$

At alpha=1 no following-field evaluation is needed. At alpha=0 the continuous
MeanFlow JVP target is used directly, avoiding division by zero. Diagonal rows
use v_c. The teacher is the current network with stopped gradients.

The schedule is sigmoid from 1 toward 0 over the declared 50K-update horizon:

$$\alpha(s)=1-\sigma(25(s/S-1/2)),$$

clamped to 1 above 0.995 and to 0 below 0.005. This is the author's schedule
shape compressed to the project horizon, not the paper's training budget.

The practical released loss has per-dimension MSE e and detached weight:

$$L_i=\frac{k_i e_i}{\mathrm{sg}(e_i+0.001)},\qquad
k_i=\begin{cases}\alpha&\text{discrete off-diagonal}\\1&\text{otherwise}.\end{cases}$$

We follow that code, including its alpha multiplier. We do not insert an
additional theoretical 1/alpha factor. Loss values and parameter gradients
are tested against the actual author forward function at alpha=1, 0.2 and 0,
including its native autograd JVP operator. The schedule is checked against
the pinned get_ratio function. A distribution test distinguishes the independent
AlphaFlow diagonal law from iMF's ordered-maximum diagonal law.

## iMF: published boundary-reuse variant

The key change is the tangent in the material derivative. Estimate the marginal
velocity by the boundary query rather than using the sampled conditional v_c:

$$\hat v_\theta(z_t,t)=u_\theta(z_t,t,t),$$
$$V_\theta=u_\theta(z_t,r,t)+h\,\mathrm{sg}(D_{\hat v_\theta}u_\theta).$$

Regress V to v_c with summed squared error and the released adaptive weighting
e / sg(e+0.01). The entire JVP contribution is stopped. The network is still
trained through the leading u term. Times use ordered logit-normal(-0.4,1);
the first half of rows sets r=t while retaining the maximum t.

This implements the paper's boundary-reuse variant (Algorithm 1/Table 1).
The full released architecture also has an auxiliary velocity head and CFG
training paths. Those are absent here. An independent JAX implementation of
the boundary formula checks loss and stopped parameter gradients. We do not
claim loss parity with the full auxiliary-head implementation.

## Training and evaluation adaptations

| Condition | Optimizer | LR | Betas | Decay | EMA | Warm-up |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Old project / original-time only | AdamW | 2e-4 | 0.9,0.99 | 1e-4 | 0.999 | 0 |
| MeanFlow reference objective | Adam | 6e-4 | 0.9,0.999 | 0 | 0.99995 | 10000 |
| Shortcut | AdamW | 1e-4 | 0.9,0.999 | 0.1 | 0.999 | 0 |
| AlphaFlow / iMF boundary | Adam | 1e-4 | 0.9,0.95 | 0 | 0.9999 | 0 |

Only the sampler-only control retains gradient clipping at norm 1. New objective
recipes have no effective gradient clipping. These are declared reduced-budget
presets, not a claim that every optimizer/EMA choice is universal across the
papers' image resolutions and architectures. The common U-Net has 744,067
CIFAR / 742,913 Fashion parameters. There is no pretrained generator, VAE,
classifier-free guidance, augmentation or dropout.

Both datasets use the official test split. Ten percent of official training
images is reserved for validation; probes never use test images. The study uses
50K updates, batch 64, seeds 0/1/2, float32 parameters without autocast, the
existing CUDA backend defaults and one RTX 4090. Dataset checksums are enforced.

All objectives have actual CUDA update and interrupted-resume tests. Full
native JAX training, full ImageNet/latent training, paper FID-50K, and paper
runtime replication are not tested. The independent mathematical tests isolate
objectives; they do not prove eventual optimization or sample quality.

## Pinned primary source code

All reference files and licenses are archived in
reference_sources/baselines/manifest.json, with file SHA256 and exact commits.

- [MeanFlow PyTorch](https://github.com/Gsunshine/py-meanflow/tree/1f6d72d94247c8fdeb89489acca1a8007a6baf6c)
- [Shortcut Models](https://github.com/kvfrans/shortcut-models/tree/601004348667094e1b71f30942199759412d4432)
- [AlphaFlow](https://github.com/snap-research/alphaflow/tree/b0fef77d8bf16ac4257080c55542b3f6205a8d82)
- [Improved Mean Flows](https://github.com/Lyy-iiis/imeanflow/tree/bf60cd7cb653f6628e59d48034b333c5eba445e2)

The iMF reference is Improved Mean Flows, distinct from Kim et al.'s
Understanding, Accelerating, and Improving MeanFlow Training.
