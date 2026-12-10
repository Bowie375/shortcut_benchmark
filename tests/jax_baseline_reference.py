"""CPU-only reference worker; run in a Python environment with JAX installed.

Shortcut executes the pinned author's complete get_targets function. iMF uses
the published boundary-reuse Algorithm 1, not the auxiliary-head Flax recipe.
Input/output arrays and scalar parameter gradients are exchanged as JSON.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def main():
    request = json.load(sys.stdin)
    if request["method"] == "shortcut":
        # The author's grid has explicit float32 times and was released with
        # default (non-x64) JAX. Match that actual precision for this reference.
        jax.config.update("jax_enable_x64", False)
        path = Path(__file__).parents[1] / "reference_sources/baselines/shortcut/targets_shortcut.py"
        spec = importlib.util.spec_from_file_location("native_shortcut_targets", path)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        images = jnp.asarray(request["images"], dtype=jnp.float32)  # NHWC
        flags = SimpleNamespace(batch_size=len(images), model={
            "bootstrap_every": 4, "denoise_timesteps": 128, "bootstrap_dt_bias": 0,
            "bootstrap_cfg": 0, "bootstrap_ema": 1, "num_classes": 1,
            "class_dropout_prob": 0.0,
        })

        def teacher(x, t, step_index, labels, train=False):
            shape = (-1, 1, 1, 1)
            return (request["teacher_a"] * x + 0.9 * t.reshape(shape)
                    + 0.7 * step_index.reshape(shape))

        state = SimpleNamespace(call_model=teacher, call_model_ema=teacher)
        values, target, time, step, _, _ = native.get_targets(
            flags, jax.random.PRNGKey(request["seed"]), state, images,
            jnp.zeros(len(images), dtype=jnp.int32),
        )
        _, _, noise_key = jax.random.split(jax.random.PRNGKey(request["seed"]), 3)

        def loss(a):
            prediction = a * values + 0.9 * time[:, None, None, None] + 0.7 * step[:, None, None, None]
            return jnp.mean((prediction - target) ** 2)

        result = {
            "state": values.tolist(), "forward_target": target.tolist(),
            "forward_time": time.tolist(), "step_index": step.tolist(),
            "fm_noise": jax.random.normal(noise_key, images.shape).tolist(),
            "bootstrap_noise": jax.random.normal(noise_key, images[:len(images)//4].shape).tolist(),
            "loss": float(loss(request["student_a"])),
            "gradient": float(jax.grad(loss)(request["student_a"])),
        }
    elif request["method"] == "imf":
        data, noise = [jnp.asarray(request[k], dtype=jnp.float64) for k in ["data", "noise"]]
        r, t = [jnp.asarray(request[k], dtype=jnp.float64) for k in ["r", "t"]]
        def expand(value):
            return value.reshape((-1,) + (1,) * (data.ndim - 1))
        z = (1 - expand(t)) * data + expand(t) * noise
        vc = noise - data

        def fn(a, state, start, end):
            return a * state + 0.9 * expand(start) + 0.7 * expand(end)

        def loss(a):
            marginal_estimate = fn(a, z, t, t)
            u, dudt = jax.jvp(
                lambda state, start, end: fn(a, state, start, end),
                (z, r, t), (marginal_estimate, jnp.zeros_like(r), jnp.ones_like(t)),
            )
            compound = u + expand(t - r) * jax.lax.stop_gradient(dudt)
            squared = jnp.sum((compound - vc).reshape((len(data), -1))**2, axis=1)
            weight = jax.lax.stop_gradient(1 / (squared + 0.01))
            return jnp.mean(weight * squared)

        result = {"loss": float(loss(request["a"])),
                  "gradient": float(jax.grad(loss)(request["a"]))}
    else:
        raise ValueError(request["method"])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
