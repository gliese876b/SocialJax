"""
Render one episode of a scripted cleanup_timeout reference policy (fixed_policy/cleanup_timeout_reference.py) to mp4,
with a caption line per frame: step, pollution d, apples on the map, population return so far, frozen agents.

usage: python fixed_policy/render_cleanup_reference.py --policies altruistic rational_cooperative defective random
           [--seed 42] [--T 1000] [--fps 10] [--out wandb/cleanup__default/reference]
       -> OUT/<policy>/render_seed_<seed>.mp4
"""
import argparse, os, sys

import imageio, jax, jax.numpy as jnp, numpy as np
from PIL import Image, ImageDraw

import socialjax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleanup_timeout_reference import ENV_NAME, POLICIES, make_policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--budget-clean", type=int, default=100)
    ap.add_argument("--budget-harvest", type=int, default=100)
    ap.add_argument("--num-agents", type=int, default=10)
    ap.add_argument("--out", default="wandb/cleanup__default/reference")
    a = ap.parse_args()

    env = socialjax.make(ENV_NAME, num_agents=a.num_agents, num_inner_steps=a.T + 1, shared_rewards=False,
                         cnn=True, jit=True)   # T + 1: no auto-reset inside the rendered episode
    N = a.num_agents
    for pol in a.policies:
        act = jax.jit(make_policy(env, pol, a.eps, a.budget_clean, a.budget_harvest))
        key = jax.random.PRNGKey(a.seed)
        key, k = jax.random.split(key)
        _, state = env.reset(k)
        mem = (jnp.full((N,), -1, jnp.int32), jnp.zeros((N,), jnp.int32))
        ret, frames = 0.0, []

        def frame(state, t, d, ret):
            img = Image.fromarray(np.asarray(env.render(state)).astype(np.uint8))
            bar = Image.new("RGB", (img.width, 22), (255, 255, 255))
            ImageDraw.Draw(bar).text((4, 5), f"{pol}  t={t}  pollution={d:.2f}  apples={int(np.sum(state.apples))}  "
                                             f"return={ret:.0f}  frozen={int(np.sum(np.asarray(state.freeze) > 0))}",
                                     fill=(0, 0, 0))
            out = Image.new("RGB", (img.width, img.height + 22))
            out.paste(bar, (0, 0)); out.paste(img, (0, 22))
            return np.asarray(out)

        d0 = float(np.mean(np.asarray(state.potential_dirt_and_dirt_label) == 8))
        frames.append(frame(state, 0, d0, ret))
        for t in range(1, a.T + 1):
            key, ka, ks = jax.random.split(key, 3)
            actions, mem = act(ka, state, mem)
            _, state, _, _, info = env.step_env(ks, state, actions)
            ret += float(np.sum(np.asarray(info["original_rewards"])))
            frames.append(frame(state, t, float(np.mean(np.asarray(state.potential_dirt_and_dirt_label) == 8)), ret))
        path = os.path.join(a.out, pol, f"render_seed_{a.seed}.mp4")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        imageio.mimsave(path, frames, fps=a.fps)
        print(f"{pol:22s} -> {path}  (population return {ret:.0f}, {len(frames)} frames)")


if __name__ == "__main__":
    main()
