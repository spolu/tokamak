import torch

from tokop.data.manufactured import pulse
from tokop.physics.balance import PositiveDiffusion, advance, profiles
from tokop.run import save_json


def analytic_check(out):
    """Fit on two analytic evolutions; validate on a third pulse amplitude."""
    states, volume, source, outer = pulse(3)
    target = profiles(states[:, 1:], volume)
    model = PositiveDiffusion().double()
    opt = torch.optim.Adam(model.parameters(), lr=0.07)
    for i in range(81):
        state = states[:, 0]
        pred = []
        interventions = 0
        for net in source.unbind(1):
            state, limited = advance(state, model(state, volume), net, outer)
            interventions += limited.item()
            pred.append(profiles(state, volume))
        forecast = torch.stack(pred, 1)
        error = (forecast - target) / target.new_tensor([500.0, 2e19])
        if i < 80:
            opt.zero_grad()
            error[:2].square().mean().backward()
            opt.step()
    if not torch.isfinite(state).all() or state.min() <= 0:
        raise RuntimeError("Invalid analytic inventory")
    save_json(
        out / "diffusion.json",
        {
            "type": "manufactured",
            "known_diffusivity": [1.0, 2.0],
            "fit": model.log_d.exp().tolist(),
            "limited_faces_final_rollout": interventions,
            "held_out_scaled_mse": error[-1].detach().square().mean().item(),
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    for idx in (22, 26):
        (line,) = ax.plot(range(5, 51, 5), target[-1, :, idx, 0], label=f"cell {idx}: truth")
        ax.plot(
            range(5, 51, 5),
            forecast[-1, :, idx, 0].detach(),
            linestyle="--",
            color=line.get_color(),
            label=f"cell {idx}: fitted diffusion",
        )
    ax.set(title="Manufactured pulse only", xlabel="ms", ylabel="Temperature (eV)")
    ax.legend()
    fig.savefig(out / "pulse.png")
    plt.close(fig)
