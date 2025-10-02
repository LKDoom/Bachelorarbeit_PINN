import wandb
from lib.Train import Train
from lib.Pre_Process import Pre_Process
import tensorflow as tf
import os
# Must be set BEFORE any matplotlib import (including inside your libs)
os.environ["MPLBACKEND"] = "Agg"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)


def run(
    num_layers: int = 4,
    neurons_per_layer: int = 64,
    activation: str = "tanh",  # 'tanh', 'sigmoid', 'relu'
):
    """
    Calls Pre_Process and Train in order.
    Returns loss history from training.
    Logs step-wise losses to Weights & Biases (wandb) if active.
    """
    # Hard-disable plotting
    import matplotlib.pyplot as plt
    plt.ioff()
    plt.show = lambda *args, **kwargs: None  # no-op
    net_u, net_v, pinn, l_bfgs_b = Pre_Process(
        num_layers=num_layers,
        neurons_per_layer=neurons_per_layer,
        activation=activation,
    )

    T, L, it, his_loss = Train(l_bfgs_b)

    ge_losses = his_loss[0]
    bc_losses = his_loss[1]

    # Step-wise logging (only if a run is active)

    if wandb.run is not None:
        final_loss = None
        for i in range(len(ge_losses)):
            ge_loss = float(ge_losses[i])
            bc_loss = float(bc_losses[i])
            full_loss = ge_loss + bc_loss
            wandb.log({"loss": full_loss, "step": i,
                      "ge_loss": ge_loss, "bc_loss": bc_loss})
            final_loss = full_loss
        # Useful summaries for sweep optimization
        wandb.summary["final_loss"] = final_loss
        wandb.summary["num_layers"] = num_layers
        wandb.summary["neurons_per_layer"] = neurons_per_layer
        wandb.summary["activation"] = activation
        # If Train returns other useful signals, log them too:
        wandb.summary["T"] = float(T) if T is not None else None
        wandb.summary["L"] = float(L) if L is not None else None
        wandb.summary["iterations"] = int(it) if it is not None else None

    return his_loss


def sweep_entrypoint():
    """
    Entrypoint that W&B Agent will call repeatedly (one run per config).
    """
    # Default config values are used when not running a sweep
    defaults = dict(
        num_layers=3,
        neurons_per_layer=20,
        activation="tanh",
    )

    run_wb = wandb.init(project="pinn-sweeps", config=defaults)
    cfg = wandb.config

    # Execute one training run with the current sweep config
    run(
        num_layers=int(cfg.num_layers),
        neurons_per_layer=int(cfg.neurons_per_layer),
        activation=str(cfg.activation),
    )

    # Explicit finish for clarity
    run_wb.finish()


if __name__ == "__main__":
    # When invoked directly, this behaves like a single W&B-tracked run
    # (useful for quick local tests). The sweep agent will also call this.
    sweep_entrypoint()
